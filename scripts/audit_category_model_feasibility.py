
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT = DATA_DIR / "landmark_feature_matrix.csv"
OUTPUT = DATA_DIR / "category_model_feasibility.csv"

df = pd.read_csv(INPUT, low_memory=False)

categories = {
    "invasive_ventilation": "invasive_ventilation",
    "vasopressor": "vasopressor",
    "rrt": "rrt",
    "composite": "composite",
}

results = []

for category, prefix in categories.items():

    status_col = f"{prefix}_status"
    label_col = f"{prefix}_label"

    if status_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Missing expected columns for {category}: "
            f"{status_col}, {label_col}"
        )

    # Only fully observed positive and negative windows
    eligible = df[
        df[status_col].isin(["positive", "negative"])
    ].copy()

    eligible[label_col] = pd.to_numeric(
        eligible[label_col],
        errors="coerce",
    )

    positive = eligible[eligible[label_col] == 1]
    negative = eligible[eligible[label_col] == 0]

    results.append({
        "outcome": category,
        "eligible_rows": len(eligible),
        "positive_rows": len(positive),
        "negative_rows": len(negative),
        "prevalence": (
            len(positive) / len(eligible)
            if len(eligible) else None
        ),
        "eligible_patients": eligible["uniquepid"].nunique(),
        "positive_patients": positive["uniquepid"].nunique(),
        "negative_patients": negative["uniquepid"].nunique(),
        "positive_icu_stays": positive["patientunitstayid"].nunique(),
        "negative_icu_stays": negative["patientunitstayid"].nunique(),
        "positive_hospitals": positive["hospitalid"].nunique(),
        "eligible_hospitals": eligible["hospitalid"].nunique(),
    })

summary = pd.DataFrame(results)

summary.to_csv(OUTPUT, index=False)

print("\nCATEGORY-SPECIFIC MODEL FEASIBILITY")
print("=" * 90)

print(
    summary.to_string(
        index=False,
        formatters={
            "prevalence": lambda x: f"{x:.4%}" if pd.notna(x) else "N/A"
        },
    )
)

print("\nSaved:", OUTPUT)
