
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT = DATA_DIR / "landmark_feature_matrix.csv"
OUTPUT = DATA_DIR / "lead_time_feasibility.csv"

df = pd.read_csv(INPUT, low_memory=False)

categories = [
    "invasive_ventilation",
    "vasopressor",
    "rrt",
]

thresholds = {
    "original_24h": 0,
    "minimum_6h": 360,
    "minimum_12h": 720,
}

results = []

for category in categories:

    status_col = f"{category}_status"
    label_col = f"{category}_label"
    event_col = f"{category}_event_offset"

    eligible = df[
        df[status_col].isin(["positive", "negative"])
    ].copy()

    eligible[label_col] = pd.to_numeric(
        eligible[label_col], errors="coerce"
    )

    eligible[event_col] = pd.to_numeric(
        eligible[event_col], errors="coerce"
    )

    positive = eligible[eligible[label_col] == 1].copy()
    negative = eligible[eligible[label_col] == 0].copy()

    positive["lead_time_minutes"] = (
        positive[event_col] - positive["landmark_offset"]
    )

    for analysis, threshold in thresholds.items():

        retained_positive = positive[
            positive["lead_time_minutes"] >= threshold
        ].copy()

        results.append({
            "outcome": category,
            "analysis": analysis,
            "minimum_lead_minutes": threshold,
            "positive_windows": len(retained_positive),
            "positive_patients": retained_positive["uniquepid"].nunique(),
            "positive_icu_stays": retained_positive["patientunitstayid"].nunique(),
            "distinct_events": retained_positive[
                ["patientunitstayid", event_col]
            ].drop_duplicates().shape[0],
            "negative_windows": len(negative),
            "negative_patients": negative["uniquepid"].nunique(),
            "eligible_rows": len(retained_positive) + len(negative),
            "prevalence": (
                len(retained_positive) /
                (len(retained_positive) + len(negative))
                if len(retained_positive) + len(negative) else 0
            ),
        })

summary = pd.DataFrame(results)
summary.to_csv(OUTPUT, index=False)

print("\nLEAD-TIME FEASIBILITY")
print("=" * 110)
print(summary.to_string(index=False))

print("\nSaved:", OUTPUT)
