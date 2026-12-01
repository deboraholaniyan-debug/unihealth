
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT = DATA_DIR / "landmark_feature_matrix.csv"
OUTPUT = DATA_DIR / "positive_window_multiplicity.csv"

df = pd.read_csv(INPUT, low_memory=False)

categories = {
    "invasive_ventilation": "invasive_ventilation",
    "vasopressor": "vasopressor",
    "rrt": "rrt",
}

results = []

for category, prefix in categories.items():

    status_col = f"{prefix}_status"
    label_col = f"{prefix}_label"
    event_col = f"{prefix}_event_offset"

    positive = df[
        (df[status_col] == "positive")
        & (pd.to_numeric(df[label_col], errors="coerce") == 1)
    ].copy()

    positive[event_col] = pd.to_numeric(
        positive[event_col],
        errors="coerce",
    )

    positive["lead_time_minutes"] = (
        positive[event_col] - positive["landmark_offset"]
    )

    # Group windows belonging to the same documented event.
    episodes = (
        positive.groupby(
            ["patientunitstayid", event_col],
            dropna=False,
        )
        .agg(
            positive_windows=("landmark_offset", "size"),
            positive_patients=("uniquepid", "nunique"),
            earliest_landmark=("landmark_offset", "min"),
            latest_landmark=("landmark_offset", "max"),
            median_lead_time=("lead_time_minutes", "median"),
            minimum_lead_time=("lead_time_minutes", "min"),
            maximum_lead_time=("lead_time_minutes", "max"),
        )
        .reset_index()
    )

    # Positive windows contributed by each ICU stay.
    stay_counts = (
        positive.groupby("patientunitstayid")
        .agg(
            positive_windows=("landmark_offset", "size"),
            positive_patients=("uniquepid", "nunique"),
        )
        .reset_index()
    )

    print("\n" + "=" * 75)
    print(category.upper())
    print("=" * 75)

    print(f"Positive windows: {len(positive)}")
    print(f"Positive patients: {positive['uniquepid'].nunique()}")
    print(f"Positive ICU stays: {positive['patientunitstayid'].nunique()}")
    print(f"Distinct stay-event combinations: {len(episodes)}")
    print(
        "Positive windows with missing event offsets:",
        positive[event_col].isna().sum(),
    )

    if not episodes.empty:

        print("\nWINDOWS PER EVENT")
        print(episodes["positive_windows"].describe().to_string())

        print("\nLEAD TIME (MINUTES)")
        print(
            positive["lead_time_minutes"]
            .describe(percentiles=[0.25, 0.5, 0.75, 0.9])
            .to_string()
        )

        print("\nWINDOWS PER ICU STAY")
        print(stay_counts["positive_windows"].describe().to_string())

        results.append({
            "outcome": category,
            "positive_windows": len(positive),
            "positive_patients": positive["uniquepid"].nunique(),
            "positive_icu_stays": positive["patientunitstayid"].nunique(),
            "distinct_stay_event_combinations": len(episodes),
            "missing_event_offsets": positive[event_col].isna().sum(),
            "mean_windows_per_event": episodes["positive_windows"].mean(),
            "median_windows_per_event": episodes["positive_windows"].median(),
            "max_windows_per_event": episodes["positive_windows"].max(),
            "median_lead_time_minutes": positive["lead_time_minutes"].median(),
            "median_windows_per_stay": stay_counts["positive_windows"].median(),
            "max_windows_per_stay": stay_counts["positive_windows"].max(),
        })

summary = pd.DataFrame(results)
summary.to_csv(OUTPUT, index=False)

print("\nSUMMARY")
print("=" * 75)
print(summary.to_string(index=False))

print("\nSaved:", OUTPUT)
