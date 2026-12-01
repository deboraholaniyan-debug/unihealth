
from pathlib import Path
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT = DATA_DIR / "landmark_feature_matrix.csv"
OUTPUT_FOLDS = DATA_DIR / "category_fold_distribution.csv"
OUTPUT_HOSPITALS = DATA_DIR / "category_positive_hospital_distribution.csv"

N_SPLITS = 5
RANDOM_STATE = 42

df = pd.read_csv(INPUT, low_memory=False)

categories = {
    "composite": "composite",
    "invasive_ventilation": "invasive_ventilation",
    "vasopressor": "vasopressor",
    "rrt": "rrt",
}

fold_results = []
hospital_results = []

for category, prefix in categories.items():

    status_col = f"{prefix}_status"
    label_col = f"{prefix}_label"

    eligible = df[
        df[status_col].isin(["positive", "negative"])
    ].copy()

    eligible[label_col] = pd.to_numeric(
        eligible[label_col],
        errors="coerce",
    )

    eligible = eligible[
        eligible[label_col].isin([0, 1])
    ].copy()

    y = eligible[label_col].astype(int).to_numpy()
    groups = eligible["uniquepid"].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print(f"\n{'=' * 75}")
    print(f"OUTCOME: {category.upper()}")
    print(f"{'=' * 75}")

    print(
        f"Rows: {len(eligible):,} | "
        f"Patients: {eligible['uniquepid'].nunique():,} | "
        f"Positive rows: {int(y.sum()):,} | "
        f"Positive patients: "
        f"{eligible.loc[eligible[label_col] == 1, 'uniquepid'].nunique():,}"
    )

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(eligible, y, groups),
        start=1,
    ):

        train = eligible.iloc[train_idx]
        test = eligible.iloc[test_idx]

        train_positive = train[train[label_col] == 1]
        test_positive = test[test[label_col] == 1]

        train_patients = set(train["uniquepid"])
        test_patients = set(test["uniquepid"])

        overlap = train_patients.intersection(test_patients)

        if overlap:
            raise ValueError(
                f"Patient leakage detected in {category}, fold {fold}"
            )

        result = {
            "outcome": category,
            "fold": fold,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_patients": train["uniquepid"].nunique(),
            "test_patients": test["uniquepid"].nunique(),
            "train_positive_rows": len(train_positive),
            "test_positive_rows": len(test_positive),
            "train_positive_patients": (
                train_positive["uniquepid"].nunique()
            ),
            "test_positive_patients": (
                test_positive["uniquepid"].nunique()
            ),
            "train_positive_hospitals": (
                train_positive["hospitalid"].nunique()
            ),
            "test_positive_hospitals": (
                test_positive["hospitalid"].nunique()
            ),
            "test_prevalence": test[label_col].mean(),
            "patient_overlap": len(overlap),
        }

        fold_results.append(result)

        print(
            f"Fold {fold}: "
            f"test positive rows={len(test_positive)}, "
            f"test positive patients="
            f"{test_positive['uniquepid'].nunique()}, "
            f"test positive hospitals="
            f"{test_positive['hospitalid'].nunique()}"
        )

    # Hospital concentration among positive patients.
    positive = eligible[eligible[label_col] == 1]

    hospital_counts = (
        positive.groupby("hospitalid")
        .agg(
            positive_rows=(label_col, "size"),
            positive_patients=("uniquepid", "nunique"),
            positive_icu_stays=("patientunitstayid", "nunique"),
        )
        .reset_index()
        .sort_values(
            ["positive_patients", "positive_rows"],
            ascending=False,
        )
    )

    total_positive_patients = positive["uniquepid"].nunique()

    for rank, row in enumerate(
        hospital_counts.head(15).itertuples(index=False),
        start=1,
    ):
        hospital_results.append({
            "outcome": category,
            "rank": rank,
            "hospitalid": row.hospitalid,
            "positive_rows": row.positive_rows,
            "positive_patients": row.positive_patients,
            "positive_icu_stays": row.positive_icu_stays,
            "fraction_of_positive_patients": (
                row.positive_patients / total_positive_patients
                if total_positive_patients else 0
            ),
        })

fold_df = pd.DataFrame(fold_results)
hospital_df = pd.DataFrame(hospital_results)

fold_df.to_csv(OUTPUT_FOLDS, index=False)
hospital_df.to_csv(OUTPUT_HOSPITALS, index=False)

print("\nFOLD DISTRIBUTION")
print("=" * 100)
print(fold_df.to_string(index=False))

print("\nTOP POSITIVE HOSPITALS")
print("=" * 100)
print(hospital_df.to_string(index=False))

print("\nSAVED:")
print(OUTPUT_FOLDS)
print(OUTPUT_HOSPITALS)
