
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

MATRIX_PATH = DATA_DIR / "landmark_feature_matrix.csv"
OUTPUT_PATH = DATA_DIR / "hospital_holdout_6h_audit.csv"

N_SPLITS = 5
RANDOM_STATE = 42
MINIMUM_LEAD_TIME = 360

CATEGORY = "invasive_ventilation"


def main():
    df = pd.read_csv(MATRIX_PATH, low_memory=False)

    status_col = f"{CATEGORY}_status"
    label_col = f"{CATEGORY}_label"
    event_col = f"{CATEGORY}_event_offset"

    # Select eligible positive and negative prediction windows.
    eligible = df[
        df[status_col].isin(["positive", "negative"])
    ].copy()

    eligible[label_col] = pd.to_numeric(
        eligible[label_col], errors="coerce"
    )
    eligible[event_col] = pd.to_numeric(
        eligible[event_col], errors="coerce"
    )

    eligible = eligible[
        eligible[label_col].isin([0, 1])
    ].copy()

    positive = eligible[eligible[label_col] == 1].copy()
    negative = eligible[eligible[label_col] == 0].copy()

    # Retain positive windows with at least six hours of warning.
    positive["lead_time_minutes"] = (
        positive[event_col] - positive["landmark_offset"]
    )

    positive = positive[
        positive["lead_time_minutes"] >= MINIMUM_LEAD_TIME
    ].copy()

    eligible = pd.concat(
        [positive, negative]
    ).sort_index()

    eligible = eligible.dropna(
        subset=["hospitalid", "uniquepid"]
    ).copy()

    eligible[label_col] = eligible[label_col].astype(int)

    # Cohort summary.
    print("\nCOHORT SUMMARY")
    print("=" * 70)
    print(f"Eligible rows: {len(eligible):,}")
    print(f"Patients: {eligible['uniquepid'].nunique():,}")
    print(f"Hospitals: {eligible['hospitalid'].nunique():,}")
    print(f"Positive windows: {int(eligible[label_col].sum()):,}")

    print(
        "Positive patients:",
        eligible.loc[
            eligible[label_col] == 1, "uniquepid"
        ].nunique()
    )
    print(
        "Positive hospitals:",
        eligible.loc[
            eligible[label_col] == 1, "hospitalid"
        ].nunique()
    )

    # Identify patients appearing in multiple hospitals.
    patient_hospitals = (
        eligible.groupby("uniquepid")["hospitalid"].nunique()
    )

    cross_hospital_patients = patient_hospitals[
        patient_hospitals > 1
    ]

    print("\nCROSS-HOSPITAL PATIENT CHECK")
    print("=" * 70)
    print(
        "Patients appearing in multiple hospitals:",
        len(cross_hospital_patients)
    )

    if len(cross_hospital_patients):
        affected = eligible[
            eligible["uniquepid"].isin(
                cross_hospital_patients.index
            )
        ].copy()

        print("\nCROSS-HOSPITAL PATIENT DETAILS")
        print("=" * 70)

        print(
            affected.groupby("uniquepid").agg(
                hospitals=("hospitalid", "nunique"),
                hospital_ids=(
                    "hospitalid",
                    lambda x: sorted(x.unique().tolist()),
                ),
                prediction_windows=("uniquepid", "size"),
                positive_windows=(label_col, "sum"),
            ).to_string()
        )

    # Build connected hospital groups.
    # Hospitals linked through the same patient must remain together.
    parent = {
        hospital: hospital
        for hospital in eligible["hospitalid"].unique()
    }

    def find(hospital):
        if parent[hospital] != hospital:
            parent[hospital] = find(parent[hospital])
        return parent[hospital]

    def union(hospital_a, hospital_b):
        root_a = find(hospital_a)
        root_b = find(hospital_b)

        if root_a != root_b:
            parent[root_b] = root_a

    for _, patient_group in eligible.groupby("uniquepid"):
        hospitals = patient_group["hospitalid"].unique()

        if len(hospitals) > 1:
            first_hospital = hospitals[0]

            for hospital in hospitals[1:]:
                union(first_hospital, hospital)

    eligible["hospital_group"] = eligible["hospitalid"].map(
        lambda hospital: find(hospital)
    )

    groups = eligible["hospital_group"].to_numpy()

    print("\nHOSPITAL GROUPING SUMMARY")
    print("=" * 70)
    print(
        "Original hospitals:",
        eligible["hospitalid"].nunique()
    )
    print(
        "Independent hospital groups:",
        eligible["hospital_group"].nunique()
    )

    # Prepare stratified grouped cross-validation.
    X = eligible[[label_col]]
    y = eligible[label_col].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    print("\nHOSPITAL-HELD-OUT FOLD DISTRIBUTION")
    print("=" * 70)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):
        train = eligible.iloc[train_idx]
        test = eligible.iloc[test_idx]

        train_hospitals = set(train["hospitalid"])
        test_hospitals = set(test["hospitalid"])

        train_patients = set(train["uniquepid"])
        test_patients = set(test["uniquepid"])

        hospital_overlap = train_hospitals.intersection(
            test_hospitals
        )
        patient_overlap = train_patients.intersection(
            test_patients
        )

        train_positive = train[train[label_col] == 1]
        test_positive = test[test[label_col] == 1]

        result = {
            "fold": fold,
            "train_rows": len(train),
            "test_rows": len(test),
            "train_hospitals": len(train_hospitals),
            "test_hospitals": len(test_hospitals),
            "train_patients": len(train_patients),
            "test_patients": len(test_patients),
            "train_positive_windows": len(train_positive),
            "test_positive_windows": len(test_positive),
            "train_positive_patients": train_positive[
                "uniquepid"
            ].nunique(),
            "test_positive_patients": test_positive[
                "uniquepid"
            ].nunique(),
            "test_positive_hospitals": test_positive[
                "hospitalid"
            ].nunique(),
            "hospital_overlap": len(hospital_overlap),
            "patient_overlap": len(patient_overlap),
        }

        results.append(result)

        print(
            f"Fold {fold}: "
            f"Train hospitals={len(train_hospitals)}, "
            f"Test hospitals={len(test_hospitals)}, "
            f"Test positive patients={result['test_positive_patients']}, "
            f"Test positive hospitals={result['test_positive_hospitals']}, "
            f"Hospital overlap={len(hospital_overlap)}, "
            f"Patient overlap={len(patient_overlap)}"
        )

    # Save fold-level audit.
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nSAVED:", OUTPUT_PATH)

    # Final separation checks.
    hospital_pass = results_df["hospital_overlap"].sum() == 0
    patient_pass = results_df["patient_overlap"].sum() == 0

    print("\nFINAL SEPARATION CHECK")
    print("=" * 70)
    print(
        "Hospital separation:",
        "PASSED" if hospital_pass else "FAILED"
    )
    print(
        "Patient separation:",
        "PASSED" if patient_pass else "FAILED"
    )

    if hospital_pass and patient_pass:
        print("\nOverall audit: PASSED")
    else:
        print("\nOverall audit: FAILED — do not proceed to model evaluation.")


if __name__ == "__main__":
    main()
