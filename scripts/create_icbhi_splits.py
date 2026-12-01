
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

MANIFEST = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio"
    r"\icbhi\icbhi_cycle_manifest.csv"
)

OUTPUT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio"
    r"\icbhi\icbhi_cycle_manifest_split.csv"
)

SEED = 42


def main():
    df = pd.read_csv(MANIFEST)

    required = {
        "cycle_id",
        "patient_id",
        "recording_id",
        "cycle_label",
        "cycle_label_name",
        "audio_path",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df["cycle_id"].duplicated().any():
        raise ValueError("Duplicate cycle IDs detected.")

    if df["patient_id"].isna().any():
        raise ValueError("Missing patient IDs detected.")

    if not df["audio_path"].map(
        lambda p: Path(p).is_file()
    ).all():
        raise FileNotFoundError(
            "At least one audio file referenced by the manifest is missing."
        )

    df["patient_id"] = df["patient_id"].astype(str)
    df["cycle_label"] = df["cycle_label"].astype(int)

    y = df["cycle_label"]
    groups = df["patient_id"]

    # First partition: approximately 80% development, 20% test.
    outer = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    development_idx, test_idx = next(
        outer.split(df, y, groups)
    )

    development = df.iloc[development_idx].copy()
    test = df.iloc[test_idx].copy()

    # Second partition: approximately 75% train, 25% validation
    # within the development set.
    inner = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=SEED,
    )

    train_idx, val_idx = next(
        inner.split(
            development,
            development["cycle_label"],
            development["patient_id"],
        )
    )

    train = development.iloc[train_idx].copy()
    val = development.iloc[val_idx].copy()

    train["split"] = "train"
    val["split"] = "validation"
    test["split"] = "test"

    result = pd.concat(
        [train, val, test],
        ignore_index=True,
    )

    # Verify patient independence.
    train_patients = set(train["patient_id"])
    val_patients = set(val["patient_id"])
    test_patients = set(test["patient_id"])

    assert not train_patients & val_patients
    assert not train_patients & test_patients
    assert not val_patients & test_patients

    assert len(result) == len(df)
    assert result["cycle_id"].nunique() == df["cycle_id"].nunique()

    result.to_csv(OUTPUT, index=False)

    print("=" * 65)
    print("ICBHI PATIENT-GROUPED DATA PARTITIONS")
    print("=" * 65)

    for name, subset in [
        ("TRAIN", train),
        ("VALIDATION", val),
        ("TEST", test),
    ]:
        print(f"\n{name}")
        print("Cycles:", len(subset))
        print("Patients:", subset["patient_id"].nunique())
        print("Recordings:", subset["recording_id"].nunique())

        print("\nCycle-class distribution:")
        print(
            subset["cycle_label_name"]
            .value_counts()
            .to_string()
        )

        print("\nClass proportions:")
        print(
            subset["cycle_label_name"]
            .value_counts(normalize=True)
            .round(4)
            .to_string()
        )

    print("\nPatient overlap:")
    print("Train-validation:", len(train_patients & val_patients))
    print("Train-test:", len(train_patients & test_patients))
    print("Validation-test:", len(val_patients & test_patients))

    print("\nSaved:", OUTPUT)
    print("Split creation completed successfully.")


if __name__ == "__main__":
    main()
