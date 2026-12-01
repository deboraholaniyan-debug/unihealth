
from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ARCHIVE = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (5).zip"
)

DATA_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\images\nih_chestxray"
)

OUTPUT_DIR = DATA_ROOT / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = "sample/sample_labels.csv"
IMAGE_PREFIX = "sample/images/"

RANDOM_STATE = 42

FINDINGS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
]

# --------------------------------------------------
# LOAD LABELS
# --------------------------------------------------

with zipfile.ZipFile(ARCHIVE) as z:
    with z.open(CSV_PATH) as stream:
        frame = pd.read_csv(stream)

    available = set(z.namelist())

frame["Patient ID"] = frame["Patient ID"].astype(str)
frame["Image Index"] = frame["Image Index"].astype(str)

# Canonical image paths only.
frame["archive_image_path"] = (
    IMAGE_PREFIX + frame["Image Index"]
)

missing = [
    p for p in frame["archive_image_path"]
    if p not in available
]

if missing:
    raise FileNotFoundError(
        f"{len(missing)} labelled images missing from archive."
    )

if frame["Image Index"].duplicated().any():
    raise ValueError("Duplicate image records detected.")

if frame["Patient ID"].isna().any():
    raise ValueError("Missing patient identifiers detected.")

# --------------------------------------------------
# MULTI-LABEL TARGETS
# --------------------------------------------------

for finding in FINDINGS:
    frame[finding] = (
        frame["Finding Labels"]
        .fillna("")
        .apply(lambda x: int(finding in x.split("|")))
    )

# Separate absence indicator.
frame["No Finding"] = (
    frame["Finding Labels"]
    .fillna("")
    .apply(lambda x: int(x == "No Finding"))
)

# --------------------------------------------------
# PATIENT-LEVEL LABEL AGGREGATION
# --------------------------------------------------

# A patient is represented by the union of findings
# across their radiographs for stratification only.

patient_targets = (
    frame.groupby("Patient ID")[FINDINGS + ["No Finding"]]
    .max()
)

patient_targets = patient_targets.astype(int)

patient_ids = patient_targets.index.to_numpy()
Y = patient_targets.to_numpy()

# --------------------------------------------------
# FIRST SPLIT: 70% TRAIN, 30% TEMPORARY
# --------------------------------------------------

split_1 = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=RANDOM_STATE,
)

train_idx, temporary_idx = next(
    split_1.split(patient_ids.reshape(-1, 1), Y)
)

train_patients = set(patient_ids[train_idx])
temporary_patients = patient_ids[temporary_idx]

# --------------------------------------------------
# SECOND SPLIT: 15% VALIDATION, 15% TEST
# --------------------------------------------------

temporary_targets = patient_targets.loc[
    temporary_patients
].to_numpy()

split_2 = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=RANDOM_STATE,
)

val_idx, test_idx = next(
    split_2.split(
        temporary_patients.reshape(-1, 1),
        temporary_targets,
    )
)

val_patients = set(temporary_patients[val_idx])
test_patients = set(temporary_patients[test_idx])

# --------------------------------------------------
# ASSIGN PARTITIONS TO IMAGE RECORDS
# --------------------------------------------------

def assign_split(patient_id):
    if patient_id in train_patients:
        return "train"
    if patient_id in val_patients:
        return "validation"
    if patient_id in test_patients:
        return "test"
    raise ValueError(f"Unassigned patient: {patient_id}")

frame["split"] = frame["Patient ID"].map(assign_split)

# --------------------------------------------------
# INTEGRITY CHECKS
# --------------------------------------------------

train_ids = set(frame.loc[frame.split == "train", "Patient ID"])
val_ids = set(frame.loc[frame.split == "validation", "Patient ID"])
test_ids = set(frame.loc[frame.split == "test", "Patient ID"])

assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)

assert len(train_ids | val_ids | test_ids) == frame["Patient ID"].nunique()

# --------------------------------------------------
# SAVE MANIFEST
# --------------------------------------------------

columns = [
    "Image Index",
    "Patient ID",
    "Finding Labels",
    "No Finding",
    "split",
    "archive_image_path",
] + FINDINGS

manifest = frame[columns].copy()

output_path = OUTPUT_DIR / "nih_chestxray_patient_splits.csv"
manifest.to_csv(output_path, index=False)

# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("=" * 65)
print("NIH CHEST X-RAY PATIENT-GROUPED SPLITS")
print("=" * 65)

for split in ["train", "validation", "test"]:
    subset = manifest[manifest["split"] == split]

    print(f"\n{split.upper()}")
    print("Images:", len(subset))
    print("Patients:", subset["Patient ID"].nunique())

    print("Finding-positive images:")
    for finding in FINDINGS:
        print(f"  {finding}: {subset[finding].sum()}")

    print("No Finding:", subset["No Finding"].sum())

print("\nPatient overlap:")
print("Train-validation:", len(train_ids & val_ids))
print("Train-test:", len(train_ids & test_ids))
print("Validation-test:", len(val_ids & test_ids))

print("\nTotal images:", len(manifest))
print("Total patients:", manifest["Patient ID"].nunique())
print("Saved:", output_path)

print("\nPatient-grouped split creation completed.")
