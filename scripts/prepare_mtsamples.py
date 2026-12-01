
from pathlib import Path
import zipfile
import pandas as pd

ARCHIVE = Path(r"C:\Users\USER\Desktop\github-tins\archive (3).zip")
OUTPUT_DIR = Path(r"C:\Users\USER\Documents\UniHealth_Data\text\mtsamples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "mtsamples.csv"

with zipfile.ZipFile(ARCHIVE, "r") as archive:
    matches = [
        name for name in archive.namelist()
        if Path(name).name.lower() == "mtsamples.csv"
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one mtsamples.csv; found: {matches}"
        )

    with archive.open(matches[0]) as source:
        frame = pd.read_csv(source)

frame.columns = frame.columns.str.strip()

if "transcription" not in frame.columns:
    raise ValueError(f"Transcription column missing: {frame.columns.tolist()}")

if "medical_specialty" not in frame.columns:
    raise ValueError(f"Medical specialty column missing: {frame.columns.tolist()}")

frame = frame.dropna(
    subset=["transcription", "medical_specialty"]
).copy()

frame["transcription"] = frame["transcription"].astype(str).str.strip()
frame["medical_specialty"] = frame["medical_specialty"].astype(str).str.strip()

frame = frame[
    (frame["transcription"] != "") &
    (frame["medical_specialty"] != "")
].reset_index(drop=True)

frame.to_csv(OUTPUT_CSV, index=False)

print("=" * 60)
print("MTSAMPLES DATASET AUDIT")
print("=" * 60)
print("Source archive:", matches[0])
print("Records:", len(frame))
print("Columns:", frame.columns.tolist())
print("Unique specialties:", frame["medical_specialty"].nunique())
print("Duplicate transcriptions:", frame["transcription"].duplicated().sum())
print("Missing values:")
print(frame.isna().sum().to_string())

print("\nSpecialty distribution:")
print(frame["medical_specialty"].value_counts().to_string())

print("\nSample transcription:")
print(frame["transcription"].iloc[0][:500])

print("\nSaved:", OUTPUT_CSV)
