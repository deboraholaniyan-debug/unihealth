
from pathlib import Path
import zipfile
import pandas as pd

ARCHIVE = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (5).zip"
)

DATA_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\images\nih_chestxray"
)

SPLIT_PATH = (
    DATA_ROOT / "splits" / "nih_chestxray_patient_splits.csv"
)

IMAGE_DIR = DATA_ROOT / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

frame = pd.read_csv(SPLIT_PATH)

extracted = 0
missing = []

with zipfile.ZipFile(ARCHIVE) as z:
    for _, row in frame.iterrows():
        filename = str(row["Image Index"])
        archive_path = f"sample/images/{filename}"
        destination = IMAGE_DIR / filename

        if not destination.exists():
            try:
                with z.open(archive_path) as source:
                    with destination.open("wb") as target:
                        target.write(source.read())
                extracted += 1
            except KeyError:
                missing.append(filename)

if missing:
    raise FileNotFoundError(
        f"{len(missing)} images could not be extracted: {missing[:10]}"
    )

frame["image_path"] = frame["Image Index"].apply(
    lambda name: str(IMAGE_DIR / name)
)

invalid = [
    path for path in frame["image_path"]
    if not Path(path).is_file()
]

if invalid:
    raise FileNotFoundError(
        f"{len(invalid)} extracted images are missing."
    )

output = DATA_ROOT / "nih_chestxray_training_manifest.csv"
frame.to_csv(output, index=False)

print("=" * 65)
print("NIH CHEST X-RAY EXTRACTION")
print("=" * 65)
print("Images in manifest:", len(frame))
print("Newly extracted:", extracted)
print("Existing images reused:", len(frame) - extracted)
print("Missing images:", len(missing))
print("Unique patients:", frame["Patient ID"].nunique())
print("Patient overlap:",
      frame.groupby("split")["Patient ID"].nunique().to_dict())
print("Image directory:", IMAGE_DIR)
print("Training manifest:", output)

print("\nExtraction and integrity checks passed.")
