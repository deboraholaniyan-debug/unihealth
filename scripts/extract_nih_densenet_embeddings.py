
from pathlib import Path
import json
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models import densenet121, DenseNet121_Weights


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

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

OUTPUT_DIR = (
    DATA_ROOT / "densenet121_embeddings"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 16
IMAGE_SIZE = 224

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


# ---------------------------------------------------------
# LOAD PATIENT-GROUPED MANIFEST
# ---------------------------------------------------------

frame = pd.read_csv(SPLIT_PATH).reset_index(drop=True)

required_columns = {
    "Image Index",
    "Patient ID",
    "Finding Labels",
    "split",
}

missing_columns = required_columns.difference(frame.columns)

if missing_columns:
    raise ValueError(
        f"Missing manifest columns: {sorted(missing_columns)}"
    )

if frame["Image Index"].duplicated().any():
    raise ValueError("Duplicate image records detected.")

if frame["Patient ID"].isna().any():
    raise ValueError("Missing patient identifiers detected.")

# Ensure the patient partitions remain disjoint.
patient_sets = {
    split: set(
        frame.loc[frame["split"] == split, "Patient ID"]
    )
    for split in ["train", "validation", "test"]
}

assert not patient_sets["train"] & patient_sets["validation"]
assert not patient_sets["train"] & patient_sets["test"]
assert not patient_sets["validation"] & patient_sets["test"]


# ---------------------------------------------------------
# EXTRACT CANONICAL IMAGE COPIES IF NECESSARY
# ---------------------------------------------------------

print("Checking image files...")

missing_images = []

with zipfile.ZipFile(ARCHIVE, "r") as archive:
    archive_names = set(archive.namelist())

    for filename in frame["Image Index"].astype(str):
        destination = IMAGE_DIR / filename

        if destination.exists():
            continue

        archive_path = f"sample/images/{filename}"

        if archive_path not in archive_names:
            missing_images.append(filename)
            continue

        with archive.open(archive_path) as source:
            with destination.open("wb") as target:
                target.write(source.read())

if missing_images:
    raise FileNotFoundError(
        f"{len(missing_images)} images missing. "
        f"Examples: {missing_images[:10]}"
    )

frame["image_path"] = frame["Image Index"].apply(
    lambda name: str(IMAGE_DIR / str(name))
)

for path in frame["image_path"]:
    if not Path(path).is_file():
        raise FileNotFoundError(path)


# ---------------------------------------------------------
# IMAGE DATASET
# ---------------------------------------------------------

weights = DenseNet121_Weights.DEFAULT
image_transform = weights.transforms()

class NIHImageDataset(Dataset):

    def __init__(self, dataframe, transform):
        self.frame = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = row["image_path"]

        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(
                f"Could not decode image: {path}"
            ) from exc

        return image


dataset = NIHImageDataset(frame, image_transform)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False,
)


# ---------------------------------------------------------
# LOAD PRETRAINED DENSENET-121
# ---------------------------------------------------------

print("\nLoading pretrained DenseNet-121...")

model = densenet121(weights=weights)
model = model.to(DEVICE)
model.eval()

# The classifier is not used.
# DenseNet feature maps are pooled to 1,024 dimensions.

embeddings = []

print("\nExtracting image representations...")

with torch.inference_mode():

    for batch_number, images in enumerate(loader, start=1):

        images = images.to(DEVICE)

        features = model.features(images)
        features = F.relu(features, inplace=False)

        pooled = F.adaptive_avg_pool2d(
            features,
            output_size=(1, 1)
        )

        pooled = torch.flatten(pooled, start_dim=1)

        embeddings.append(
            pooled.cpu().numpy().astype(np.float32)
        )

        if batch_number % 25 == 0 or batch_number == len(loader):
            print(
                f"Batch {batch_number}/{len(loader)} "
                f"| Images processed: "
                f"{min(batch_number * BATCH_SIZE, len(frame))}"
            )


# ---------------------------------------------------------
# SAVE EMBEDDINGS AND MANIFEST
# ---------------------------------------------------------

embedding_matrix = np.concatenate(
    embeddings,
    axis=0
)

if embedding_matrix.shape != (len(frame), 1024):
    raise RuntimeError(
        f"Unexpected embedding shape: {embedding_matrix.shape}"
    )

if not np.isfinite(embedding_matrix).all():
    raise RuntimeError("Non-finite embeddings detected.")

embedding_path = OUTPUT_DIR / "nih_densenet121_embeddings.npy"

np.save(embedding_path, embedding_matrix)

# Keep the original row order: manifest row i corresponds
# exactly to embedding_matrix[i].

manifest_path = (
    OUTPUT_DIR / "nih_densenet121_embedding_manifest.csv"
)

frame.to_csv(manifest_path, index=False)

metadata = {
    "backbone": "DenseNet-121",
    "weights": "DenseNet121_Weights.DEFAULT",
    "feature_dimension": 1024,
    "image_size": IMAGE_SIZE,
    "number_of_images": int(len(frame)),
    "number_of_patients": int(frame["Patient ID"].nunique()),
    "device": str(DEVICE),
    "embedding_method": "Global average pooled DenseNet feature maps",
    "backbone_frozen": True,
    "findings": FINDINGS,
    "split_patient_counts": {
        split: int(frame.loc[
            frame["split"] == split, "Patient ID"
        ].nunique())
        for split in ["train", "validation", "test"]
    },
}

metadata_path = OUTPUT_DIR / "extraction_metadata.json"

with metadata_path.open("w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)

print("\n" + "=" * 65)
print("DENSENET-121 IMAGE EMBEDDING EXTRACTION")
print("=" * 65)

print("Embedding matrix:", embedding_matrix.shape)
print("Feature dimension:", embedding_matrix.shape[1])
print("Images processed:", len(frame))
print("Unique patients:", frame["Patient ID"].nunique())
print("Finite values:", bool(np.isfinite(embedding_matrix).all()))

print("\nSplit distribution:")
print(frame.groupby("split").size().to_string())

print("\nPatient distribution:")
print(
    frame.groupby("split")["Patient ID"]
    .nunique()
    .to_string()
)

print("\nEmbeddings:", embedding_path)
print("Manifest:", manifest_path)
print("Metadata:", metadata_path)

print("\nExtraction and integrity checks passed.")
