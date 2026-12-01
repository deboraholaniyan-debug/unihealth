
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from unihealth.temporal_data import (
    build_temporal_datasets,
    collate_stay_sequences,
)

train_dataset, val_dataset, summary = build_temporal_datasets(
    matrix_path=ROOT / "data" / "processed" / "landmark_feature_matrix.csv",
    preprocessor_path=ROOT / "models" / "unihealth_preprocessor.joblib",
    test_size=0.20,
    random_state=42,
)

print("\n========== TEMPORAL DATA SUMMARY ==========")
for key, value in summary.items():
    print(f"{key}: {value}")

loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_stay_sequences,
)

batch = next(iter(loader))

print("\n========== FIRST BATCH ==========")
for key, value in batch.items():
    if isinstance(value, torch.Tensor):
        print(f"{key}: shape={tuple(value.shape)}, dtype={value.dtype}")
    else:
        print(f"{key}: {value}")

assert batch["clinical_x"].ndim == 3
assert batch["physiological_x"].ndim == 3
assert batch["time_hours"].ndim == 2
assert batch["padding_mask"].dtype == torch.bool
assert batch["loss_mask"].dtype == torch.bool
assert not torch.any(batch["loss_mask"] & batch["padding_mask"])

observed_labels = batch["labels"][batch["loss_mask"]]
assert torch.all((observed_labels == 0) | (observed_labels == 1))

for i, length in enumerate(batch["lengths"].tolist()):
    valid_times = batch["time_hours"][i, :length]
    assert torch.all(valid_times[1:] >= valid_times[:-1])

print("\nTemporal data integrity checks passed.")
