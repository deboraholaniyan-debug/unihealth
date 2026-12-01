
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from unihealth.end_to_end import UniHealthEndToEnd
from unihealth.temporal_data import (
    build_temporal_datasets,
    collate_stay_sequences,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SEED = 42
BATCH_SIZE = 8
MAX_EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0

DATA_PATH = ROOT / "data" / "processed" / "landmark_feature_matrix.csv"
PREPROCESSOR_PATH = ROOT / "models" / "unihealth_preprocessor.joblib"
INITIAL_CHECKPOINT = ROOT / "models" / "unihealth_end_to_end_initialised.pt"

OUTPUT_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)

BEST_CHECKPOINT = OUTPUT_DIR / "unihealth_supervised_best.pt"
HISTORY_PATH = OUTPUT_DIR / "unihealth_supervised_history.csv"

DEVICE = torch.device("cpu")


# ---------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ---------------------------------------------------------
# Prepare temporal datasets
# ---------------------------------------------------------

train_dataset, val_dataset, data_summary = build_temporal_datasets(
    matrix_path=DATA_PATH,
    preprocessor_path=PREPROCESSOR_PATH,
    test_size=0.20,
    random_state=SEED,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_stay_sequences,
    num_workers=0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_stay_sequences,
    num_workers=0,
)

print("\n========== DATA PARTITION ==========")
for key, value in data_summary.items():
    print(f"{key}: {value}")


# ---------------------------------------------------------
# Calculate positive class weight from training labels only
# ---------------------------------------------------------

train_positive = data_summary["train_labels"]["positive_landmarks"]
train_negative = data_summary["train_labels"]["negative_landmarks"]

if train_positive == 0 or train_negative == 0:
    raise RuntimeError("Training partition must contain both outcome classes.")

positive_weight_value = train_negative / train_positive
positive_weight = torch.tensor(
    [positive_weight_value],
    dtype=torch.float32,
    device=DEVICE,
)

print("\nPositive class weight:", positive_weight_value)


# ---------------------------------------------------------
# Initialise model
# ---------------------------------------------------------

sample = next(iter(DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=collate_stay_sequences,
)))

model = UniHealthEndToEnd(
    clinical_input_dim=sample["clinical_x"].shape[-1],
    physiological_input_dim=sample["physiological_x"].shape[-1],
    embedding_dim=512,
    num_heads=8,
    num_temporal_layers=2,
    feedforward_dim=1024,
    dropout=0.1,
).to(DEVICE)


# ---------------------------------------------------------
# Load contrastively initialised model checkpoint
# ---------------------------------------------------------

if not INITIAL_CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Initial checkpoint not found: {INITIAL_CHECKPOINT}"
    )

checkpoint = torch.load(
    INITIAL_CHECKPOINT,
    map_location=DEVICE,
    weights_only=False,
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    initial_state = checkpoint["model_state_dict"]
elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    initial_state = checkpoint["state_dict"]
else:
    initial_state = checkpoint

model.load_state_dict(initial_state, strict=True)

print("\nInitial UniHealth checkpoint loaded successfully.")


# ---------------------------------------------------------
# Freeze pretrained modality encoders
# ---------------------------------------------------------

for parameter in model.representation.clinical_encoder.parameters():
    parameter.requires_grad = False

for parameter in model.representation.physiological_encoder.parameters():
    parameter.requires_grad = False

trainable_parameters = [
    parameter for parameter in model.parameters()
    if parameter.requires_grad
]

trainable_count = sum(
    parameter.numel() for parameter in trainable_parameters
)

frozen_count = sum(
    parameter.numel() for parameter in model.parameters()
    if not parameter.requires_grad
)

print("\n========== PARAMETER CONFIGURATION ==========")
print("Trainable parameters:", trainable_count)
print("Frozen parameters:", frozen_count)

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ---------------------------------------------------------
# Forward pass
# ---------------------------------------------------------


def forward_batch(batch):
    padding_mask = batch["padding_mask"].to(DEVICE)

    # Padded positions contain no observations. Mark them as
    # computationally available so the fusion module can process
    # the flattened batch without raising an availability error.
    # The temporal padding mask prevents these positions from
    # contributing to valid temporal attention.
    clinical_available = (
        batch["clinical_available"].to(DEVICE) | padding_mask
    )

    physiological_available = (
        batch["physiological_available"].to(DEVICE) | padding_mask
    )

    return model(
        clinical_x=batch["clinical_x"].to(DEVICE),
        physiological_x=batch["physiological_x"].to(DEVICE),
        clinical_quality=batch["clinical_quality"].to(DEVICE),
        physiological_quality=batch["physiological_quality"].to(DEVICE),
        clinical_available=clinical_available,
        physiological_available=physiological_available,
        time_hours=batch["time_hours"].to(DEVICE),
        padding_mask=padding_mask,
    )



# ---------------------------------------------------------
# Masked supervised loss
# ---------------------------------------------------------

def masked_loss(logits, labels, loss_mask):
    valid_logits = logits[loss_mask]
    valid_labels = labels[loss_mask]

    if valid_labels.numel() == 0:
        return None

    return F.binary_cross_entropy_with_logits(
        valid_logits,
        valid_labels,
        pos_weight=positive_weight,
        reduction="mean",
    )


# ---------------------------------------------------------
# Training epoch
# ---------------------------------------------------------

def train_one_epoch():
    model.train()

    # Keep the pretrained encoders frozen and in evaluation mode.
    model.representation.clinical_encoder.eval()
    model.representation.physiological_encoder.eval()

    total_loss = 0.0
    total_observations = 0
    total_batches = 0

    for batch in train_loader:
        optimizer.zero_grad(set_to_none=True)

        output = forward_batch(batch)

        logits = output["logits"]
        labels = batch["labels"].to(DEVICE)
        loss_mask = batch["loss_mask"].to(DEVICE)

        loss = masked_loss(logits, labels, loss_mask)

        if loss is None:
            continue

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=GRAD_CLIP,
        )

        optimizer.step()

        n_observed = int(loss_mask.sum().item())

        total_loss += loss.item() * n_observed
        total_observations += n_observed
        total_batches += 1

    if total_observations == 0:
        raise RuntimeError("No eligible training observations found.")

    return total_loss / total_observations, total_batches


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

@torch.no_grad()
def evaluate():
    model.eval()

    all_labels = []
    all_probabilities = []

    total_loss = 0.0
    total_observations = 0

    for batch in val_loader:
        output = forward_batch(batch)

        logits = output["logits"]
        labels = batch["labels"].to(DEVICE)
        loss_mask = batch["loss_mask"].to(DEVICE)

        loss = masked_loss(logits, labels, loss_mask)

        if loss is None:
            continue

        n_observed = int(loss_mask.sum().item())

        total_loss += loss.item() * n_observed
        total_observations += n_observed

        probabilities = torch.sigmoid(logits[loss_mask])

        all_labels.extend(
            labels[loss_mask].cpu().numpy().tolist()
        )
        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )

    y_true = np.asarray(all_labels, dtype=np.int32)
    y_prob = np.asarray(all_probabilities, dtype=np.float64)

    if total_observations == 0:
        raise RuntimeError("No eligible validation observations found.")

    if len(np.unique(y_true)) < 2:
        raise RuntimeError("Validation data must contain both classes.")

    metrics = {
        "validation_loss": total_loss / total_observations,
        "validation_ap": average_precision_score(y_true, y_prob),
        "validation_auc": roc_auc_score(y_true, y_prob),
        "validation_brier": brier_score_loss(y_true, y_prob),
        "validation_positives": int(y_true.sum()),
        "validation_negatives": int(len(y_true) - y_true.sum()),
    }

    return metrics


# ---------------------------------------------------------
# Training loop and early stopping
# ---------------------------------------------------------

history = []
best_validation_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0
best_state = None

print("\n========== SUPERVISED TEMPORAL TRAINING ==========")

for epoch in range(1, MAX_EPOCHS + 1):

    train_loss, batches = train_one_epoch()
    validation = evaluate()

    record = {
        "epoch": epoch,
        "train_loss": train_loss,
        **validation,
    }

    history.append(record)

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train loss: {train_loss:.5f} | "
        f"Val loss: {validation['validation_loss']:.5f} | "
        f"Val AP: {validation['validation_ap']:.5f} | "
        f"Val AUC: {validation['validation_auc']:.5f} | "
        f"Val Brier: {validation['validation_brier']:.5f}"
    )

    if validation["validation_loss"] < best_validation_loss:
        best_validation_loss = validation["validation_loss"]
        best_epoch = epoch
        epochs_without_improvement = 0

        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            {
                "model_state_dict": best_state,
                "epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "validation_metrics": validation,
                "positive_class_weight": positive_weight_value,
                "seed": SEED,
                "frozen_encoders": True,
                "clinical_input_dim": sample["clinical_x"].shape[-1],
                "physiological_input_dim": sample["physiological_x"].shape[-1],
            },
            BEST_CHECKPOINT,
        )

        print("  Best checkpoint saved.")

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print(f"\nEarly stopping at epoch {epoch}.")
        break


# ---------------------------------------------------------
# Restore best model and save training history
# ---------------------------------------------------------

if best_state is None:
    raise RuntimeError("Training did not produce a valid checkpoint.")

model.load_state_dict(best_state)

import pandas as pd

pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

print("\n========== TRAINING COMPLETE ==========")
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_validation_loss, 6))
print("Checkpoint:", BEST_CHECKPOINT)
print("Training history:", HISTORY_PATH)

print("\nBest validation metrics:")
for key, value in history[best_epoch - 1].items():
    print(f"{key}: {value}")
