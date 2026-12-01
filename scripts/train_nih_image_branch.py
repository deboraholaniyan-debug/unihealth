
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)


# =========================================================
# CONFIGURATION
# =========================================================

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 50
PATIENCE = 8

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.30

EMBEDDING_DIM = 1024
PROJECTION_DIM = 512
NUM_CLASSES = 14

# Prevent extreme weights for very rare findings.
MAX_POS_WEIGHT = 20.0

DATA_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\images\nih_chestxray"
)

EMBEDDING_DIR = DATA_ROOT / "densenet121_embeddings"

EMBEDDING_PATH = (
    EMBEDDING_DIR / "nih_densenet121_embeddings.npy"
)

MANIFEST_PATH = (
    EMBEDDING_DIR / "nih_densenet121_embedding_manifest.csv"
)

OUTPUT_DIR = DATA_ROOT / "image_branch_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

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

NUM_CLASSES = len(FINDINGS)


# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)


# =========================================================
# LOAD EMBEDDINGS AND MANIFEST
# =========================================================

print("=" * 70)
print("UNIhealth NIH IMAGE BRANCH")
print("=" * 70)

if not EMBEDDING_PATH.is_file():
    raise FileNotFoundError(EMBEDDING_PATH)

if not MANIFEST_PATH.is_file():
    raise FileNotFoundError(MANIFEST_PATH)

X = np.load(EMBEDDING_PATH).astype(np.float32)

frame = pd.read_csv(
    MANIFEST_PATH,
    low_memory=False
).reset_index(drop=True)

if X.shape != (len(frame), EMBEDDING_DIM):
    raise ValueError(
        f"Embedding/manifest mismatch: "
        f"{X.shape} versus {len(frame)} rows"
    )

if not np.isfinite(X).all():
    raise ValueError("Non-finite embeddings detected.")

required_columns = {
    "Image Index",
    "Patient ID",
    "Finding Labels",
    "split",
}

missing = required_columns.difference(frame.columns)

if missing:
    raise ValueError(
        f"Missing manifest columns: {sorted(missing)}"
    )

if frame["Image Index"].duplicated().any():
    raise ValueError("Duplicate image identifiers detected.")


# =========================================================
# CONSTRUCT MULTI-LABEL TARGETS
# =========================================================

def encode_findings(label_string):

    labels = set(
        str(label_string).split("|")
    )

    return [
        int(finding in labels)
        for finding in FINDINGS
    ]


Y = np.asarray(
    frame["Finding Labels"].apply(
        encode_findings
    ).tolist(),
    dtype=np.float32
)

if Y.shape != (len(frame), NUM_CLASSES):
    raise ValueError(
        f"Unexpected label matrix shape: {Y.shape}"
    )

if not np.isin(Y, [0.0, 1.0]).all():
    raise ValueError("Targets must be binary.")

# No Finding is not a disease class.
# Its records have zero positive disease findings.
no_finding_mask = (
    frame["Finding Labels"].astype(str) == "No Finding"
)

if np.any(Y[no_finding_mask] != 0):
    raise ValueError(
        "No Finding records contain positive disease labels."
    )


# =========================================================
# VERIFY PATIENT-LEVEL PARTITIONS
# =========================================================

splits = {
    name: np.where(
        frame["split"].values == name
    )[0]
    for name in ["train", "validation", "test"]
}

for name, indices in splits.items():

    if len(indices) == 0:
        raise ValueError(f"Empty partition: {name}")

patient_sets = {
    name: set(frame.iloc[indices]["Patient ID"])
    for name, indices in splits.items()
}

assert not patient_sets["train"] & patient_sets["validation"]
assert not patient_sets["train"] & patient_sets["test"]
assert not patient_sets["validation"] & patient_sets["test"]

train_idx = splits["train"]
val_idx = splits["validation"]
test_idx = splits["test"]

print("\nPartition sizes:")

for name, indices in splits.items():

    print(
        f"{name:12s}: "
        f"{len(indices):5d} images | "
        f"{frame.iloc[indices]['Patient ID'].nunique():5d} patients"
    )

print("\nPatient overlap: zero across all partitions.")


# =========================================================
# TRAINING LABEL DISTRIBUTION
# =========================================================

train_positive = Y[train_idx].sum(axis=0)
train_negative = len(train_idx) - train_positive

if np.any(train_positive == 0):
    raise ValueError(
        "At least one finding has no positive training examples."
    )

# Training-only positive class weighting.
pos_weight = (
    train_negative / train_positive
)

pos_weight = np.clip(
    pos_weight,
    1.0,
    MAX_POS_WEIGHT
).astype(np.float32)

weight_frame = pd.DataFrame({
    "finding": FINDINGS,
    "train_positive": train_positive.astype(int),
    "train_negative": train_negative.astype(int),
    "positive_weight": pos_weight,
})

weight_frame.to_csv(
    OUTPUT_DIR / "training_class_weights.csv",
    index=False
)

print("\nTraining label distribution:")

for i, finding in enumerate(FINDINGS):

    print(
        f"{finding:22s} "
        f"positive={int(train_positive[i]):4d} "
        f"negative={int(train_negative[i]):4d} "
        f"weight={pos_weight[i]:.3f}"
    )


# =========================================================
# DATASET
# =========================================================

class EmbeddingDataset(Dataset):

    def __init__(self, embeddings, labels, indices):

        self.x = torch.tensor(
            embeddings[indices],
            dtype=torch.float32
        )

        self.y = torch.tensor(
            labels[indices],
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


train_dataset = EmbeddingDataset(X, Y, train_idx)
val_dataset = EmbeddingDataset(X, Y, val_idx)
test_dataset = EmbeddingDataset(X, Y, test_idx)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# =========================================================
# IMAGE PROJECTION AND CLASSIFICATION HEAD
# =========================================================

class NIHImageClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(EMBEDDING_DIM, PROJECTION_DIM),
            nn.LayerNorm(PROJECTION_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
        )

        self.classifier = nn.Linear(
            PROJECTION_DIM,
            NUM_CLASSES
        )

    def forward(self, x):

        projected = self.projection(x)

        embedding = F.normalize(
            projected,
            p=2,
            dim=1
        )

        logits = self.classifier(embedding)

        return logits, embedding


model = NIHImageClassifier().to(DEVICE)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nModel architecture:")
print(model)
print("Trainable parameters:", trainable_parameters)


# =========================================================
# LOSS AND OPTIMISER
# =========================================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        pos_weight,
        dtype=torch.float32,
        device=DEVICE
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# =========================================================
# METRIC FUNCTIONS
# =========================================================

def calculate_macro_ap(y_true, probabilities):

    scores = []

    for i in range(NUM_CLASSES):

        if len(np.unique(y_true[:, i])) < 2:
            continue

        scores.append(
            average_precision_score(
                y_true[:, i],
                probabilities[:, i]
            )
        )

    return float(np.mean(scores)) if scores else float("nan")


def run_evaluation(model, loader):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_probabilities = []

    with torch.inference_mode():

        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            logits, _ = model(inputs)

            loss = criterion(logits, targets)

            total_loss += loss.item() * len(inputs)
            total_samples += len(inputs)

            probabilities = torch.sigmoid(logits)

            all_targets.append(
                targets.cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    y_true = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)

    macro_ap = calculate_macro_ap(
        y_true,
        probabilities
    )

    return (
        total_loss / total_samples,
        macro_ap,
        y_true,
        probabilities,
    )


# =========================================================
# TRAINING
# =========================================================

best_macro_ap = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []

checkpoint_path = (
    OUTPUT_DIR / "nih_densenet121_image_branch_best.pt"
)

print("\nStarting classifier training...")

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    total_train_loss = 0.0
    total_train_samples = 0

    for inputs, targets in train_loader:

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits, _ = model(inputs)

        loss = criterion(logits, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_train_loss += loss.item() * len(inputs)
        total_train_samples += len(inputs)

    train_loss = (
        total_train_loss / total_train_samples
    )

    val_loss, val_macro_ap, _, _ = run_evaluation(
        model,
        val_loader
    )

    improved = (
        np.isfinite(val_macro_ap)
        and val_macro_ap > best_macro_ap + 1e-5
    )

    if improved:

        best_macro_ap = val_macro_ap
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": EMBEDDING_DIM,
                "projection_dim": PROJECTION_DIM,
                "num_classes": NUM_CLASSES,
                "findings": FINDINGS,
                "dropout": DROPOUT,
                "best_epoch": best_epoch,
                "best_validation_macro_ap": best_macro_ap,
                "seed": SEED,
            },
            checkpoint_path
        )

    else:

        epochs_without_improvement += 1

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "validation_macro_ap": val_macro_ap,
        "best_checkpoint": improved,
    })

    print(
        f"Epoch {epoch:02d} | "
        f"Train loss: {train_loss:.5f} | "
        f"Validation loss: {val_loss:.5f} | "
        f"Validation macro AP: {val_macro_ap:.5f} | "
        f"Best epoch: {best_epoch}"
    )

    if epochs_without_improvement >= PATIENCE:

        print(
            f"\nEarly stopping at epoch {epoch}."
        )
        break


# =========================================================
# SAVE TRAINING HISTORY
# =========================================================

history_frame = pd.DataFrame(history)

history_frame.to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

if best_epoch == 0:
    raise RuntimeError(
        "No valid validation checkpoint was produced."
    )


# =========================================================
# RESTORE BEST VALIDATION CHECKPOINT
# =========================================================

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("\nRestored best validation checkpoint.")
print("Best epoch:", checkpoint["best_epoch"])
print(
    "Best validation macro AP:",
    checkpoint["best_validation_macro_ap"]
)


# =========================================================
# FINAL HELD-OUT TEST EVALUATION
# =========================================================

test_loss, test_macro_ap, y_true, probabilities = (
    run_evaluation(model, test_loader)
)

predictions = (
    probabilities >= 0.5
).astype(np.int32)

metrics = {
    "test_loss": float(test_loss),
    "macro_average_precision": float(test_macro_ap),
    "micro_average_precision": float(
        average_precision_score(
            y_true.ravel(),
            probabilities.ravel()
        )
    ),
    "macro_f1": float(
        f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    ),
    "micro_f1": float(
        f1_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        )
    ),
    "macro_precision": float(
        precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    ),
    "macro_recall": float(
        recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        )
    ),
    "micro_precision": float(
        precision_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        )
    ),
    "micro_recall": float(
        recall_score(
            y_true,
            predictions,
            average="micro",
            zero_division=0
        )
    ),
    "best_epoch": int(best_epoch),
    "validation_macro_ap": float(best_macro_ap),
    "test_images": int(len(test_idx)),
    "test_patients": int(
        frame.iloc[test_idx]["Patient ID"].nunique()
    ),
    "decision_threshold": 0.5,
}

# Macro AUROC: average only over labels with both classes present.
per_class_auroc = {}

for i, finding in enumerate(FINDINGS):

    if len(np.unique(y_true[:, i])) < 2:
        per_class_auroc[finding] = None
    else:
        per_class_auroc[finding] = float(
            roc_auc_score(
                y_true[:, i],
                probabilities[:, i]
            )
        )

valid_aurocs = [
    value
    for value in per_class_auroc.values()
    if value is not None
]

metrics["macro_auroc"] = (
    float(np.mean(valid_aurocs))
    if valid_aurocs else None
)

metrics["micro_auroc"] = float(
    roc_auc_score(
        y_true.ravel(),
        probabilities.ravel()
    )
)

metrics["per_class_auroc"] = per_class_auroc

# Save per-finding classification report.
report = classification_report(
    y_true,
    predictions,
    target_names=FINDINGS,
    output_dict=True,
    zero_division=0
)

report_frame = pd.DataFrame(report).T

report_frame.to_csv(
    OUTPUT_DIR / "test_classification_report.csv"
)

# Save detailed predictions.
prediction_frame = frame.iloc[test_idx][
    ["Image Index", "Patient ID", "Finding Labels"]
].copy().reset_index(drop=True)

for i, finding in enumerate(FINDINGS):

    prediction_frame[f"true_{finding}"] = y_true[:, i]

    prediction_frame[f"prob_{finding}"] = probabilities[:, i]

    prediction_frame[f"pred_{finding}"] = predictions[:, i]

prediction_frame.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# Save metrics.
with (
    OUTPUT_DIR / "test_metrics.json"
).open("w", encoding="utf-8") as file:

    json.dump(metrics, file, indent=4)

# Save derived No Finding performance separately.
no_finding_true = (
    frame.iloc[test_idx]["Finding Labels"]
    .astype(str)
    .eq("No Finding")
    .to_numpy()
)

no_finding_pred = (
    predictions.sum(axis=1) == 0
)

no_finding_metrics = {
    "true_no_finding_images": int(no_finding_true.sum()),
    "predicted_no_finding_images": int(no_finding_pred.sum()),
    "precision": float(
        precision_score(
            no_finding_true,
            no_finding_pred,
            zero_division=0
        )
    ),
    "recall": float(
        recall_score(
            no_finding_true,
            no_finding_pred,
            zero_division=0
        )
    ),
    "f1": float(
        f1_score(
            no_finding_true,
            no_finding_pred,
            zero_division=0
        )
    ),
}

with (
    OUTPUT_DIR / "no_finding_metrics.json"
).open("w", encoding="utf-8") as file:

    json.dump(no_finding_metrics, file, indent=4)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("NIH IMAGE BRANCH TEST RESULTS")
print("=" * 70)

print("Best epoch:", best_epoch)
print("Test loss:", round(test_loss, 5))
print("Macro AUROC:", metrics["macro_auroc"])
print("Micro AUROC:", metrics["micro_auroc"])
print("Macro AP:", round(test_macro_ap, 5))
print("Micro AP:", round(metrics["micro_average_precision"], 5))
print("Macro F1:", round(metrics["macro_f1"], 5))
print("Micro F1:", round(metrics["micro_f1"], 5))
print("Macro precision:", round(metrics["macro_precision"], 5))
print("Macro recall:", round(metrics["macro_recall"], 5))

print("\nPer-finding AUROC:")

for finding, value in per_class_auroc.items():

    print(
        f"{finding:22s}: "
        f"{value if value is not None else 'Not estimable'}"
    )

print("\nDerived No Finding evaluation:")
print(json.dumps(no_finding_metrics, indent=4))

print("\nSaved outputs:")
print("Checkpoint:", checkpoint_path)
print("Training history:", OUTPUT_DIR / "training_history.csv")
print("Test metrics:", OUTPUT_DIR / "test_metrics.json")
print("Classification report:", OUTPUT_DIR / "test_classification_report.csv")
print("Predictions:", OUTPUT_DIR / "test_predictions.csv")

print("\nImage branch training and evaluation completed.")
