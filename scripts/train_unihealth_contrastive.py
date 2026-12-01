
import sys
from pathlib import Path
import copy
import random

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit

from unihealth.representation import UniHealthEncoder
from unihealth.representation_data import UniHealthFeatureBuilder
from unihealth.contrastive import patient_aware_contrastive_loss


# ==================================================
# 1. Configuration
# ==================================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
TEMPERATURE = 0.07
EMBEDDING_DIM = 512
PATIENCE = 5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

DEVICE = torch.device("cpu")

DATA_PATH = PROJECT_ROOT / "data/processed/landmark_feature_matrix.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Load and partition data by patient
# ==================================================

print("Loading landmark feature matrix...")

df = pd.read_csv(DATA_PATH, low_memory=False)

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED,
)

train_idx, val_idx = next(
    splitter.split(df, groups=df["uniquepid"])
)

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()

assert set(train_df["uniquepid"]).isdisjoint(
    set(val_df["uniquepid"])
)

print("Training rows:", len(train_df))
print("Validation rows:", len(val_df))
print("Training patients:", train_df["uniquepid"].nunique())
print("Validation patients:", val_df["uniquepid"].nunique())


# ==================================================
# 3. Fit preprocessing on training data only
# ==================================================

print("\nFitting feature preprocessing...")

builder = UniHealthFeatureBuilder()
builder.fit(train_df)

train_data = builder.transform(train_df)

# Retain one landmark per validation patient.
# This prevents repeated landmarks from the same patient
# appearing as separate validation observations.

val_eval_df = (
    val_df.sort_values(
        ["uniquepid", "landmark_offset"]
    )
    .drop_duplicates(
        "uniquepid",
        keep="first",
    )
    .copy()
)

val_data = builder.transform(val_eval_df)

dimensions = builder.dimensions()

print(
    "Clinical input dimensions:",
    dimensions["clinical_input_dim"],
)

print(
    "Physiological input dimensions:",
    dimensions["physiological_input_dim"],
)


# ==================================================
# 4. Build paired-modality datasets
# ==================================================

train_paired = (
    train_data["clinical_available"]
    & train_data["physiological_available"]
)

val_paired = (
    val_data["clinical_available"]
    & val_data["physiological_available"]
)

train_patient_ids = pd.factorize(
    train_df.loc[train_paired, "uniquepid"]
)[0]

val_patient_ids = pd.factorize(
    val_eval_df.loc[val_paired, "uniquepid"]
)[0]


def make_dataset(data, paired, patient_ids):

    return TensorDataset(
        torch.from_numpy(data["clinical_x"][paired]),
        torch.from_numpy(data["physiological_x"][paired]),
        torch.from_numpy(data["clinical_quality"][paired]),
        torch.from_numpy(data["physiological_quality"][paired]),
        torch.from_numpy(data["clinical_available"][paired]),
        torch.from_numpy(data["physiological_available"][paired]),
        torch.tensor(patient_ids, dtype=torch.long),
    )


train_dataset = make_dataset(
    train_data,
    train_paired,
    train_patient_ids,
)

val_dataset = make_dataset(
    val_data,
    val_paired,
    val_patient_ids,
)

if len(train_dataset) < BATCH_SIZE:
    raise ValueError(
        "Insufficient paired training observations."
    )

if len(val_dataset) < BATCH_SIZE:
    raise ValueError(
        "Insufficient paired validation observations for full batches."
    )

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
    generator=torch.Generator().manual_seed(SEED),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    drop_last=True,
)

print("\nPaired training observations:", len(train_dataset))
print("Paired validation observations:", len(val_dataset))
print(
    "Validation observations used:",
    len(val_loader) * BATCH_SIZE,
)


# ==================================================
# 5. Initialise UniHealth encoders
# ==================================================

model = UniHealthEncoder(
    clinical_input_dim=dimensions["clinical_input_dim"],
    physiological_input_dim=dimensions["physiological_input_dim"],
    embedding_dim=EMBEDDING_DIM,
).to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


# ==================================================
# 6. Validation function
# ==================================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch in loader:

            (
                clinical_x,
                physiological_x,
                clinical_quality,
                physiological_quality,
                clinical_available,
                physiological_available,
                patient_ids,
            ) = batch

            output = model(
                clinical_x=clinical_x.to(DEVICE),
                physiological_x=physiological_x.to(DEVICE),
                clinical_quality=clinical_quality.to(DEVICE),
                physiological_quality=physiological_quality.to(DEVICE),
                clinical_available=clinical_available.to(DEVICE),
                physiological_available=physiological_available.to(DEVICE),
            )

            loss = patient_aware_contrastive_loss(
                output["clinical_embedding"],
                output["physiological_embedding"],
                patient_ids.to(DEVICE),
                temperature=TEMPERATURE,
            )

            batch_size = len(patient_ids)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError(
            "No validation batches were evaluated."
        )

    return total_loss / total_samples


# ==================================================
# 7. Establish untrained validation reference
# ==================================================

initial_val_loss = evaluate(
    model,
    val_loader,
)

print(
    "\nInitial validation loss (untrained):",
    f"{initial_val_loss:.4f}",
)

# Preserve the untrained model as the initial best checkpoint.
# Training must improve on this reference to replace it.

best_val_loss = initial_val_loss
best_epoch = 0
best_state = copy.deepcopy(model.state_dict())

epochs_without_improvement = 0
history = []


# ==================================================
# 8. Contrastive training
# ==================================================

print("\nStarting UniHealth contrastive training...")
print("------------------------------------------")

for epoch in range(1, EPOCHS + 1):

    model.train()

    running_loss = 0.0
    processed_samples = 0

    for batch in train_loader:

        (
            clinical_x,
            physiological_x,
            clinical_quality,
            physiological_quality,
            clinical_available,
            physiological_available,
            patient_ids,
        ) = batch

        optimizer.zero_grad(set_to_none=True)

        output = model(
            clinical_x=clinical_x.to(DEVICE),
            physiological_x=physiological_x.to(DEVICE),
            clinical_quality=clinical_quality.to(DEVICE),
            physiological_quality=physiological_quality.to(DEVICE),
            clinical_available=clinical_available.to(DEVICE),
            physiological_available=physiological_available.to(DEVICE),
        )

        loss = patient_aware_contrastive_loss(
            output["clinical_embedding"],
            output["physiological_embedding"],
            patient_ids.to(DEVICE),
            temperature=TEMPERATURE,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite contrastive loss encountered."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        batch_size = len(patient_ids)

        running_loss += loss.item() * batch_size
        processed_samples += batch_size

    train_loss = running_loss / processed_samples

    val_loss = evaluate(
        model,
        val_loader,
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Validation loss: {val_loss:.4f}"
    )

    # Save only when validation performance improves
    if val_loss < best_val_loss - 1e-4:

        best_val_loss = val_loss
        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping triggered.")
        break


# ==================================================
# 9. Restore best model
# ==================================================

model.load_state_dict(best_state)

if best_epoch == 0:
    print(
        "\nWARNING: Training did not improve "
        "on the untrained validation reference."
    )


# ==================================================
# 10. Save model and preprocessing
# ==================================================

checkpoint = {
    "model_state_dict": model.state_dict(),
    "clinical_input_dim": dimensions["clinical_input_dim"],
    "physiological_input_dim": dimensions["physiological_input_dim"],
    "embedding_dim": EMBEDDING_DIM,
    "temperature": TEMPERATURE,
    "best_epoch": best_epoch,
    "best_validation_loss": best_val_loss,
    "initial_validation_loss": initial_val_loss,
    "seed": SEED,
}

torch.save(
    checkpoint,
    MODEL_DIR / "unihealth_contrastive.pt",
)

joblib.dump(
    builder,
    MODEL_DIR / "unihealth_preprocessor.joblib",
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    MODEL_DIR / "contrastive_training_history.csv",
    index=False,
)


# ==================================================
# 11. Training summary
# ==================================================

print("\nTraining completed")
print("------------------")

print("Initial validation loss:", round(initial_val_loss, 4))
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_val_loss, 4))

print(
    "Validation improvement:",
    round(initial_val_loss - best_val_loss, 4),
)

print(
    "Model saved:",
    MODEL_DIR / "unihealth_contrastive.pt",
)

print(
    "Preprocessor saved:",
    MODEL_DIR / "unihealth_preprocessor.joblib",
)

print(
    "Training history saved:",
    MODEL_DIR / "contrastive_training_history.csv",
)

print("Training observations:", len(train_dataset))
print("Validation observations:", len(val_dataset))
