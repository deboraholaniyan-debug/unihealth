
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight


ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\audio\icbhi"
)

EMBEDDING_DIR = DATA_ROOT / "processed_16khz" / "wav2vec2_embeddings"

EMBEDDING_PATH = EMBEDDING_DIR / "wav2vec2_embeddings.npy"
MANIFEST_PATH = EMBEDDING_DIR / "wav2vec2_embedding_manifest.csv"

RESULTS_DIR = DATA_ROOT / "processed_16khz" / "audio_branch_results"
MODEL_DIR = ROOT / "models"

CHECKPOINT_PATH = MODEL_DIR / "icbhi_audio_branch.pt"

SEED = 42
EMBEDDING_DIM = 768
PROJECTION_DIM = 512
NUM_CLASSES = 4

BATCH_SIZE = 128
MAX_EPOCHS = 50
PATIENCE = 8
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2

CLASS_NAMES = [
    "normal",
    "wheeze_only",
    "crackles_only",
    "crackles_and_wheezes",
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class AudioProjectionClassifier(nn.Module):
    """
    Maps frozen wav2vec 2.0 representations into UniHealth's
    512-dimensional shared embedding space and predicts four classes.
    """

    def __init__(
        self,
        input_dim=EMBEDDING_DIM,
        projection_dim=PROJECTION_DIM,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
    ):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, projection_dim),
            nn.LayerNorm(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(projection_dim, num_classes)

    def forward(self, x):
        embedding = self.projection(x)
        embedding = nn.functional.normalize(
            embedding,
            p=2,
            dim=1,
        )

        logits = self.classifier(embedding)

        return logits, embedding


def load_data():
    if not EMBEDDING_PATH.exists():
        raise FileNotFoundError(
            f"Embedding matrix not found: {EMBEDDING_PATH}"
        )

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Embedding manifest not found: {MANIFEST_PATH}"
        )

    frame = pd.read_csv(MANIFEST_PATH, low_memory=False)
    embeddings = np.load(EMBEDDING_PATH)

    required = {
        "embedding_row",
        "cycle_id",
        "patient_id",
        "split",
        "cycle_label",
        "cycle_label_name",
    }

    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    if len(frame) != len(embeddings):
        raise ValueError("Manifest and embedding row counts do not match.")

    if not np.array_equal(
        frame["embedding_row"].to_numpy(),
        np.arange(len(frame)),
    ):
        raise ValueError("Embedding row order is inconsistent.")

    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-dimensional embeddings, "
            f"received {embeddings.shape[1]}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains non-finite values.")

    if frame["cycle_id"].duplicated().any():
        raise ValueError("Duplicate cycle identifiers found.")

    if frame["cycle_label"].isna().any():
        raise ValueError("Missing class labels found.")

    frame["cycle_label"] = frame["cycle_label"].astype(int)

    if not set(frame["cycle_label"].unique()).issubset(set(range(NUM_CLASSES))):
        raise ValueError("Unexpected class label detected.")

    if not set(frame["split"].unique()).issubset(
        {"train", "validation", "test"}
    ):
        raise ValueError("Unexpected split assignment.")

    # Verify the expected class-label mapping.
    observed_mapping = (
        frame.groupby("cycle_label")["cycle_label_name"]
        .agg(lambda values: values.mode().iloc[0])
        .to_dict()
    )

    for label, expected_name in enumerate(CLASS_NAMES):
        if observed_mapping.get(label) != expected_name:
            raise ValueError(
                f"Class mapping mismatch for label {label}: "
                f"{observed_mapping.get(label)}"
            )

    # Confirm that no patient occurs in more than one partition.
    patient_sets = {
        split: set(frame.loc[frame["split"] == split, "patient_id"])
        for split in ["train", "validation", "test"]
    }

    for first, second in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:
        overlap = patient_sets[first].intersection(patient_sets[second])

        if overlap:
            raise ValueError(
                f"Patient leakage between {first} and {second}: "
                f"{len(overlap)} patients."
            )

    return frame, embeddings


def make_loader(frame, embeddings, split, shuffle=False):
    selected = frame["split"].eq(split).to_numpy()

    x = torch.tensor(
        embeddings[selected],
        dtype=torch.float32,
    )

    y = torch.tensor(
        frame.loc[selected, "cycle_label"].to_numpy(),
        dtype=torch.long,
    )

    dataset = TensorDataset(x, y)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
    )


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits, _ = model(x)
            loss = criterion(logits, y)

            batch_size = y.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = logits.argmax(dim=1)

            all_labels.extend(y.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    labels = np.asarray(all_labels)
    predictions = np.asarray(all_predictions)

    return {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            labels,
            predictions,
        ),
        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "labels": labels,
        "predictions": predictions,
    }


def main():
    set_seed()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = torch.device("cpu")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    frame, embeddings = load_data()

    train_frame = frame[frame["split"] == "train"]
    validation_frame = frame[frame["split"] == "validation"]
    test_frame = frame[frame["split"] == "test"]

    print("=" * 68)
    print("UNIhealth ICBHI AUDIO BRANCH TRAINING")
    print("=" * 68)

    for name, subset in [
        ("Training", train_frame),
        ("Validation", validation_frame),
        ("Test", test_frame),
    ]:
        print(
            f"{name}: {len(subset):,} cycles, "
            f"{subset['patient_id'].nunique()} patients"
        )

    print("\nTraining class distribution:")
    print(
        train_frame["cycle_label_name"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .to_string()
    )

    train_loader = make_loader(
        frame,
        embeddings,
        "train",
        shuffle=True,
    )

    validation_loader = make_loader(
        frame,
        embeddings,
        "validation",
        shuffle=False,
    )

    test_loader = make_loader(
        frame,
        embeddings,
        "test",
        shuffle=False,
    )

    y_train = train_frame["cycle_label"].to_numpy()

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(NUM_CLASSES),
        y=y_train,
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )

    print("\nClass weights:")
    for name, weight in zip(CLASS_NAMES, class_weights.tolist()):
        print(f"{name}: {weight:.4f}")

    model = AudioProjectionClassifier().to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_macro_f1 = -1.0
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\nStarting training...")
    print(f"Device: {device}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        running_loss = 0.0
        samples_seen = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits, _ = model(x)
            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_size = y.size(0)
            running_loss += loss.item() * batch_size
            samples_seen += batch_size

        train_loss = running_loss / max(samples_seen, 1)

        validation = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_balanced_accuracy": validation["balanced_accuracy"],
            "validation_macro_f1": validation["macro_f1"],
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {validation['loss']:.4f} | "
            f"Val macro-F1: {validation['macro_f1']:.4f} | "
            f"Val balanced accuracy: "
            f"{validation['balanced_accuracy']:.4f}"
        )

        improved = (
            validation["macro_f1"] > best_macro_f1
            or (
                np.isclose(
                    validation["macro_f1"],
                    best_macro_f1,
                )
                and validation["loss"] < best_validation_loss
            )
        )

        if improved:
            best_macro_f1 = validation["macro_f1"]
            best_validation_loss = validation["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "input_dim": EMBEDDING_DIM,
                "projection_dim": PROJECTION_DIM,
                "num_classes": NUM_CLASSES,
                "class_names": CLASS_NAMES,
                "best_epoch": best_epoch,
                "best_validation_macro_f1": best_macro_f1,
                "best_validation_loss": best_validation_loss,
                "seed": SEED,
                "backbone": "facebook/wav2vec2-base",
            }

            torch.save(checkpoint, CHECKPOINT_PATH)
            print("  Best validation checkpoint saved.")

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly stopping after {PATIENCE} epochs "
                "without validation improvement."
            )
            break

    history_path = RESULTS_DIR / "training_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    print("\nTraining completed.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation macro-F1: {best_macro_f1:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    # Test data is evaluated only after validation-based checkpoint selection.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    test_result = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    labels = test_result["labels"]
    predictions = test_result["predictions"]

    report = classification_report(
        labels,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    report_path = RESULTS_DIR / "test_classification_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    confusion = confusion_matrix(
        labels,
        predictions,
        labels=np.arange(NUM_CLASSES),
    )

    confusion_path = RESULTS_DIR / "test_confusion_matrix.csv"

    pd.DataFrame(
        confusion,
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    ).to_csv(confusion_path)

    metrics = {
        "selected_epoch": int(checkpoint["best_epoch"]),
        "validation_macro_f1": float(
            checkpoint["best_validation_macro_f1"]
        ),
        "test_loss": float(test_result["loss"]),
        "test_accuracy": float(test_result["accuracy"]),
        "test_balanced_accuracy": float(
            test_result["balanced_accuracy"]
        ),
        "test_macro_f1": float(test_result["macro_f1"]),
        "test_cycles": int(len(labels)),
        "test_patients": int(test_frame["patient_id"].nunique()),
        "backbone": "facebook/wav2vec2-base",
        "backbone_frozen": True,
        "projection_dimension": PROJECTION_DIM,
        "test_evaluated_after_checkpoint_selection": True,
    }

    metrics_path = RESULTS_DIR / "test_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n" + "=" * 68)
    print("HELD-OUT TEST RESULTS")
    print("=" * 68)
    print(f"Accuracy: {test_result['accuracy']:.4f}")
    print(
        f"Balanced accuracy: "
        f"{test_result['balanced_accuracy']:.4f}"
    )
    print(f"Macro-F1: {test_result['macro_f1']:.4f}")

    print("\nPer-class test performance:")
    for class_name in CLASS_NAMES:
        values = report[class_name]
        print(
            f"{class_name:24s} "
            f"Precision: {values['precision']:.4f} | "
            f"Recall: {values['recall']:.4f} | "
            f"F1: {values['f1-score']:.4f}"
        )

    print("\nSaved outputs:")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"History: {history_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Classification report: {report_path}")
    print(f"Confusion matrix: {confusion_path}")

    print("\nAudio branch training and evaluation completed.")


if __name__ == "__main__":
    main()
