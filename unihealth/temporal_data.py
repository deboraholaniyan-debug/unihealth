from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class StaySequenceDataset(Dataset):
    """One chronologically ordered sequence per ICU stay."""

    def __init__(self, sequences: list[dict[str, Any]]):
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.sequences[index]


def _as_tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array), dtype=dtype)


def _build_sequences(
    frame: pd.DataFrame,
    transformed: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    required = {
        "patientunitstayid",
        "uniquepid",
        "landmark_offset",
        "composite_status",
        "composite_label",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    status = frame["composite_status"].astype(str).to_numpy()
    raw_labels = pd.to_numeric(
        frame["composite_label"], errors="coerce"
    ).to_numpy(dtype=np.float32)

    eligible = np.isin(status, ["positive", "negative"])
    eligible &= np.isfinite(raw_labels)

    invalid_labels = eligible & ~np.isin(raw_labels, [0.0, 1.0])
    if invalid_labels.any():
        raise ValueError("Eligible composite labels must be binary 0/1.")

    sequences = []

    # A stay is a sequence; patient ID is retained for leakage checks.
    for stay_id, group in frame.groupby("patientunitstayid", sort=False):
        row_indices = group.index.to_numpy()

        if group["uniquepid"].nunique() != 1:
            raise ValueError(
                f"ICU stay {stay_id} maps to multiple patient IDs."
            )

        # Recover positional indices because transformed arrays follow
        # the original frame's row order.
        positions = frame.index.get_indexer(row_indices)
        if (positions < 0).any():
            raise ValueError("Could not align sequence rows to feature arrays.")

        order = np.argsort(
            group["landmark_offset"].to_numpy(),
            kind="stable",
        )
        positions = positions[order]
        ordered_group = group.iloc[order]

        labels = raw_labels[positions]
        ordered_status = status[positions]
        loss_mask = (
            np.isin(ordered_status, ["positive", "negative"])
            & np.isfinite(labels)
        )
        labels = np.where(loss_mask, labels, 0.0).astype(np.float32)

        # Landmark offsets are stored in minutes; the temporal model
        # receives elapsed time in hours.
        time_hours = (
            ordered_group["landmark_offset"].to_numpy(dtype=np.float32) / 60.0
        )

        sequence = {
            "clinical_x": _as_tensor(
                transformed["clinical_x"][positions], torch.float32
            ),
            "physiological_x": _as_tensor(
                transformed["physiological_x"][positions], torch.float32
            ),
            "clinical_quality": _as_tensor(
                transformed["clinical_quality"][positions], torch.float32
            ),
            "physiological_quality": _as_tensor(
                transformed["physiological_quality"][positions], torch.float32
            ),
            "clinical_available": _as_tensor(
                np.asarray(transformed["clinical_available"])[positions].reshape(-1),
                torch.bool,
            ),
            "physiological_available": _as_tensor(
                np.asarray(transformed["physiological_available"])[positions].reshape(-1),
                torch.bool,
            ),
            "time_hours": _as_tensor(time_hours, torch.float32),
            "labels": _as_tensor(labels, torch.float32),
            "loss_mask": _as_tensor(loss_mask, torch.bool),
            "patient_id": str(ordered_group["uniquepid"].iloc[0]),
            "stay_id": int(stay_id),
        }

        sequences.append(sequence)

    return sequences


def collate_stay_sequences(
    batch: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pad variable-length ICU sequences for batch processing."""

    sequence_keys = [
        "clinical_x",
        "physiological_x",
        "clinical_quality",
        "physiological_quality",
        "clinical_available",
        "physiological_available",
        "time_hours",
        "labels",
        "loss_mask",
    ]

    lengths = torch.tensor(
        [item["time_hours"].shape[0] for item in batch],
        dtype=torch.long,
    )
    max_length = int(lengths.max().item())

    output = {}
    for key in sequence_keys:
        output[key] = pad_sequence(
            [item[key] for item in batch],
            batch_first=True,
            padding_value=False if item_is_boolean(key) else 0.0,
        )

    positions = torch.arange(max_length).unsqueeze(0)
    output["padding_mask"] = positions >= lengths.unsqueeze(1)
    output["lengths"] = lengths
    output["patient_ids"] = [item["patient_id"] for item in batch]
    output["stay_ids"] = [item["stay_id"] for item in batch]

    # Padded positions must never contribute to the supervised loss.
    output["loss_mask"] = output["loss_mask"] & ~output["padding_mask"]

    return output


def item_is_boolean(key: str) -> bool:
    return key in {
        "clinical_available",
        "physiological_available",
        "loss_mask",
    }


def build_temporal_datasets(
    matrix_path: str | Path,
    preprocessor_path: str | Path,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[StaySequenceDataset, StaySequenceDataset, dict[str, Any]]:
    """
    Build patient-grouped train/validation ICU-stay sequences.

    The preprocessor must already have been fitted on the training
    partition only. This function only calls transform().
    """

    frame = pd.read_csv(
        matrix_path,
        low_memory=False
    ).reset_index(drop=True)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )

    train_positions, val_positions = next(
        splitter.split(frame, groups=frame["uniquepid"])
    )

    train_frame = frame.iloc[train_positions].copy()
    val_frame = frame.iloc[val_positions].copy()

    train_patients = set(train_frame["uniquepid"].unique())
    val_patients = set(val_frame["uniquepid"].unique())

    overlap = train_patients.intersection(val_patients)
    if overlap:
        raise RuntimeError(
            f"Patient leakage detected: {len(overlap)} overlapping patients."
        )

    # Confirm that each ICU stay belongs entirely to one partition.
    train_stays = set(train_frame["patientunitstayid"].unique())
    val_stays = set(val_frame["patientunitstayid"].unique())
    if train_stays.intersection(val_stays):
        raise RuntimeError("An ICU stay appears in both partitions.")

    preprocessor = joblib.load(preprocessor_path)

    # Transform separately, preserving the original row order within
    # each partition. No fitting occurs on validation data.
    train_features = preprocessor.transform(train_frame)
    val_features = preprocessor.transform(val_frame)

    train_sequences = _build_sequences(train_frame, train_features)
    val_sequences = _build_sequences(val_frame, val_features)

    train_dataset = StaySequenceDataset(train_sequences)
    val_dataset = StaySequenceDataset(val_sequences)

    def count_labels(sequences):
        positives = sum(
            int(((s["labels"] == 1) & s["loss_mask"]).sum().item())
            for s in sequences
        )
        negatives = sum(
            int(((s["labels"] == 0) & s["loss_mask"]).sum().item())
            for s in sequences
        )
        masked = sum(
            int((~s["loss_mask"]).sum().item())
            for s in sequences
        )
        return {
            "positive_landmarks": positives,
            "negative_landmarks": negatives,
            "masked_landmarks": masked,
        }

    summary = {
        "train_patients": len(train_patients),
        "validation_patients": len(val_patients),
        "train_stays": len(train_dataset),
        "validation_stays": len(val_dataset),
        "train_rows": len(train_frame),
        "validation_rows": len(val_frame),
        "patient_overlap": len(overlap),
        "train_sequence_lengths": {
            "min": min(len(s["time_hours"]) for s in train_sequences),
            "max": max(len(s["time_hours"]) for s in train_sequences),
            "mean": float(np.mean([len(s["time_hours"]) for s in train_sequences])),
        },
        "validation_sequence_lengths": {
            "min": min(len(s["time_hours"]) for s in val_sequences),
            "max": max(len(s["time_hours"]) for s in val_sequences),
            "mean": float(np.mean([len(s["time_hours"]) for s in val_sequences])),
        },
        "train_labels": count_labels(train_sequences),
        "validation_labels": count_labels(val_sequences),
    }

    return train_dataset, val_dataset, summary
