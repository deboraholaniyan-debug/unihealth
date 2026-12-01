"""Six-modality quality-aware fusion and binary prediction proof of concept.

IMPORTANT: independently sourced text/image/audio/video cohorts are assigned to
eICU landmarks by seeded resampling solely to exercise the end-to-end fusion
path. These rows are NOT patient-matched or temporally aligned. Resulting
predictions and metrics are software demonstrations, not clinical evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score

from unihealth.six_modality import MODALITY_ORDER, SixModalityEncoder
from unihealth.real_data_adapters import (
    build_checkpoint_backed_encoder,
    load_embedding_cohort,
    load_eicu_note_cohort,
    load_landmark_cohort,
    load_video_rppg_cohort,
    landmark_branch_cohorts,
)


@dataclass
class POCBatch:
    inputs: dict[str, np.ndarray]
    qualities: dict[str, np.ndarray]
    availability: dict[str, np.ndarray]
    labels: np.ndarray
    groups: np.ndarray
    landmark_frame: pd.DataFrame
    pairing: dict[str, Any]


def _resample_independent(cohort, n: int, rng: np.random.Generator):
    """Seeded bootstrap; deliberately does not claim identity matching."""
    if n < 1:
        raise ValueError("Cannot align an empty landmark set")
    if len(cohort.features) < 1:
        raise ValueError(f"{cohort.modality} cohort is empty")
    idx = rng.integers(0, len(cohort.features), size=n, endpoint=False)
    x = np.array(cohort.features[idx], dtype=np.float32, copy=True)
    q = np.array(cohort.quality[idx], dtype=np.float32, copy=True)
    a = np.array(cohort.availability[idx], dtype=bool, copy=True)
    # Zero invalid rows; availability mask prevents their contribution.
    x[~a] = 0.0
    return x, q, a, idx


def build_poc_batch(
    project_root: str | Path,
    external_root: str | Path,
    seed: int = 2026,
) -> POCBatch:
    """Load real branch data and form an explicitly synthetic six-way batch."""
    project = Path(project_root)
    external = Path(external_root)
    paths = {
        "image_embeddings": external / "images/nih_chestxray/densenet121_embeddings/nih_densenet121_embeddings.npy",
        "image_manifest": external / "images/nih_chestxray/densenet121_embeddings/nih_densenet121_embedding_manifest.csv",
        "audio_embeddings": external / "audio/icbhi/processed_16khz/wav2vec2_embeddings/wav2vec2_embeddings.npy",
        "audio_manifest": external / "audio/icbhi/processed_16khz/wav2vec2_embeddings/wav2vec2_embedding_manifest.csv",
        "video_metrics": external / "video/quality_assessment/rppg_roi_signals/signal_analysis/rppg_overall_metrics.csv",
        "eicu_notes": project / "data/raw/eicu-collaborative-research-database-demo-2.0.1/note.csv.gz",
        "landmark_matrix": project / "data/processed/landmark_feature_matrix.csv",
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required POC inputs:\n" + "\n".join(missing))

    image = load_embedding_cohort(paths["image_embeddings"], paths["image_manifest"], "image", row_column="__manifest_order__")
    audio = load_embedding_cohort(paths["audio_embeddings"], paths["audio_manifest"], "audio")
    video = load_video_rppg_cohort(paths["video_metrics"])
    text = load_eicu_note_cohort(paths["eicu_notes"])
    frame, transformed = load_landmark_cohort(
        paths["landmark_matrix"], project / "models/unihealth_preprocessor.joblib"
    )
    eicu = landmark_branch_cohorts(frame, transformed)

    required = {"composite_status", "composite_label", "uniquepid"}
    missing_cols = required.difference(frame.columns)
    if missing_cols:
        raise ValueError(f"Landmark matrix missing prediction fields: {sorted(missing_cols)}")
    status = frame["composite_status"].astype(str).to_numpy()
    labels = pd.to_numeric(frame["composite_label"], errors="coerce").to_numpy(dtype=np.float32)
    keep = np.isin(status, ["positive", "negative"]) & np.isfinite(labels) & np.isin(labels, [0.0, 1.0])
    frame = frame.loc[keep].reset_index(drop=True)
    labels = labels[keep].astype(np.float32)
    if len(np.unique(labels)) != 2:
        raise ValueError("POC prediction requires both positive and negative eligible labels")
    groups = frame["uniquepid"].astype(str).to_numpy()

    # Re-slice eICU branches to the eligible landmark rows.
    inputs = {
        "tabular": np.array(eicu["tabular"].features[keep], dtype=np.float32, copy=True),
        "physiological": np.array(eicu["physiological"].features[keep], dtype=np.float32, copy=True),
    }
    qualities = {
        "tabular": np.array(eicu["tabular"].quality[keep], dtype=np.float32, copy=True),
        "physiological": np.array(eicu["physiological"].quality[keep], dtype=np.float32, copy=True),
    }
    availability = {
        "tabular": np.array(eicu["tabular"].availability[keep], dtype=bool, copy=True),
        "physiological": np.array(eicu["physiological"].availability[keep], dtype=bool, copy=True),
    }

    rng = np.random.default_rng(seed)
    independent = {"text": text, "image": image, "audio": audio, "video": video}
    sampled_rows = {}
    for name, cohort in independent.items():
        x, q, a, idx = _resample_independent(cohort, len(frame), rng)
        inputs[name], qualities[name], availability[name] = x, q, a
        sampled_rows[name] = {
            "source_records": int(len(cohort.features)),
            "assigned_landmarks": int(len(frame)),
            "unique_source_rows_sampled": int(len(np.unique(idx))),
            "pairing": "seeded_bootstrap_without_patient_or_temporal_matching",
        }

    # Canonical order avoids accidental modality permutation.
    inputs = {m: inputs[m] for m in MODALITY_ORDER}
    qualities = {m: qualities[m] for m in MODALITY_ORDER}
    availability = {m: availability[m] for m in MODALITY_ORDER}
    return POCBatch(
        inputs, qualities, availability, labels, groups, frame,
        {
            "mode": "PROOF_OF_CONCEPT_SYNTHETIC_CROSS_COHORT_ALIGNMENT",
            "seed": int(seed),
            "landmarks_with_eligible_labels": int(len(frame)),
            "independent_modalities": sampled_rows,
            "tabular_and_physiological": "actual eICU landmark-aligned features",
            "clinical_interpretation": "NOT_VALID; no six-way patient-level or temporal matching",
        },
    )


class SixModalityPredictor(nn.Module):
    """Quality-aware six-branch representation followed by escalation head."""
    def __init__(self, encoder: SixModalityEncoder, dropout: float = 0.25):
        super().__init__()
        self.encoder = encoder
        self.prediction_head = nn.Sequential(
            nn.Linear(512, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, inputs, qualities, availability):
        encoded = self.encoder(inputs, qualities, availability)
        logits = self.prediction_head(encoded["shared_embedding"]).squeeze(-1)
        return {**encoded, "logits": logits}


def _tensor_dict(data, indices, device):
    return {k: torch.as_tensor(np.array(v[indices], copy=True), dtype=torch.float32, device=device) for k, v in data.items()}


def run_six_modality_poc(
    batch: POCBatch,
    image_checkpoint: str | Path,
    audio_checkpoint: str | Path,
    clinical_checkpoint: str | Path,
    output_dir: str | Path,
    epochs: int = 12,
    batch_size: int = 128,
    seed: int = 2026,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a small fusion/prediction head on synthetic cross-cohort pairings.

    Existing branch checkpoints are frozen. The fusion gate and prediction
    head are trained. Metrics are recorded only as pipeline diagnostics and
    must not be interpreted as clinical model performance.
    """
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device)
    encoder = build_checkpoint_backed_encoder(
        image_checkpoint, audio_checkpoint, clinical_checkpoint
    )
    # Freeze all modality encoders, including untrained text/video adapters.
    for parameter in encoder.encoders.parameters():
        parameter.requires_grad = False
    predictor = SixModalityPredictor(encoder).to(device)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(splitter.split(np.zeros(len(batch.labels)), batch.labels, groups=batch.groups))
    y_train = torch.as_tensor(batch.labels[train_idx], dtype=torch.float32, device=device)
    y_test = torch.as_tensor(batch.labels[test_idx], dtype=torch.float32, device=device)
    if len(np.unique(batch.labels[train_idx])) != 2 or len(np.unique(batch.labels[test_idx])) != 2:
        raise ValueError("Patient-grouped split must contain both classes in train and test")

    optimizer = torch.optim.AdamW(
        [p for p in predictor.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4
    )
    pos = float((batch.labels[train_idx] == 1).sum())
    neg = float((batch.labels[train_idx] == 0).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)], device=device))

    def forward_indices(indices):
        return predictor(
            _tensor_dict(batch.inputs, indices, device),
            _tensor_dict(batch.qualities, indices, device),
            {k: torch.as_tensor(np.array(v[indices], copy=True), dtype=torch.bool, device=device) for k, v in batch.availability.items()},
        )

    history = []
    for epoch in range(epochs):
        predictor.train()
        predictor.encoder.eval()  # frozen branch encoders must remain deterministic
        rng = np.random.default_rng(seed + epoch)
        order = rng.permutation(train_idx)
        losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            output = forward_indices(idx)
            target = torch.as_tensor(batch.labels[idx], dtype=torch.float32, device=device)
            loss = criterion(output["logits"], target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses))})

    predictor.eval()
    with torch.no_grad():
        test_output = forward_indices(test_idx)
        probabilities = torch.sigmoid(test_output["logits"]).cpu().numpy()
        fusion_weights = test_output["fusion_weights"].cpu().numpy()
        fused = test_output["shared_embedding"].cpu().numpy()

    metrics = {
        "roc_auc_diagnostic_only": float(roc_auc_score(batch.labels[test_idx], probabilities)),
        "average_precision_diagnostic_only": float(average_precision_score(batch.labels[test_idx], probabilities)),
        "accuracy_at_0_5_diagnostic_only": float(accuracy_score(batch.labels[test_idx], probabilities >= 0.5)),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": predictor.state_dict(), "modality_order": MODALITY_ORDER, "seed": seed}, out / "six_modality_poc_predictor.pt")
    prediction_frame = batch.landmark_frame.iloc[test_idx][[c for c in ["patientunitstayid", "uniquepid", "landmark_offset", "composite_status", "composite_label"] if c in batch.landmark_frame]].copy()
    prediction_frame["poc_probability"] = probabilities
    prediction_frame["poc_prediction_at_0_5"] = (probabilities >= 0.5).astype(int)
    prediction_frame.to_csv(out / "six_modality_poc_predictions.csv", index=False)
    weight_frame = pd.DataFrame(fusion_weights, columns=[f"weight_{m}" for m in MODALITY_ORDER])
    weight_frame.describe().to_csv(out / "six_modality_poc_fusion_weight_summary.csv")

    report = {
        "status": "POC_PIPELINE_COMPLETED",
        "purpose": "Demonstrate six-branch encoding, quality-aware fusion and binary prediction output",
        "prediction_target": "eICU composite organ-support escalation label (documentation-time proxy)",
        "n_total_labelled_landmarks": int(len(batch.labels)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "patient_grouped_split": True,
        "epochs": int(epochs),
        "metrics": metrics,
        "mean_test_fusion_weights": {m: float(fusion_weights[:, i].mean()) for i, m in enumerate(MODALITY_ORDER)},
        "fused_embedding_shape": list(fused.shape),
        "frozen_branch_encoders": True,
        "trainable_components": ["quality-aware fusion gate", "binary prediction head"],
        "branch_training_status": {
            "image": "pretrained projection reused and frozen",
            "audio": "pretrained projection reused and frozen",
            "tabular": "existing supervised encoder reused and frozen",
            "physiological": "existing supervised encoder reused and frozen",
            "text": "randomly initialised branch adapter frozen; not trained",
            "video": "randomly initialised branch adapter frozen; not trained",
        },
        "alignment": batch.pairing,
        "critical_warning": "All metrics and probabilities are pipeline demonstrations only. Text, image, audio and video records were independently bootstrapped onto eICU landmarks without patient or temporal matching. This creates artificial multimodal samples. Do not report these metrics as clinical performance or use the predictions for care.",
        "training_history": history,
        "artifacts": ["six_modality_poc_predictor.pt", "six_modality_poc_predictions.csv", "six_modality_poc_fusion_weight_summary.csv"],
    }
    (out / "six_modality_poc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
