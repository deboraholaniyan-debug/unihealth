"""Adapters for the existing UniHealth modality datasets and checkpoints.

The module deliberately keeps independently sourced cohorts independent. It
provides feature loading, checkpoint-compatible encoders and per-cohort smoke
inference; it does not create cross-dataset patient matches or claim six-way
clinical fusion.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import math

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.feature_extraction.text import HashingVectorizer

from unihealth.representation import ModalityEncoder
from unihealth.six_modality import MODALITY_ORDER, SixModalityEncoder


TEXT_DIM = 768
VIDEO_DIM = 7
EMBEDDING_DIM = 512


@dataclass
class CohortFeatures:
    """Feature matrix plus row-level provenance and quality metadata."""

    modality: str
    features: np.ndarray
    quality: np.ndarray
    availability: np.ndarray
    metadata: pd.DataFrame

    def validate(self, expected_dim: int | None = None) -> "CohortFeatures":
        if self.modality not in MODALITY_ORDER:
            raise ValueError(f"Unknown modality: {self.modality}")
        if self.features.ndim != 2:
            raise ValueError("features must be a two-dimensional array")
        if expected_dim is not None and self.features.shape[1] != expected_dim:
            raise ValueError(
                f"{self.modality} expected {expected_dim} features, "
                f"received {self.features.shape[1]}"
            )
        n = self.features.shape[0]
        if self.quality.shape != (n, 3):
            raise ValueError("quality must have shape [n_samples, 3]")
        if self.availability.shape != (n,):
            raise ValueError("availability must have shape [n_samples]")
        if len(self.metadata) != n:
            raise ValueError("metadata row count does not match features")
        if not np.isfinite(self.features).all():
            raise ValueError(f"{self.modality} features contain non-finite values")
        if not np.isfinite(self.quality).all():
            raise ValueError(f"{self.modality} quality contains non-finite values")
        return self


class ProjectionCheckpointEncoder(nn.Module):
    """Reuse a trained branch projection and discard its task classifier."""

    def __init__(self, input_dim: int, state_dict: Mapping[str, torch.Tensor]):
        super().__init__()
        # The saved NIH/ICBHI checkpoints contain exactly Linear +
        # LayerNorm + GELU (state-dict keys 0.* and 1.*). There is no
        # second Linear layer in the trained projection head.
        self.projection = nn.Sequential(
            nn.Linear(input_dim, EMBEDDING_DIM),
            nn.LayerNorm(EMBEDDING_DIM),
            nn.GELU(),
        )
        projection_state = {
            key.removeprefix("projection."): value
            for key, value in state_dict.items()
            if key.startswith("projection.")
        }
        if not projection_state:
            raise ValueError("Checkpoint has no projection.* parameters")
        self.projection.load_state_dict(projection_state, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.projection(x.float()), p=2, dim=-1)


def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # compatibility with older torch releases
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or not isinstance(
        checkpoint.get("model_state_dict"), dict
    ):
        raise ValueError(f"Unsupported checkpoint structure: {path}")
    return checkpoint


def _load_modality_encoder(
    state: Mapping[str, torch.Tensor], prefix: str, input_dim: int
) -> ModalityEncoder:
    encoder = ModalityEncoder(
        input_dim=input_dim,
        hidden_dim=256,
        embedding_dim=EMBEDDING_DIM,
        dropout=0.2,
    )
    extracted = {
        key[len(prefix):]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not extracted:
        raise ValueError(f"No checkpoint parameters found under {prefix!r}")
    encoder.load_state_dict(extracted, strict=True)
    return encoder


def build_checkpoint_backed_encoder(
    image_checkpoint: str | Path,
    audio_checkpoint: str | Path,
    clinical_checkpoint: str | Path,
) -> SixModalityEncoder:
    """Build the six-branch encoder, reusing all four compatible trained paths.

    The text and video MLPs are newly initialised proof-of-concept adapters;
    they are not pretrained. The tabular/physiological encoders are loaded
    from the existing supervised UniHealth checkpoint. Image/audio reuse the
    trained 512-D projections, not the task-specific classification heads.
    """
    image = _load_checkpoint(image_checkpoint)
    audio = _load_checkpoint(audio_checkpoint)
    clinical = _load_checkpoint(clinical_checkpoint)

    backbones = {
        "image": ProjectionCheckpointEncoder(1024, image["model_state_dict"]),
        "audio": ProjectionCheckpointEncoder(768, audio["model_state_dict"]),
        "tabular": _load_modality_encoder(
            clinical["model_state_dict"], "representation.clinical_encoder.", 207
        ),
        "physiological": _load_modality_encoder(
            clinical["model_state_dict"], "representation.physiological_encoder.", 51
        ),
    }
    model = SixModalityEncoder(
        input_dims={"text": TEXT_DIM, "video": VIDEO_DIM},
        backbone_encoders=backbones,
        embedding_dim=EMBEDDING_DIM,
    )
    return model


def _quality_from_finite_rows(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(features)
    availability = finite.all(axis=1)
    coverage = finite.mean(axis=1).astype(np.float32)
    # Freshness and density do not have a defensible meaning for static
    # precomputed embeddings; keep them neutral rather than fabricate them.
    quality = np.column_stack(
        [coverage, np.zeros(len(features)), np.zeros(len(features))]
    ).astype(np.float32)
    clean = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    return quality, availability


def _infer_row_column(manifest: pd.DataFrame, modality: str) -> str | None:
    candidates = (
        ["embedding_row", "image_index", "image_idx", "index"]
        if modality == "image"
        else ["embedding_row"]
    )
    for column in candidates:
        if column in manifest.columns:
            return column
    return None


def load_embedding_cohort(
    embedding_path: str | Path,
    manifest_path: str | Path,
    modality: str,
    row_column: str | None = None,
) -> CohortFeatures:
    """Load embeddings and align them to their manifest without guessing order."""
    if modality not in {"image", "audio"}:
        raise ValueError("This loader supports only image and audio embeddings")
    x = np.load(embedding_path, mmap_mode="r")
    manifest = pd.read_csv(manifest_path)
    if x.ndim != 2 or len(manifest) != x.shape[0]:
        raise ValueError(
            f"Embedding/manifest row mismatch: {x.shape} vs {len(manifest)}"
        )
    if row_column is None:
        row_column = _infer_row_column(manifest, modality)
    if row_column == "__manifest_order__":
        x = np.array(x, dtype=np.float32, copy=True)
    elif row_column is not None:
        if row_column not in manifest:
            raise ValueError(f"Manifest has no row column {row_column!r}")
        row_ids = pd.to_numeric(manifest[row_column], errors="coerce")
        if row_ids.isna().any() or row_ids.duplicated().any():
            raise ValueError(f"{row_column} must contain unique numeric row IDs")
        order = np.argsort(row_ids.to_numpy(), kind="stable")
        sorted_ids = row_ids.to_numpy()[order]
        if not np.array_equal(sorted_ids, np.arange(len(x))):
            raise ValueError(
                f"{row_column} must map exactly to embedding rows 0..{len(x)-1}"
            )
        manifest = manifest.iloc[order].reset_index(drop=True)
        x = np.array(x[order], dtype=np.float32, copy=True)
    else:
        raise ValueError(
            "No row-index column found. Confirm the manifest is in exact "
            "embedding order and pass row_column='__manifest_order__'."
        )
    quality, available = _quality_from_finite_rows(x)
    return CohortFeatures(modality, x, quality, available, manifest).validate(
        1024 if modality == "image" else 768
    )


def load_video_rppg_cohort(metrics_path: str | Path) -> CohortFeatures:
    """Represent each recording × ROI × method row as one video observation.

    The output is a signal-summary proof of concept, not a patient-level
    video cohort. Recording/region/method provenance is retained verbatim.
    """
    frame = pd.read_csv(metrics_path)
    required = {
        "dominant_frequency_hz", "estimated_bpm", "peak_power", "snr_db",
        "spectral_concentration", "video", "region", "method",
        "sampling_rate_hz", "duration_seconds",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"rPPG metrics missing columns: {sorted(missing)}")
    numeric = [
        "dominant_frequency_hz", "estimated_bpm", "peak_power", "snr_db",
        "spectral_concentration", "sampling_rate_hz", "duration_seconds",
    ]
    raw = frame[numeric].apply(pd.to_numeric, errors="coerce")
    x = raw.to_numpy(dtype=np.float32)
    finite = np.isfinite(x)
    available = finite.all(axis=1)
    # Keep scale interpretable and prevent a log transform from failing on
    # non-positive numerical artefacts. This is feature preparation only.
    x[:, 2] = np.log1p(np.clip(x[:, 2], a_min=0.0, a_max=None))
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    concentration = np.clip(
        np.nan_to_num(raw["spectral_concentration"].to_numpy(), nan=0.0), 0, 1
    )
    snr = np.nan_to_num(raw["snr_db"].to_numpy(), nan=0.0)
    snr_quality = 1.0 / (1.0 + np.exp(-np.clip(snr / 10.0, -30, 30)))
    quality = np.column_stack([finite.mean(axis=1), snr_quality, concentration]).astype(
        np.float32
    )
    return CohortFeatures(
        "video", x, quality, available, frame[["video", "region", "method"]].copy()
    ).validate(VIDEO_DIM)


def load_eicu_note_cohort(
    notes_path: str | Path,
    text_column: str = "notetext",
) -> CohortFeatures:
    """Hash short eICU documentation snippets into a fixed 768-D text vector.

    This is an independent text-branch representation. It intentionally does
    not join notes to prediction landmarks: noteoffset/noteenteredoffset
    semantics and leakage-safe temporal inclusion must be established first.
    """
    frame = pd.read_csv(notes_path, compression="infer", low_memory=False)
    required = {text_column, "noteid", "patientunitstayid"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"eICU note table missing columns: {sorted(missing)}")
    text = frame[text_column].fillna("").astype(str).str.strip()
    keep = text.ne("")
    frame = frame.loc[keep].reset_index(drop=True)
    text = text.loc[keep].reset_index(drop=True)
    if len(frame) == 0:
        raise ValueError("No non-empty note text records found")
    vectorizer = HashingVectorizer(
        n_features=TEXT_DIM,
        alternate_sign=False,
        norm="l2",
        analyzer="char",
        ngram_range=(2, 5),
        lowercase=True,
    )
    x = vectorizer.transform(text.tolist()).toarray().astype(np.float32)
    length = text.str.len().to_numpy(dtype=np.float32)
    density = np.clip(np.log1p(length) / math.log1p(256.0), 0.0, 1.0)
    quality = np.column_stack(
        [np.ones(len(x), dtype=np.float32), np.zeros(len(x)), density]
    ).astype(np.float32)
    available = np.linalg.norm(x, axis=1) > 0
    metadata_cols = [
        c for c in ["noteid", "patientunitstayid", "noteoffset", "noteenteredoffset", "notetype", "notepath"]
        if c in frame.columns
    ]
    return CohortFeatures(
        "text", x, quality, available, frame[metadata_cols].copy()
    ).validate(TEXT_DIM)


def load_landmark_cohort(
    matrix_path: str | Path,
    preprocessor_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Transform eICU landmarks with the saved, already-fitted preprocessor.

    The preprocessor is loaded and used only for transform(); it is never
    refitted here. Its output must match the 207-D/51-D checkpoint inputs.
    """
    frame = pd.read_csv(matrix_path, low_memory=False).reset_index(drop=True)
    required = {"patientunitstayid", "uniquepid", "landmark_offset"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Landmark matrix missing columns: {sorted(missing)}")
    preprocessor = joblib.load(preprocessor_path)
    if not hasattr(preprocessor, "transform"):
        raise TypeError("Saved preprocessor does not expose transform(frame)")
    transformed = preprocessor.transform(frame)
    expected = {
        "clinical_x": 207,
        "physiological_x": 51,
        "clinical_quality": 3,
        "physiological_quality": 3,
    }
    for key, dim in expected.items():
        if key not in transformed:
            raise ValueError(f"Preprocessor output missing {key!r}")
        array = np.asarray(transformed[key])
        if array.ndim != 2 or array.shape != (len(frame), dim):
            raise ValueError(
                f"{key} expected shape {(len(frame), dim)}, got {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{key} contains non-finite values")
        transformed[key] = array.astype(np.float32, copy=False)
    for key in ("clinical_available", "physiological_available"):
        if key not in transformed or np.asarray(transformed[key]).shape != (len(frame),):
            raise ValueError(f"Invalid or missing {key}")
        transformed[key] = np.asarray(transformed[key], dtype=bool)
    return frame, transformed



def landmark_branch_cohorts(
    frame: pd.DataFrame, transformed: Mapping[str, np.ndarray]
) -> dict[str, CohortFeatures]:
    """Expose the aligned eICU tabular and physiological landmark branches."""
    metadata_columns = [
        c for c in ["patientunitstayid", "uniquepid", "landmark_offset"]
        if c in frame.columns
    ]
    metadata = frame[metadata_columns].reset_index(drop=True).copy()
    tabular = CohortFeatures(
        "tabular",
        np.asarray(transformed["clinical_x"], dtype=np.float32),
        np.asarray(transformed["clinical_quality"], dtype=np.float32),
        np.asarray(transformed["clinical_available"], dtype=bool),
        metadata.copy(),
    ).validate(207)
    physiological = CohortFeatures(
        "physiological",
        np.asarray(transformed["physiological_x"], dtype=np.float32),
        np.asarray(transformed["physiological_quality"], dtype=np.float32),
        np.asarray(transformed["physiological_available"], dtype=bool),
        metadata.copy(),
    ).validate(51)
    return {"tabular": tabular, "physiological": physiological}

def encode_independent_cohort(
    model: SixModalityEncoder,
    cohort: CohortFeatures,
    batch_size: int = 256,
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Run one modality cohort through its branch without cross-cohort fusion."""
    cohort.validate()
    model = model.to(device).eval()
    embeddings = []
    weights = []
    source_rows = []
    with torch.no_grad():
        for start in range(0, len(cohort.features), batch_size):
            stop = min(start + batch_size, len(cohort.features))
            x = torch.as_tensor(np.array(cohort.features[start:stop], copy=True), dtype=torch.float32, device=device)
            q = torch.as_tensor(np.array(cohort.quality[start:stop], copy=True), dtype=torch.float32, device=device)
            available = torch.as_tensor(
                np.array(cohort.availability[start:stop], copy=True), dtype=torch.bool, device=device
            )
            # Unavailable rows are excluded. A row with no usable features
            # cannot be sent to the fusion layer by itself.
            valid_local = torch.nonzero(available, as_tuple=False).flatten().cpu().numpy()
            if not available.all():
                x, q, available = x[available], q[available], available[available]
            if len(x) == 0:
                continue
            result = model(
                modality_inputs={name: None for name in MODALITY_ORDER} | {cohort.modality: x},
                qualities={cohort.modality: q},
                availability={cohort.modality: available},
            )
            embeddings.append(result["modality_embeddings"][cohort.modality].cpu().numpy())
            weights.append(result["fusion_weights"].cpu().numpy())
            source_rows.extend((start + valid_local).tolist())
    return {
        "embeddings": np.concatenate(embeddings) if embeddings else np.empty((0, EMBEDDING_DIM), np.float32),
        "fusion_weights": np.concatenate(weights) if weights else np.empty((0, len(MODALITY_ORDER)), np.float32),
        "source_row_indices": np.asarray(source_rows, dtype=np.int64),
    }
