"""One-pass, aggregate-only verification of UniHealth's six real-data branches.

Run from the project root with the project's virtual environment active:
    python scripts/verify_real_data_integration.py

The script does not train models, refit preprocessing, write patient-level data,
join independent cohorts, or run six-modality clinical prediction.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from unihealth.real_data_adapters import (
    build_checkpoint_backed_encoder,
    encode_independent_cohort,
    landmark_branch_cohorts,
    load_embedding_cohort,
    load_eicu_note_cohort,
    load_landmark_cohort,
    load_video_rppg_cohort,
)


def record_error(report: dict, name: str, exc: BaseException) -> None:
    report[name] = {
        "status": "FAILED",
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def summarize_cohort(cohort) -> dict:
    return {
        "status": "LOADED",
        "rows": int(cohort.features.shape[0]),
        "input_dim": int(cohort.features.shape[1]),
        "available_rows": int(np.asarray(cohort.availability, dtype=bool).sum()),
        "metadata_columns": list(cohort.metadata.columns),
    }


def main() -> int:
    project = Path.cwd().resolve()
    external = Path.home() / "Documents" / "UniHealth_Data"
    desktop = Path.home() / "Desktop"
    report_path = desktop / "unihealth_real_data_integration_report.json"

    paths = {
        "image_embeddings": external / "images/nih_chestxray/densenet121_embeddings/nih_densenet121_embeddings.npy",
        "image_manifest": external / "images/nih_chestxray/densenet121_embeddings/nih_densenet121_embedding_manifest.csv",
        "image_checkpoint": external / "images/nih_chestxray/image_branch_results/nih_densenet121_image_branch_best.pt",
        "audio_embeddings": external / "audio/icbhi/processed_16khz/wav2vec2_embeddings/wav2vec2_embeddings.npy",
        "audio_manifest": external / "audio/icbhi/processed_16khz/wav2vec2_embeddings/wav2vec2_embedding_manifest.csv",
        "audio_checkpoint": project / "models/icbhi_audio_branch.pt",
        "video_metrics": external / "video/quality_assessment/rppg_roi_signals/signal_analysis/rppg_overall_metrics.csv",
        "eicu_notes": project / "data/raw/eicu-collaborative-research-database-demo-2.0.1/note.csv.gz",
        "landmark_matrix": project / "data/processed/landmark_feature_matrix.csv",
        "preprocessor": project / "models/unihealth_preprocessor.joblib",
        "clinical_checkpoint": project / "models/unihealth_supervised_best.pt",
    }

    report: dict = {
        "project_root": str(project),
        "device": "cpu",
        "training_performed": False,
        "preprocessor_refit": False,
        "cross_cohort_matching": False,
        "six_modality_clinical_prediction": False,
        "branches": {},
        "checkpoint_loading": {},
    }

    missing = [f"{name}: {path}" for name, path in paths.items() if not path.is_file()]
    report["missing_paths"] = missing
    if missing:
        report["overall_status"] = "BLOCKED_MISSING_FILES"
        report["next_action"] = "Check the listed paths; no training or preprocessing was attempted."
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        print(f"\nAggregate report: {report_path}")
        return 2

    # Load and validate each source independently so one failure does not hide
    # diagnostics from the remaining modalities.
    cohorts = {}
    loaders = {
        "image": lambda: load_embedding_cohort(
            paths["image_embeddings"], paths["image_manifest"], "image",
            row_column="__manifest_order__",
        ),
        "audio": lambda: load_embedding_cohort(paths["audio_embeddings"], paths["audio_manifest"], "audio"),
        "video": lambda: load_video_rppg_cohort(paths["video_metrics"]),
        "text": lambda: load_eicu_note_cohort(paths["eicu_notes"]),
    }
    for name, loader in loaders.items():
        try:
            cohort = loader()
            cohorts[name] = cohort
            report["branches"][name] = summarize_cohort(cohort)
        except Exception as exc:
            record_error(report["branches"], name, exc)

    # Inspect the serialized preprocessing artifact without printing any rows.
    try:
        artifact = joblib.load(paths["preprocessor"])
        report["preprocessor_artifact"] = {
            "type": f"{type(artifact).__module__}.{type(artifact).__name__}",
            "has_transform": bool(callable(getattr(artifact, "transform", None))),
            "fitted_flag": getattr(artifact, "fitted", None),
        }
    except Exception as exc:
        record_error(report, "preprocessor_artifact", exc)

    try:
        frame, transformed = load_landmark_cohort(paths["landmark_matrix"], paths["preprocessor"])
        eicu = landmark_branch_cohorts(frame, transformed)
        for name, cohort in eicu.items():
            cohorts[name] = cohort
            report["branches"][name] = summarize_cohort(cohort)
        report["eicu_landmarks"] = {
            "rows": int(len(frame)),
            "unique_icu_stays": int(frame["patientunitstayid"].nunique()),
            "unique_patients": int(frame["uniquepid"].nunique()),
        }
    except Exception as exc:
        record_error(report["branches"], "tabular_and_physiological", exc)

    # Build all six branches using the exact inspected checkpoints.
    model = None
    try:
        model = build_checkpoint_backed_encoder(
            image_checkpoint=paths["image_checkpoint"],
            audio_checkpoint=paths["audio_checkpoint"],
            clinical_checkpoint=paths["clinical_checkpoint"],
        ).cpu().eval()
        report["checkpoint_loading"] = {
            "status": "LOADED",
            "image_projection": "1024 -> 512; trained projection reused; classifier excluded",
            "audio_projection": "768 -> 512; trained projection reused; classifier excluded",
            "tabular_encoder": "207 -> 512; supervised UniHealth encoder reused",
            "physiological_encoder": "51 -> 512; supervised UniHealth encoder reused",
            "text_encoder": "768 -> 512; newly initialised, untrained MLP",
            "video_encoder": "7 -> 512; newly initialised, untrained MLP",
        }
    except Exception as exc:
        record_error(report["checkpoint_loading"], "model", exc)

    if model is not None:
        for name in ("text", "image", "audio", "video", "tabular", "physiological"):
            if name not in cohorts:
                continue
            try:
                result = encode_independent_cohort(model, cohorts[name], batch_size=256, device="cpu")
                z = result["embeddings"]
                report["branches"][name]["inference_status"] = "PASSED"
                report["branches"][name]["embedding_shape"] = list(z.shape)
                report["branches"][name]["encoded_rows"] = int(z.shape[0])
                report["branches"][name]["embedding_norm_mean"] = (
                    float(np.linalg.norm(z, axis=1).mean()) if len(z) else None
                )
                report["branches"][name]["source_row_indices_count"] = int(len(result["source_row_indices"]))
                report["branches"][name]["fusion_weights_shape"] = list(result["fusion_weights"].shape)
            except Exception as exc:
                report["branches"][name]["inference_status"] = "FAILED"
                report["branches"][name]["inference_error_type"] = type(exc).__name__
                report["branches"][name]["inference_error"] = str(exc)

    required = ("text", "image", "audio", "video", "tabular", "physiological")
    passed = all(
        name in report["branches"]
        and report["branches"][name].get("inference_status") == "PASSED"
        for name in required
    ) and report.get("checkpoint_loading", {}).get("status") == "LOADED"
    report["overall_status"] = "ALL_SIX_BRANCHES_PASSED" if passed else "INTEGRATION_INCOMPLETE"
    report["interpretation"] = (
        "Branch-level smoke inference only. Independent image, audio, video and text cohorts "
        "were not matched to eICU landmarks. No six-way clinical prediction or model training occurred."
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== UNIHEALTH REAL-DATA INTEGRATION ===")
    print(f"Overall: {report['overall_status']}")
    print(f"Checkpoint loading: {report.get('checkpoint_loading', {}).get('status', 'FAILED')}")
    for name in required:
        branch = report["branches"].get(name, {"status": "NOT_LOADED"})
        print(
            f"{name:15s} status={branch.get('inference_status', branch.get('status', 'NOT_LOADED')):10s} "
            f"rows={branch.get('rows', '—')} available={branch.get('available_rows', '—')} "
            f"embedding={branch.get('embedding_shape', '—')}"
        )
        if branch.get("error"):
            print(f"  Error: {branch['error_type']}: {branch['error']}")
        if branch.get("inference_error"):
            print(f"  Inference error: {branch['inference_error_type']}: {branch['inference_error']}")
    if "preprocessor_artifact" in report:
        print(f"Preprocessor: {report['preprocessor_artifact']}")
    print(f"\nAggregate report: {report_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
