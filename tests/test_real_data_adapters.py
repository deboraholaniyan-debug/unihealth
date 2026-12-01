import numpy as np
import pandas as pd
import pytest
import torch

from unihealth.real_data_adapters import (
    CohortFeatures,
    ProjectionCheckpointEncoder,
    build_checkpoint_backed_encoder,
    encode_independent_cohort,
    load_embedding_cohort,
    load_eicu_note_cohort,
    load_video_rppg_cohort,
)
from unihealth.representation import ModalityEncoder


def _write_projection_checkpoint(path, input_dim, classes):
    # Match the real branch checkpoint schema: Linear + LayerNorm + GELU.
    projection = torch.nn.Sequential(
        torch.nn.Linear(input_dim, 512),
        torch.nn.LayerNorm(512),
        torch.nn.GELU(),
    )
    classifier = torch.nn.Linear(512, classes)
    torch.save({"model_state_dict": {
        **{f"projection.{k}": v for k, v in projection.state_dict().items()},
        **{f"classifier.{k}": v for k, v in classifier.state_dict().items()},
    }}, path)


def _write_clinical_checkpoint(path):
    c = ModalityEncoder(207, 256, 512, 0.2)
    p = ModalityEncoder(51, 256, 512, 0.2)
    state = {}
    state.update({f"representation.clinical_encoder.{k}": v for k, v in c.state_dict().items()})
    state.update({f"representation.physiological_encoder.{k}": v for k, v in p.state_dict().items()})
    torch.save({"model_state_dict": state}, path)


def test_checkpoint_backed_model_loads_all_four_compatible_encoders(tmp_path):
    image, audio, clinical = (tmp_path / x for x in ["image.pt", "audio.pt", "clinical.pt"])
    _write_projection_checkpoint(image, 1024, 14)
    _write_projection_checkpoint(audio, 768, 4)
    _write_clinical_checkpoint(clinical)
    model = build_checkpoint_backed_encoder(image, audio, clinical)
    assert model.encoders["image"].projection[0].weight.shape == (512, 1024)
    assert model.encoders["audio"].projection[0].weight.shape == (512, 768)
    assert model.encoders["tabular"].encoder[0].weight.shape == (256, 207)
    assert model.encoders["physiological"].encoder[0].weight.shape == (256, 51)
    assert model.encoders["text"].encoder[0].weight.shape == (256, 768)
    assert model.encoders["video"].encoder[0].weight.shape == (256, 7)


def test_embedding_manifest_row_order_is_checked(tmp_path):
    x = np.arange(3 * 768, dtype=np.float32).reshape(3, 768)
    emb = tmp_path / "emb.npy"
    manifest = tmp_path / "manifest.csv"
    np.save(emb, x)
    pd.DataFrame({"embedding_row": [2, 0, 1], "patient_id": ["c", "a", "b"]}).to_csv(manifest, index=False)
    result = load_embedding_cohort(emb, manifest, "audio")
    assert result.metadata["patient_id"].tolist() == ["a", "b", "c"]
    assert result.features[:, 0].tolist() == [768.0, 1536.0, 0.0]


def test_video_features_preserve_recording_roi_and_method(tmp_path):
    path = tmp_path / "rppg.csv"
    pd.DataFrame({
        "dominant_frequency_hz": [1.0], "estimated_bpm": [60.0],
        "peak_power": [3.0], "snr_db": [5.0], "spectral_concentration": [0.7],
        "video": ["recording_before"], "region": ["forehead"], "method": ["POS"],
        "sampling_rate_hz": [30.0], "duration_seconds": [100.0],
    }).to_csv(path, index=False)
    result = load_video_rppg_cohort(path)
    assert result.features.shape == (1, 7)
    assert result.metadata.iloc[0].to_dict() == {
        "video": "recording_before", "region": "forehead", "method": "POS"
    }


def test_eicu_notes_are_encoded_without_landmark_join(tmp_path):
    path = tmp_path / "notes.csv.gz"
    pd.DataFrame({
        "noteid": [1, 2], "patientunitstayid": [100, 101],
        "notetext": ["oxygen support", ""], "noteoffset": [2, 4],
    }).to_csv(path, index=False, compression="gzip")
    result = load_eicu_note_cohort(path)
    assert result.features.shape == (1, 768)
    assert result.metadata["patientunitstayid"].tolist() == [100]


def test_independent_cohort_encoding_does_not_fuse_other_modalities():
    from unihealth.six_modality import SixModalityEncoder
    model = SixModalityEncoder({
        "text": 768, "image": 1024, "audio": 768, "video": 7,
        "tabular": 207, "physiological": 51,
    })
    cohort = CohortFeatures(
        "video", np.random.randn(4, 7).astype(np.float32),
        np.ones((4, 3), np.float32), np.ones(4, bool),
        pd.DataFrame({"video": list("abcd")}),
    )
    result = encode_independent_cohort(model, cohort, batch_size=2)
    assert result["embeddings"].shape == (4, 512)
    assert np.allclose(result["fusion_weights"][:, 3], 1.0)
    assert np.allclose(np.delete(result["fusion_weights"], 3, axis=1), 0.0)


def test_pretrained_image_audio_and_clinical_encoders_forward(tmp_path):
    image, audio, clinical = (tmp_path / x for x in ["image.pt", "audio.pt", "clinical.pt"])
    _write_projection_checkpoint(image, 1024, 14)
    _write_projection_checkpoint(audio, 768, 4)
    _write_clinical_checkpoint(clinical)
    model = build_checkpoint_backed_encoder(image, audio, clinical).eval()
    with torch.no_grad():
        for modality, dim in [("image", 1024), ("audio", 768), ("tabular", 207), ("physiological", 51)]:
            out = model({modality: torch.randn(2, dim)})
            assert out["modality_embeddings"][modality].shape == (2, 512)
            assert torch.allclose(out["fusion_weights"].sum(1), torch.ones(2))
