# Real-data adapters and checkpoint reuse

`unihealth.real_data_adapters` connects the currently available feature files
and saved checkpoints to the six-branch UniHealth encoder.

## Reused trained weights

- **Image:** the 1,024-to-512 projection from the NIH DenseNet121 branch
  checkpoint is loaded. The 14-label classifier is intentionally excluded.
- **Audio:** the 768-to-512 projection from the ICBHI wav2vec2 branch
  checkpoint is loaded. The four-class classifier is intentionally excluded.
- **Tabular:** the 207-input clinical encoder is loaded from the existing
  supervised UniHealth checkpoint.
- **Physiological:** the 51-input physiological encoder is loaded from the
  same checkpoint.
- **Text:** eICU note snippets are represented by a deterministic 768-D
  character n-gram hashing vector. This is a fixed feature representation,
  not a trained language model.
- **Video:** each existing rPPG recording × region × method row is represented
  by seven signal-summary features. The video MLP is newly initialised and
  untrained; these are exploratory signal summaries, not validated video
  embeddings or heart-rate ground truth.

The four reused branches are checkpoint-backed. The text and video branches
are initialised feature adapters and must not be described as pretrained or
trained clinical predictors.

## Paths and use

```python
from unihealth.real_data_adapters import (
    build_checkpoint_backed_encoder,
    load_embedding_cohort,
    load_video_rppg_cohort,
    load_eicu_note_cohort,
    load_landmark_cohort,
    landmark_branch_cohorts,
    encode_independent_cohort,
)

model = build_checkpoint_backed_encoder(
    image_checkpoint=".../nih_densenet121_image_branch_best.pt",
    audio_checkpoint=".../icbhi_audio_branch.pt",
    clinical_checkpoint="models/unihealth_supervised_best.pt",
)

image = load_embedding_cohort(".../nih_densenet121_embeddings.npy",
                              ".../nih_densenet121_embedding_manifest.csv", "image")
audio = load_embedding_cohort(".../wav2vec2_embeddings.npy",
                              ".../wav2vec2_embedding_manifest.csv", "audio")
video = load_video_rppg_cohort(".../rppg_overall_metrics.csv")
text = load_eicu_note_cohort("data/raw/.../note.csv.gz")

# Each call encodes one independent cohort. It does not pair rows across
# cohorts or produce a six-modality clinical prediction.
video_output = encode_independent_cohort(model, video)

# eICU tabular and physiological features remain linked at the landmark level.
landmark_frame, transformed = load_landmark_cohort(
    "data/processed/landmark_feature_matrix.csv",
    "models/unihealth_preprocessor.joblib",
)
eicu_branches = landmark_branch_cohorts(landmark_frame, transformed)
tabular_output = encode_independent_cohort(model, eicu_branches["tabular"])
physiology_output = encode_independent_cohort(model, eicu_branches["physiological"])
```

`load_embedding_cohort` checks embedding/manifest row counts and uses the
manifest row index to restore exact feature order. If an image manifest has
no recognised row-index column, the caller must explicitly confirm its order
with `row_column="__manifest_order__"`; the loader will not silently assume.

`load_landmark_cohort` uses the saved fitted preprocessing artifact through
`transform()` only and validates the 207-D/51-D arrays. It never refits the
preprocessor. `landmark_branch_cohorts` preserves the eICU stay, patient and
landmark identifiers while exposing tabular and physiological arrays as two
cohorts with matching row alignment. `encode_independent_cohort` returns
source row indices whenever unavailable rows are excluded, so metadata can be
recovered without silently shifting rows. The text loader intentionally does not link note rows to
landmarks: the note timing semantics and safe temporal inclusion must be
verified before any such join. The independent modality cohorts are not
paired patients, and must not be fused as though they were.

## Interpretation boundary

The adapter integration is a software/representation proof of concept. It
supports branch-level encoding across six modalities, but does not establish
six-way paired data, six-modality clinical prediction, external validation,
or clinical validity. The video signal estimates remain exploratory and
lack synchronized physiological ground truth. The independent image and
audio datasets remain their own cohorts.


### Checkpoint projection layout correction

The NIH and ICBHI checkpoint state dictionaries contain only `projection.0`
(Linear) and `projection.1` (LayerNorm) parameters. The GELU activation has no
parameters. The adapter therefore reconstructs exactly Linear → LayerNorm →
GELU; it does not add a second Linear layer. This matches the inspected
checkpoint tensor keys and shapes.

## One-pass verification

From the project root, with the existing virtual environment active, run:

```powershell
python scripts/verify_real_data_integration.py
```

The script checks required paths, independently loads the image/audio feature
matrices and manifests, rPPG metrics, eICU notes, and the saved landmark
preprocessor, then performs CPU branch-level inference wherever inputs load
successfully. It writes an aggregate-only report to
`%USERPROFILE%\Desktop\unihealth_real_data_integration_report.json`.

The report contains row counts, feature dimensions, availability counts,
embedding shapes, checkpoint status, and error summaries. It does not write
patient-level records, train weights, refit preprocessing, join unrelated
cohorts, or produce six-modality clinical predictions. A passing report
confirms software-level branch inference only; it does not establish clinical
validity or paired six-modality data.
