# UniHealth: A Six-Modality Multimodal AI Framework for Health Risk Prediction

UniHealth is a research framework exploring multimodal artificial intelligence for health-risk prediction. It integrates six data modalities—clinical text, medical imaging, respiratory audio, video-derived physiological signals, structured clinical variables and physiological measurements—within a unified representation-learning and prediction architecture.

The framework combines modality-specific feature extraction, quality-aware multimodal fusion and a binary prediction head. Its current implementation includes a six-modality proof of concept (POC) designed to demonstrate the technical integration of heterogeneous data sources.

**Research focus:** Missingness-aware multimodal representation learning for early prediction of ICU deterioration.

> **Important research limitation:** The current six-modality POC uses synthetic cross-cohort alignment for four independently sourced modalities. It does not establish patient-level or temporal correspondence across all six modalities. Its prediction outputs and diagnostic metrics are engineering demonstrations, not evidence of clinical performance or clinical utility.

## 1. Six-modality architecture

UniHealth integrates the following modalities:

| Modality | Data representation | Current role |
|---|---|---|
| Text | Clinical text-derived features | Text branch |
| Image | Chest X-ray embeddings | Image branch |
| Audio | Respiratory audio embeddings | Audio branch |
| Video | Video-derived rPPG signal features | Video branch |
| Tabular | Structured clinical variables | Clinical branch |
| Physiological | Physiological measurements | Physiological branch |

Each modality is processed through a modality-specific representation branch. The resulting representations are projected into a shared 512-dimensional space and combined through a quality-aware fusion mechanism. A binary prediction head produces the final prediction output.

The architecture is intended to support heterogeneous inputs and modality availability. Its current POC demonstrates the integration workflow rather than a clinically validated six-way multimodal model.

See `docs/six_modality_architecture.md` and `docs/six_modality_poc.md`.

## 2. Data sources and alignment strategy

The current implementation draws on independently sourced datasets:

- **eICU:** Clinical and physiological features used to construct prediction landmarks and the organ-support escalation target.
- **NIH ChestX-ray:** Medical imaging data used to generate chest X-ray representations.
- **ICBHI Respiratory Sound Database:** Respiratory audio data used to generate audio representations.
- **Video recordings:** Five recordings used for exploratory video-derived physiological signal analysis.
- **Clinical text:** Available clinical text records used by the text branch.

These sources do not constitute a single patient-linked, temporally aligned six-modality cohort.

For the current POC, text, image, audio and video records are independently assigned to eICU prediction landmarks using seeded bootstrap sampling. This creates artificial multimodal samples for demonstrating the fusion and prediction pipeline. It does not establish that the modalities belong to the same patient or represent the same clinical episode.

The tabular and physiological branches use eICU landmark-aligned features. The other four branches use independently sourced records.

**Consequently, the current POC must not be interpreted as a clinically valid six-modality prediction experiment.**

## 3. Current proof-of-concept implementation

The six-modality POC demonstrates:

- Modality-specific data loading and representation generation.
- Projection of six modality branches into a shared 512-dimensional embedding space.
- Quality-aware fusion of modality representations.
- Binary prediction using the fused representation.
- Patient-grouped training and test partitioning for the eICU landmark cohort.
- Prediction outputs and modality fusion-weight summaries.
- Reproducible execution using a fixed random seed.

The current experiment used 11,339 labelled eICU landmarks, with 9,053 training landmarks and 2,286 test landmarks.

The fusion gate and binary prediction head were trained. Existing image, audio, tabular and physiological branch representations were reused and frozen. The text and video adapters were randomly initialised and frozen rather than trained as learned modality encoders.

Fusion weights describe the behaviour of the implemented fusion gate. They should not be interpreted as causal effects, independent feature importance or evidence that a modality contributes clinically meaningful information.

## 4. Prediction target and interpretation

The POC uses an eICU composite organ-support escalation label based on documentation-time proxies for qualifying events within the prediction horizon.

The event documentation timestamps are not necessarily equivalent to the actual onset times of clinical interventions. Therefore, the endpoint should be interpreted as a research-defined documentation-based target rather than a fully validated clinical phenotype.

The POC produces diagnostic metrics and prediction probabilities to demonstrate the computational workflow. These outputs must not be used for clinical decision-making or reported as validated clinical performance.

Further work is required to establish:
- Clinically defensible event definitions and timestamps.
- Patient-level and temporal matching across modalities.
- Validated modality-specific encoders.
- Independent validation and appropriate comparator models.
- Calibration, subgroup performance and clinical utility.

## 5. Repository structure

```text
unihealth/
├── configs/       # Cohort and experiment configuration
├── docs/          # Research protocol, architecture and documentation
├── reports/       # Report directory placeholder
├── scripts/       # Data preparation, audits, training and evaluation
├── sql/           # Cohort extraction and clinical queries
├── tests/         # Automated tests
└── unihealth/     # Core framework implementation
```

Dataset files, model checkpoints, fitted preprocessors, embeddings and generated experiment outputs are excluded from the Git repository.

## 6. Environment and installation

The project has been developed and tested in a Windows CPU environment.

Create and activate a virtual environment using PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a Windows CPU installation using the locked dependencies:

```powershell
pip install -r requirements-lock-windows-cpu.txt
```

Use the dependency versions specified by the selected requirements file.

## 7. Running the tests

Run the automated test suite from the repository root:

```powershell
python -m pytest -q
```

The current test suite covers data contracts, cohort auditing, modality integration, temporal processing and six-modality POC components.

## 8. Running the six-modality POC

After obtaining the required datasets, preparing the modality-specific inputs and placing the necessary local model artefacts in their expected locations, run:

```powershell
python scripts/run_six_modality_poc.py --epochs 12 --batch-size 128 --seed 2026
```

The experiment generates outputs under:

```text
outputs/six_modality_poc/
```

These outputs include the trained POC predictor, prediction results and fusion-weight summaries. They are generated locally and are not tracked in Git.

Refer to `docs/six_modality_poc.md` and `docs/real_data_adapter_integration.md` for implementation details and data requirements.

## 9. Research safeguards

The following safeguards guide the development of UniHealth:

1. Prevent temporal leakage by excluding observations recorded after the prediction landmark.
2. Keep all records belonging to the same patient within a single data partition where patient identifiers are available.
3. Distinguish patient-level linkage from synthetic cross-cohort assignment.
4. Record modality availability and data quality rather than assuming complete observations.
5. Keep independently sourced datasets and their respective data-use conditions separate.
6. Do not interpret synthetic alignment as genuine multimodal clinical correspondence.
7. Do not report diagnostic POC metrics as validated clinical performance.
8. Keep restricted clinical datasets, patient-level records and derived artefacts outside public version control.
9. Comply with dataset access conditions, institutional ethics requirements and applicable data-protection obligations.

## 10. Future research directions

The next development phase will focus on strengthening the scientific validity of the framework through:

- Patient-level and temporally aligned multimodal cohort construction.
- Training and validation of the text and video representation branches.
- Improved missingness-aware and quality-aware fusion strategies.
- Modality ablation and unimodal comparator experiments.
- Independent temporal and external validation.
- Calibration, explainability, subgroup analysis and clinical utility assessment.

The longer-term objective is to investigate whether appropriately aligned multimodal representations can improve early risk prediction while maintaining interpretability, robustness and clinical relevance.

---

**Project:** UniHealth  
**Repository:** [deboraholaniyan-debug/unihealth](https://github.com/deboraholaniyan-debug/unihealth)  
**Project status:** Six-modality engineering proof of concept  
**Research domain:** Multimodal AI, machine learning and clinical risk prediction
