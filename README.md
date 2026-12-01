# UniHealth — CPU-first research starter

**Research focus:** Missingness-aware multimodal representation learning for early prediction of ICU deterioration.

This repository is the first engineering milestone. It implements a data contract, temporal validation, cohort audit, synthetic fixtures, and automated tests. It does **not** contain real patient data, a trained clinical model, or a validated clinical endpoint.

## Environment

- Windows 10/11
- Python 3.10 or 3.11 recommended
- CPU-only
- Local execution
- MIMIC-IV access pending

## 1. Create the environment (PowerShell)

```powershell
cd path\to\unihealth
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 2. Run the tests

```powershell
python -m pytest -q
```

The tests use synthetic examples only.

## 3. Run the synthetic data audit

```powershell
python -m unihealth.cli audit --manifest data/manifests/synthetic_landmarks.jsonl --output reports/synthetic_audit.json
```

The report is written to `reports/synthetic_audit.json`. Synthetic data are for software testing, not clinical inference or performance claims.

## 4. Data contract

Each JSONL line represents one prediction landmark for one ICU stay. A stay may have multiple landmarks, but all landmarks for a patient must remain in the same data partition.

Required top-level fields:

- `patient_id`: pseudonymous patient key
- `stay_id`: ICU stay key
- `landmark_time`: timezone-aware ISO-8601 timestamp
- `observation_start`: start of lookback window
- `observation_end`: end of lookback window; must equal or precede landmark time
- `outcome`: 0 or 1 for the pre-specified prediction target
- `event_time`: required when outcome is 1; timestamp of the qualifying event
- `modalities`: mapping containing the six modality names

Each modality contains an `observations` list. An observation has a timestamp and may have a relative data path and a quality score. Only observations within the lookback window and at or before the landmark are considered available.

The audit deliberately distinguishes:
- no observation in the window;
- an observation recorded after the prediction landmark (temporal leakage);
- malformed or inconsistent records.

The manifest stores metadata and relative paths, not the clinical data payloads.

## 5. Cohort and endpoint status

The proposed cohort is adult ICU stays. The proposed primary endpoint is a composite of new organ support or other qualifying deterioration events within 24 hours after a prediction landmark.

**The endpoint is not yet operationalised.** Before using MIMIC-IV, the research team must write and validate exact event definitions, timestamps, exclusions, competing-event handling, and treatment-state rules for each component. Do not treat the current schema as a validated phenotype.

See:
- `docs/research_protocol.md`
- `docs/data_dictionary.md`
- `docs/mimic_access_and_data_workflow.md`
- `sql/01_adult_icu_cohort.sql`

## 6. Important research safeguards

1. Never use observations timestamped after the landmark.
2. Never let the same patient appear in more than one data split.
3. Keep all stays from one patient in the same split.
4. Do not assume that all six modalities are linked to the same ICU patient or prediction window.
5. Do not interpret missingness as random. Record why a modality may be absent where that information is available.
6. Keep synthetic and real data strictly separated.
7. Do not report clinical performance from synthetic data.
8. Keep MIMIC/eICU source data outside Git and comply with their data-use agreements.

## 7. Current scope and next milestone

Implemented:
- JSONL manifest validation
- lookback-window and temporal-leakage checks
- outcome/event-time consistency checks
- modality availability counts
- patient-level split leakage check
- JSON audit report
- synthetic test fixture and pytest suite

Not yet implemented:
- MIMIC-IV SQL phenotype for the complete composite outcome
- MIMIC-CXR and waveform linkage
- audio/video clinical data acquisition
- pretrained encoders and shared embedding training
- deterioration model training or clinical validation

The next milestone is a real-data feasibility audit after credentialed MIMIC access is granted.
