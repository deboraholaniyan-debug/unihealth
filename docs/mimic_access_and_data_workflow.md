# MIMIC-IV access and data workflow

## Access checklist

1. Create or sign in to a PhysioNet account.
2. Complete the current required human-subjects research training.
3. Complete the MIMIC credentialing process and sign the applicable data-use agreement.
4. Confirm the current access terms for MIMIC-IV, MIMIC-CXR and any waveform/ECG resource separately.
5. Record the approved project purpose, team members and institutional requirements.
6. Store restricted data only in an approved, access-controlled location. Never commit data or derived patient-level files to GitHub.

Check the official PhysioNet pages for current requirements:
- https://physionet.org/content/mimiciv/
- https://physionet.org/content/mimic-cxr/
- https://physionet.org/content/mimic-iv-ecg/

## Data feasibility sequence

1. Extract eligible adult ICU stays.
2. Audit outcome component availability and timestamps.
3. Audit each modality's patient and stay linkage.
4. Audit whether each modality has observations inside the 24-hour lookback window.
5. Audit whether data are available before the landmark.
6. Quantify event prevalence and censoring.
7. Confirm that enough events and modality coverage exist for the proposed experiments.
8. Freeze cohort definitions and patient-level partitions before model development.

## Important

MIMIC-IV core tables do not, by themselves, provide all six modalities. Audio/video availability must be established from a legitimate, linked source before being counted. ECG files are not synonymous with continuous ICU bedside monitoring. Image and waveform linkage must be validated at the patient and timestamp levels.
