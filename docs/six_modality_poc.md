# UniHealth six-modality fusion and prediction POC

This patch adds an executable six-branch fusion and binary prediction path. It
uses the existing image, audio, tabular and physiological checkpoints, the
existing six-modality quality-aware fusion gate, and a small binary prediction
head. It writes one 512-dimensional fused representation and an escalation
probability for each held-out eICU landmark in the demonstration split.

## Run

From the project root, with the project's virtual environment active:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python scripts/run_six_modality_poc.py --epochs 12 --batch-size 128 --seed 2026
```

Outputs are written to `outputs/six_modality_poc/`:

- `six_modality_poc_predictor.pt`
- `six_modality_poc_predictions.csv`
- `six_modality_poc_fusion_weight_summary.csv`
- `six_modality_poc_report.json`

## How the POC forms a six-way input

- Tabular and physiological features are actual eICU landmark rows transformed
  with the already-fitted UniHealth preprocessor.
- Text snippets, NIH images, ICBHI audio and rPPG video observations come from
  separate datasets. There is no verified common patient/time key linking them
  to eICU landmarks. For this POC only, the script assigns these records to
  eICU landmarks by seeded bootstrap resampling. It does not claim a match.
- All six branch encoders produce 512-D vectors. A learned quality-aware gate
  fuses them into one 512-D shared vector. A binary head produces the
  demonstration probability for the eICU composite escalation label.
- Existing branch encoders are frozen. The fusion gate and prediction head are
  trained. Text and video adapters remain randomly initialised and frozen.
- The split is grouped by `uniquepid` to avoid patient overlap between the
  demonstration training and test partitions.

## Scientific interpretation — essential

The resampling is an engineering device to exercise the complete six-input
pipeline. It creates artificial multimodal samples. The four independent
cohorts are not paired to the eICU patients or prediction times. Consequently,
loss curves, AUROC, average precision, accuracy, fusion weights and output
probabilities are **pipeline diagnostics only**. They are not estimates of
clinical predictive performance, do not demonstrate cross-modal clinical
complementarity, and must not be used for clinical decisions or presented as
validated six-modality results.

The output report records the synthetic alignment procedure and this
limitation. A valid clinical six-modality study would require patient-level,
temporally valid linkage for all included modalities.
