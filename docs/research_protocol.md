# UniHealth research protocol — version 0.1

## 1. Study design

Retrospective, multicohort clinical prediction model development and external evaluation, subject to dataset access, data availability, and endpoint feasibility.

## 2. Target population

Adults aged 18 years or older admitted to an eligible ICU. The initial development cohort is planned around MIMIC-IV. eICU-CRD is a candidate external evaluation cohort, conditional on compatible variables and outcome definitions.

The exact study period, ICU types, transfer handling, repeat admissions and exclusions must be finalised after the cohort feasibility audit.

## 3. Prediction task

At six-hour landmark intervals, use information available during the preceding 24 hours to estimate the probability of a qualifying deterioration event in the next 24 hours.

For landmark time t:

- observation window: [t - 24 hours, t]
- prediction window: (t, t + 24 hours]
- label: 1 if a qualifying event occurs in the prediction window, otherwise 0, subject to censoring and eligibility rules.

The observation window and prediction window must not overlap. Features recorded after t must never enter the prediction. A negative label is valid only when outcome ascertainment is complete through t + 24 hours; otherwise the landmark must be excluded or handled using a prespecified censoring/competing-risk method.

## 4. Proposed primary outcome

A composite of new initiation of invasive mechanical ventilation, vasopressor support, renal replacement therapy, cardiac arrest, or ICU death within 24 hours.

This is a proposed endpoint, not a validated phenotype. Before label generation:
1. define each component using source-specific tables and codes;
2. define what counts as new initiation versus continuation;
3. specify timestamp precedence and documentation delays;
4. specify exclusions for patients already receiving the relevant support;
5. define how ICU discharge, transfer, and other competing events are handled;
6. conduct chart/clinical expert review where feasible;
7. report each component separately as well as the composite.

Do not assume treatment initiation is a purely biological endpoint; it is also affected by clinical practice and resource availability.

## 5. Modalities

The software architecture supports text, images, audio, video, tabular variables and physiological signals. The primary clinical cohort may not contain all six modalities linked to the same patient and landmark.

The feasibility report must therefore quantify availability at patient, ICU-stay and landmark levels. Modalities without valid temporal linkage may be used in separate representation-learning benchmarks, but must not be presented as contributors to the primary ICU prediction experiment.

## 6. Data partitioning

Partition by patient, not by row or landmark. All ICU stays and prediction landmarks belonging to a patient must remain in one partition. Use a development/validation/test strategy with a temporally separated internal test where feasible. Keep external data untouched during model development.

## 7. Baselines

- Logistic regression
- Gradient-boosted trees (e.g. XGBoost, if installed)
- A temporal structured-data baseline
- Individual modality models where sufficient data exist
- Early fusion and late fusion
- Shared embedding model without quality weighting
- Full missingness- and quality-aware model

## 8. Evaluation

Discrimination: AUROC, AUPRC, sensitivity, specificity, PPV and NPV.

Calibration: Brier score, calibration slope/intercept and reliability plots.

Clinical utility: lead time, alerts per patient-day, sensitivity at a prespecified alert burden and decision-curve analysis.

Robustness: missing modality patterns, data corruption, temporal shift, external validation and relevant subgroup analyses.

Use patient-level bootstrap confidence intervals. Report prevalence and denominators with all metrics. Do not select thresholds on the test set.

## 9. Bias, leakage and missingness

Document missingness mechanisms and measurement frequency. Distinguish not measured, technically unavailable, not linked and data lost. Consider that clinical testing frequency can itself reflect clinician concern. Conduct sensitivity analyses rather than assuming missing completely at random.

## 10. Ethics and governance

Use only data accessed under the relevant data-use agreements and institutional approvals. MIMIC/eICU access requires their prescribed credentialing and training. Any prospective South African data collection, especially audio/video, requires appropriate ethics and institutional permissions, consent or approved waiver, privacy safeguards and secure storage.

## 11. Reporting

Follow TRIPOD+AI and relevant institutional requirements. Preserve code, configuration, cohort extraction parameters, package versions, random seeds and model checkpoints. Never publish restricted patient-level data.
