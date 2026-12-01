-- UniHealth: initial adult ICU stay extraction scaffold for MIMIC-IV.
-- Run only in an authorised MIMIC-IV environment.
-- This query identifies candidate stays; it does NOT generate the
-- deterioration outcome or establish six-modality availability.

WITH adult_patients AS (
    SELECT
        subject_id,
        anchor_age,
        gender
    FROM mimiciv_hosp.patients
    WHERE anchor_age >= 18
),
candidate_stays AS (
    SELECT
        i.subject_id,
        i.hadm_id,
        i.stay_id,
        i.first_careunit,
        i.last_careunit,
        i.intime,
        i.outtime,
        a.admittime,
        a.dischtime,
        p.anchor_age,
        p.gender
    FROM mimiciv_icu.icustays AS i
    INNER JOIN adult_patients AS p
        ON p.subject_id = i.subject_id
    INNER JOIN mimiciv_hosp.admissions AS a
        ON a.hadm_id = i.hadm_id
    WHERE i.intime IS NOT NULL
      AND i.outtime IS NOT NULL
      AND i.outtime > i.intime
)
SELECT *
FROM candidate_stays
ORDER BY subject_id, intime;
