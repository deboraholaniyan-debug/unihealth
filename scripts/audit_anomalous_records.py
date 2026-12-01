
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"
OUT = ROOT / "data" / "processed" / "anomaly_audit"

OUT.mkdir(parents=True, exist_ok=True)


def read_table(name, columns):
    path = RAW / f"{name}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset table: {path}")
    return pd.read_csv(path, usecols=columns, low_memory=False)


def save_audit(name, frame):
    path = OUT / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"{name}: {len(frame):,} flagged records -> {path}")


print("=" * 75)
print("UNIHEALTH: TARGETED ANOMALY AUDIT")
print("=" * 75)

# Hospital identifiers provide context for possible source-specific anomalies.
patient = read_table(
    "patient",
    ["patientunitstayid", "hospitalid"]
)

# 1. Temperature: investigate possible mixed scales and invalid values.
vitals = read_table(
    "vitalPeriodic",
    [
        "patientunitstayid", "observationoffset",
        "temperature", "sao2", "heartrate", "respiration"
    ]
)

vitals = vitals.merge(
    patient,
    on="patientunitstayid",
    how="left"
)

temp = vitals[vitals["temperature"].notna()].copy()
temp["temperature_flag"] = "review"

temp = temp[
    (temp["temperature"] < 30) |
    (temp["temperature"] > 45)
]

save_audit("temperature_anomalies", temp)

# 2. Physiological values: broad screening thresholds.
vital_rules = {
    "sao2": lambda x: (x <= 0) | (x > 100),
    "heartrate": lambda x: (x <= 0) | (x < 20) | (x > 250),
    "respiration": lambda x: (x <= 0) | (x < 3) | (x > 80),
}

for variable, rule in vital_rules.items():
    flagged = vitals[
        vitals[variable].notna() &
        rule(vitals[variable])
    ].copy()
    save_audit(f"{variable}_anomalies", flagged)

# 3. Non-invasive blood pressure.
bp = read_table(
    "vitalAperiodic",
    [
        "patientunitstayid", "observationoffset",
        "noninvasivesystolic", "noninvasivediastolic",
        "noninvasivemean"
    ]
)

bp = bp.merge(patient, on="patientunitstayid", how="left")

bp_conditions = (
    (bp["noninvasivesystolic"] <= 0) |
    (bp["noninvasivesystolic"] > 300) |
    (bp["noninvasivediastolic"] <= 0) |
    (bp["noninvasivediastolic"] > 200) |
    (bp["noninvasivemean"] <= 0) |
    (bp["noninvasivemean"] > 200)
)

save_audit(
    "blood_pressure_anomalies",
    bp[bp_conditions].copy()
)

# 4. Selected laboratory extremes.
lab = read_table(
    "lab",
    [
        "patientunitstayid", "labresultoffset",
        "labname", "labresult", "labresulttext",
        "labmeasurenamesystem", "labmeasurenameinterface"
    ]
)

lab["labresult_numeric"] = pd.to_numeric(
    lab["labresult"], errors="coerce"
)

lab["labname_clean"] = (
    lab["labname"].astype(str).str.strip().str.lower()
)

lab_rules = {
    "wbc_x_1000": (
        lab["labname_clean"].eq("wbc x 1000") &
        (lab["labresult_numeric"] > 100)
    ),
    "platelets_x_1000": (
        lab["labname_clean"].eq("platelets x 1000") &
        (lab["labresult_numeric"] > 1000)
    ),
    "glucose": (
        lab["labname_clean"].eq("glucose") &
        (lab["labresult_numeric"] > 1000)
    ),
    "creatinine": (
        lab["labname_clean"].eq("creatinine") &
        (lab["labresult_numeric"] > 15)
    ),
    "potassium": (
        lab["labname_clean"].eq("potassium") &
        (
            (lab["labresult_numeric"] < 1) |
            (lab["labresult_numeric"] > 10)
        )
    ),
    "sodium": (
        lab["labname_clean"].eq("sodium") &
        (
            (lab["labresult_numeric"] < 100) |
            (lab["labresult_numeric"] > 200)
        )
    ),
}

for name, condition in lab_rules.items():
    flagged = lab[condition].copy()
    save_audit(f"lab_{name}_anomalies", flagged)

print("\n" + "=" * 75)
print("ANOMALY AUDIT COMPLETED")
print("No source values were modified or removed.")
print(f"Review files in: {OUT}")
print("=" * 75)
