
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT
    / "data"
    / "raw"
    / "eicu-collaborative-research-database-demo-2.0.1"
)

nurse_path = DATA / "nurseCharting.csv.gz"
patient_path = DATA / "patient.csv.gz"

nurse = pd.read_csv(
    nurse_path,
    compression="gzip",
    usecols=[
        "patientunitstayid",
        "nursingchartcelltypevalname",
        "nursingchartvalue",
        "nursingchartoffset",
        "nursingchartentryoffset",
    ],
    low_memory=False,
)

patient = pd.read_csv(
    patient_path,
    compression="gzip",
    usecols=["patientunitstayid", "unitdischargeoffset"],
    low_memory=False,
)

temperature = nurse[
    nurse["nursingchartcelltypevalname"]
    .astype("string")
    .str.strip()
    .str.lower()
    .isin(["temperature (c)", "temperature (f)"])
].copy()

for column in [
    "nursingchartoffset",
    "nursingchartentryoffset",
]:
    temperature[column] = pd.to_numeric(
        temperature[column], errors="coerce"
    )

temperature = temperature.merge(
    patient,
    on="patientunitstayid",
    how="left",
    validate="many_to_one",
)

temperature["unitdischargeoffset"] = pd.to_numeric(
    temperature["unitdischargeoffset"], errors="coerce"
)

temperature["entry_delay_minutes"] = (
    temperature["nursingchartentryoffset"]
    - temperature["nursingchartoffset"]
)

checks = {
    "Total temperature records": len(temperature),
    "Missing observation offset": temperature["nursingchartoffset"].isna().sum(),
    "Missing entry offset": temperature["nursingchartentryoffset"].isna().sum(),
    "Negative observation offset": temperature["nursingchartoffset"].lt(0).sum(),
    "Beyond ICU discharge": (
        temperature["nursingchartoffset"]
        > temperature["unitdischargeoffset"]
    ).sum(),
    "Missing ICU discharge offset": temperature["unitdischargeoffset"].isna().sum(),
    "Entry before observation": temperature["entry_delay_minutes"].lt(0).sum(),
    "Delay above 60 minutes": temperature["entry_delay_minutes"].gt(60).sum(),
    "Delay above 360 minutes": temperature["entry_delay_minutes"].gt(360).sum(),
}

print("\nTEMPERATURE TIMESTAMP VALIDITY AUDIT")
print("=" * 55)

for name, value in checks.items():
    print(f"{name}: {value:,}")

print("\nENTRY DELAY DISTRIBUTION (MINUTES)")
print(
    temperature["entry_delay_minutes"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
    .to_string()
)

print("\nOBSERVATION OFFSET DISTRIBUTION")
print(
    temperature["nursingchartoffset"]
    .describe(percentiles=[0.01, 0.50, 0.90, 0.99])
    .to_string()
)

print("\nEXAMPLES OF NEGATIVE OBSERVATION OFFSETS")
print(
    temperature.loc[
        temperature["nursingchartoffset"].lt(0),
        [
            "patientunitstayid",
            "nursingchartcelltypevalname",
            "nursingchartvalue",
            "nursingchartoffset",
            "nursingchartentryoffset",
        ],
    ].head(15).to_string(index=False)
)
