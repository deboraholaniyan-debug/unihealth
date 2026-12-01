from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

def locate(filename):
    matches = list(RAW.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {RAW}")
    return matches[0]

vital_file = locate("vitalPeriodic.csv.gz")
patient_file = locate("patient.csv.gz")

vitals = pd.read_csv(
    vital_file,
    usecols=["patientunitstayid", "observationoffset", "temperature"]
)

patients = pd.read_csv(
    patient_file,
    usecols=["patientunitstayid", "hospitalid"]
)

df = vitals.merge(patients, on="patientunitstayid", how="left")
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
df = df.dropna(subset=["temperature", "hospitalid"])

for hospital in [253, 396, 208]:
    x = df.loc[df["hospitalid"] == hospital, "temperature"]
    if x.empty:
        continue

    print(f"\n{'=' * 65}")
    print(f"HOSPITAL {hospital}")
    print(f"Total temperature readings: {len(x):,}")
    print(f"Distinct ICU stays: {df.loc[df['hospitalid'] == hospital, 'patientunitstayid'].nunique():,}")
    print(f"Minimum: {x.min():.2f}")
    print(f"1st percentile: {x.quantile(0.01):.2f}")
    print(f"10th percentile: {x.quantile(0.10):.2f}")
    print(f"Median: {x.median():.2f}")
    print(f"90th percentile: {x.quantile(0.90):.2f}")
    print(f"99th percentile: {x.quantile(0.99):.2f}")
    print(f"Maximum: {x.max():.2f}")

    print("\nTemperature ranges:")
    print(f"Below 30: {int((x < 30).sum()):,}")
    print(f"30 to 45: {int(((x >= 30) & (x <= 45)).sum()):,}")
    print(f"Above 45: {int((x > 45).sum()):,}")

    print("\nMost frequent recorded values:")
    print(x.round(1).value_counts().head(20).to_string())