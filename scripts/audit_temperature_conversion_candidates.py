from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

def locate(filename):
    matches = list(RAW.rglob(filename))
    if not matches:
        raise FileNotFoundError(filename)
    return matches[0]

vitals = pd.read_csv(
    locate("vitalPeriodic.csv.gz"),
    usecols=["patientunitstayid", "observationoffset", "temperature"]
)

patients = pd.read_csv(
    locate("patient.csv.gz"),
    usecols=["patientunitstayid", "hospitalid"]
)

df = vitals.merge(patients, on="patientunitstayid", how="left")
df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
df = df.dropna(subset=["temperature"])

for label, subset in [
    ("Above 45", df[df.temperature > 45]),
    ("Below 30", df[df.temperature < 30]),
]:
    print(f"\n{'=' * 65}\n{label}")
    print(f"Records: {len(subset):,}")
    print(f"Distinct stays: {subset.patientunitstayid.nunique():,}")

    if subset.empty:
        continue

    print("\nOverall distribution:")
    print(subset.temperature.describe(percentiles=[.01, .10, .25, .50, .75, .90, .99]))

    print("\nBy hospital:")
    print(
        subset.groupby("hospitalid").temperature.agg(
            records="count",
            stays="size",
            minimum="min",
            median="median",
            maximum="max"
        ).sort_values("records", ascending=False).to_string()
    )

    print("\nMost frequent values:")
    print(subset.temperature.round(2).value_counts().head(20).to_string())

    print("\nRepresentative records:")
    print(
        subset[
            ["patientunitstayid", "hospitalid", "observationoffset", "temperature"]
        ].head(20).to_string(index=False)
    )