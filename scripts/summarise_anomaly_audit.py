
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data" / "processed" / "anomaly_audit"

def inspect_file(filename, value_column, categories):
    path = AUDIT / filename

    if not path.exists():
        print(f"\nMissing: {filename}")
        return

    df = pd.read_csv(path)
    print("\n" + "=" * 75)
    print(filename)
    print(f"Total flagged records: {len(df):,}")

    values = pd.to_numeric(df[value_column], errors="coerce")

    for label, condition in categories.items():
        selected = df[condition(values)]
        print(f"{label}: {len(selected):,}")

    display_columns = [
        c for c in [
            "patientunitstayid", "hospitalid",
            "observationoffset", "labresultoffset",
            value_column, "labname",
            "labmeasurenamesystem", "labmeasurenameinterface"
        ] if c in df.columns
    ]

    print("\nRepresentative records:")
    print(df[display_columns].head(15).to_string(index=False))


inspect_file(
    "temperature_anomalies.csv",
    "temperature",
    {
        "Below 30": lambda x: x < 30,
        "Above 45": lambda x: x > 45,
        "Between 30 and 45": lambda x: (x >= 30) & (x <= 45),
    }
)

inspect_file(
    "sao2_anomalies.csv",
    "sao2",
    {
        "Zero or below": lambda x: x <= 0,
        "Above 100": lambda x: x > 100,
    }
)

inspect_file(
    "heartrate_anomalies.csv",
    "heartrate",
    {
        "Zero or below": lambda x: x <= 0,
        "Below 20": lambda x: (x > 0) & (x < 20),
        "Above 250": lambda x: x > 250,
    }
)

inspect_file(
    "respiration_anomalies.csv",
    "respiration",
    {
        "Zero or below": lambda x: x <= 0,
        "Between 0 and 3": lambda x: (x > 0) & (x < 3),
        "Above 80": lambda x: x > 80,
    }
)

inspect_file(
    "blood_pressure_anomalies.csv",
    "noninvasivesystolic",
    {
        "Systolic zero or below": lambda x: x <= 0,
        "Systolic above 300": lambda x: x > 300,
    }
)

for name in [
    "wbc_x_1000",
    "platelets_x_1000",
    "glucose",
    "creatinine",
    "sodium",
]:
    inspect_file(
        f"lab_{name}_anomalies.csv",
        "labresult_numeric",
        {
            "All flagged values": lambda x: x.notna(),
        }
    )

print("\nANOMALY SUMMARY COMPLETED")
