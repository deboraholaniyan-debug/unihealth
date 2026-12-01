from pathlib import Path
import pandas as pd

RAW = Path("data/raw")

files = list(RAW.rglob("patient.csv.gz"))
if not files:
    raise FileNotFoundError("patient.csv.gz not found")

patient = pd.read_csv(
    files[0],
    usecols=[
        "patientunitstayid",
        "uniquepid",
        "age",
        "hospitalid",
        "unitdischargeoffset",
        "unitdischargestatus"
    ]
)

age = patient["age"].astype("string").str.strip()
numeric_age = pd.to_numeric(age, errors="coerce")

over_89 = age.str.fullmatch(r">\s*89", case=False, na=False)

adult = (
    numeric_age.ge(18).fillna(False)
    | over_89.fillna(False)
)

minor = numeric_age.lt(18).fillna(False)

unknown = ~(adult | minor)

print("\nADULT COHORT AUDIT")
print("=" * 55)

print(f"Total ICU stays: {len(patient):,}")
print(f"Adult stays: {int(adult.sum()):,}")
print(f"Minor stays: {int(minor.sum()):,}")
print(f"Unknown age stays: {int(unknown.sum()):,}")

print("\nAge classification reconciliation:")
print(f"Total classified: {int((adult | minor | unknown).sum()):,}")

assert int(adult.sum() + minor.sum() + unknown.sum()) == len(patient)