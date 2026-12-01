
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/eicu-collaborative-research-database-demo-2.0.1")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

patient = pd.read_csv(DATA_DIR / "patient.csv.gz", low_memory=False)

age = patient["age"].astype("string").str.strip()
numeric_age = pd.to_numeric(age, errors="coerce")
over_89 = age.str.fullmatch(r">\s*89", case=False, na=False)

adult = numeric_age.ge(18).fillna(False) | over_89.fillna(False)

cohort = patient.loc[adult].copy()

# Preserve the original age representation.
cohort["age_category"] = age.loc[adult]

# Count ICU stays per individual.
cohort["patient_icu_stay_count"] = (
    cohort.groupby("uniquepid")["patientunitstayid"]
    .transform("nunique")
)

columns = [
    "patientunitstayid",
    "uniquepid",
    "age_category",
    "gender",
    "hospitalid",
    "unittype",
    "unitstaytype",
    "unitdischargeoffset",
    "unitdischargestatus",
    "hospitaldischargestatus",
    "patient_icu_stay_count",
]

cohort = cohort[columns].sort_values(
    ["uniquepid", "patientunitstayid"]
)

output_file = OUTPUT_DIR / "adult_cohort.csv"
cohort.to_csv(output_file, index=False)

print("\nADULT COHORT MANIFEST")
print("=" * 50)
print(f"Adult ICU stays: {len(cohort):,}")
print(f"Distinct adult patients: {cohort['uniquepid'].nunique():,}")
print(
    "Patients with multiple ICU stays:",
    cohort.loc[
        cohort["patient_icu_stay_count"] > 1, "uniquepid"
    ].nunique()
)
print("\nICU unit types:")
print(cohort["unittype"].value_counts(dropna=False))

print("\nUnit discharge status:")
print(cohort["unitdischargestatus"].value_counts(dropna=False))

print(f"\nSaved: {output_file}")
