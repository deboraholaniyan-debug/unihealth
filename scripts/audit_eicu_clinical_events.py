import csv
import gzip
from pathlib import Path
from collections import Counter

ROOT = Path(
    "data/raw/eicu-collaborative-research-database-demo-2.0.1"
)

def read_table(filename):
    with gzip.open(ROOT / filename, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def show_counts(filename, column, limit=25):
    counts = Counter(
        row[column].strip()
        for row in read_table(filename)
        if row.get(column) and row[column].strip()
    )
    print(f"\n{filename} | {column}")
    for value, count in counts.most_common(limit):
        print(f"  {value}: {count:,}")

def show_time_range(filename, columns):
    print(f"\nTIME AUDIT: {filename}")
    for column in columns:
        values = []
        for row in read_table(filename):
            value = row.get(column, "").strip()
            if value:
                try:
                    values.append(float(value))
                except ValueError:
                    pass

        if values:
            print(
                f"  {column}: min={min(values):,.2f}, "
                f"max={max(values):,.2f}, "
                f"records={len(values):,}"
            )
        else:
            print(f"  {column}: no numeric values")

print("=" * 75)
print("UNIHealth: EICU COHORT AND CLINICAL EVENT AUDIT")
print("=" * 75)

# 1. Patient and ICU stay profile
patients = list(read_table("patient.csv.gz"))

print("\nPATIENT COHORT")
print("ICU stays:", len(patients))
print("Distinct patientunitstayid:",
      len({r["patientunitstayid"] for r in patients}))
print("Distinct uniquepid:",
      len({r["uniquepid"] for r in patients if r["uniquepid"]}))

for col in [
    "gender", "age", "unittype", "unitstaytype",
    "hospitaldischargestatus", "unitdischargestatus"
]:
    counts = Counter(
        r[col].strip() for r in patients
        if r.get(col) and r[col].strip()
    )
    print(f"\n{col}:")
    for value, count in counts.most_common(20):
        print(f"  {value}: {count:,}")

# 2. Respiratory and ventilation evidence
show_counts("respiratoryCare.csv.gz", "airwaytype")
show_time_range(
    "respiratoryCare.csv.gz",
    ["respcarestatusoffset", "ventstartoffset", "ventendoffset",
     "priorventstartoffset", "priorventendoffset"]
)

# 3. Infusion drugs: inspect candidates, do not yet classify them
show_counts("infusiondrug.csv.gz", "drugname", 40)
show_time_range("infusiondrug.csv.gz", ["infusionoffset"])

# 4. Treatment terminology
show_counts("treatment.csv.gz", "treatmentstring", 40)

# 5. Renal replacement and dialysis evidence
show_counts("intakeOutput.csv.gz", "cellpath", 30)
show_counts("intakeOutput.csv.gz", "celllabel", 30)
show_time_range("intakeOutput.csv.gz", ["intakeoutputoffset"])

# 6. Clinical text availability
show_counts("note.csv.gz", "notetype", 20)

print("\n" + "=" * 75)
print("CLINICAL EVENT AUDIT COMPLETED")
print("=" * 75)
