import csv
import gzip
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"

def read_csv(name):
    path = DATA / f"{name}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

categories = {
    "invasive_ventilation": [],
    "noninvasive_ventilation": [],
    "vasopressor": [],
    "rrt": [],
    "dialysis_catheter_only": [],
}

for row in read_csv("treatment"):
    description = (row.get("treatmentstring") or "").strip().lower()

    if not description:
        continue

    is_niv = (
        "non-invasive ventilation" in description
        or "noninvasive ventilation" in description
        or "face mask" in description
    )

    if "mechanical ventilation" in description:
        if is_niv:
            categories["noninvasive_ventilation"].append(row)
        else:
            categories["invasive_ventilation"].append(row)

    if "vasopressor" in description:
        categories["vasopressor"].append(row)

    if any(term in description for term in [
        "dialysis", "hemodialysis", "cvvhd", "cvvh", "crrt",
        "renal replacement"
    ]):
        if "insertion of venous catheter" in description:
            categories["dialysis_catheter_only"].append(row)
        else:
            categories["rrt"].append(row)

# Map ICU stays to distinct patient identifiers.
stay_to_patient = {}

for row in read_csv("patient"):
    stay_to_patient[row["patientunitstayid"]] = row["uniquepid"]

print("=" * 75)
print("UNIHEALTH: TREATMENT SUPPORT SUMMARY")
print("=" * 75)

for category, records in categories.items():
    stays = {r["patientunitstayid"] for r in records}
    patients = {stay_to_patient.get(s) for s in stays}
    offsets = []

    for r in records:
        try:
            offsets.append(float(r["treatmentoffset"]))
        except (ValueError, TypeError):
            pass

    status = Counter(
        (r.get("activeupondischarge") or "").strip().lower()
        for r in records
    )

    print(f"\n{category.upper()}")
    print("-" * 55)
    print(f"Records: {len(records):,}")
    print(f"Distinct ICU stays: {len(stays):,}")
    print(f"Distinct patients: {len(patients):,}")

    if offsets:
        print(f"Minimum offset: {min(offsets):,.0f} minutes")
        print(f"Maximum offset: {max(offsets):,.0f} minutes")
        print(f"Negative offsets: {sum(x < 0 for x in offsets):,}")
        print(f"Zero offsets: {sum(x == 0 for x in offsets):,}")
        print(f"Positive offsets: {sum(x > 0 for x in offsets):,}")

    print(f"Active at discharge: {status.get('true', 0):,}")
    print(f"Not active at discharge: {status.get('false', 0):,}")

    descriptions = Counter(
        (r.get("treatmentstring") or "").strip()
        for r in records
    )

    print("Most frequent descriptions:")
    for description, count in descriptions.most_common(8):
        print(f"  {count:>6,} | {description}")

print("\n" + "=" * 75)
print("SUMMARY COMPLETED")
print("=" * 75)
