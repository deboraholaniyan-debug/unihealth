import csv
import gzip
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"

CATEGORIES = [
    "invasive_ventilation",
    "vasopressor",
    "rrt"
]

def read_csv(name):
    path = DATA / f"{name}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

def classify(description):
    s = (description or "").strip().lower()

    if "insertion of venous catheter" in s:
        return None

    if "vasopressor" in s:
        return "vasopressor"

    if any(term in s for term in [
        "dialysis", "hemodialysis", "c v v h", "cvvh",
        "cvvhd", "crrt", "renal replacement"
    ]):
        return "rrt"

    if "mechanical ventilation" in s:
        if any(term in s for term in [
            "non-invasive", "noninvasive", "face mask"
        ]):
            return None
        return "invasive_ventilation"

    return None

patient_data = {}
for row in read_csv("patient"):
    stay = row["patientunitstayid"]
    try:
        discharge = float(row["unitdischargeoffset"])
    except (ValueError, TypeError):
        discharge = None

    patient_data[stay] = {
        "patient": row["uniquepid"],
        "discharge": discharge
    }

# Retain the earliest documented offset for each category per stay.
first_events = defaultdict(dict)

for row in read_csv("treatment"):
    category = classify(row.get("treatmentstring"))
    if category is None:
        continue

    try:
        offset = float(row["treatmentoffset"])
    except (ValueError, TypeError):
        continue

    stay = row["patientunitstayid"]
    previous = first_events[stay].get(category)

    if previous is None or offset < previous:
        first_events[stay][category] = offset

print("=" * 76)
print("UNIHEALTH: CATEGORY-SPECIFIC FIRST EVENT AUDIT")
print("=" * 76)

# First documented event timing by category.
for category in CATEGORIES:
    offsets = [
        records[category]
        for records in first_events.values()
        if category in records
    ]

    print(f"\n{category.upper()}")
    print("-" * 60)
    print(f"Stays with category records: {len(offsets):,}")
    print(f"Before ICU admission (<0h): {sum(x < 0 for x in offsets):,}")
    print(f"0-24h: {sum(0 <= x <= 1440 for x in offsets):,}")
    print(f">24-48h: {sum(1440 < x <= 2880 for x in offsets):,}")
    print(f">48-72h: {sum(2880 < x <= 4320 for x in offsets):,}")
    print(f">72h: {sum(x > 4320 for x in offsets):,}")

# Count category-specific first events in the first prediction window.
print("\nFIRST LANDMARK: (24h, 48h]")
print("-" * 60)

first_window = defaultdict(list)

for stay, records in first_events.items():
    discharge = patient_data.get(stay, {}).get("discharge")

    for category, offset in records.items():
        if 1440 < offset <= 2880:
            first_window[category].append((stay, offset, discharge))

for category in CATEGORIES:
    events = first_window[category]
    eligible = [
        item for item in events
        if item[2] is not None and item[2] >= item[1]
    ]

    print(f"\n{category}:")
    print(f"First category records in window: {len(events):,}")
    print(f"Before or at recorded ICU discharge: {len(eligible):,}")

# Composite of new category-specific first events in first window.
composite_stays = set()
for records in first_window.values():
    composite_stays.update(stay for stay, _, _ in records)

print("\nCOMPOSITE FIRST-LANDMARK SUMMARY")
print("-" * 60)
print(f"Distinct ICU stays with a new category record: "
      f"{len(composite_stays):,}")

# Check patient-level uniqueness implications.
composite_patients = {
    patient_data[stay]["patient"]
    for stay in composite_stays
    if stay in patient_data
}

print(f"Distinct patients represented: {len(composite_patients):,}")

print("\n" + "=" * 76)
print("CATEGORY-SPECIFIC AUDIT COMPLETED — NO LABELS CREATED")
print("=" * 76)
