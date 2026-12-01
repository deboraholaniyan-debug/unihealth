import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"

def read_csv(name):
    path = DATA / f"{name}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

def classify(description):
    s = (description or "").strip().lower()

    # Exclude catheter insertion as an outcome event.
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
        if "non-invasive" in s or "noninvasive" in s or "face mask" in s:
            return None
        return "invasive_ventilation"

    return None

patients = {}
for row in read_csv("patient"):
    stay = row["patientunitstayid"]
    try:
        discharge = float(row["unitdischargeoffset"])
    except (ValueError, TypeError):
        discharge = None

    patients[stay] = {
        "patient": row["uniquepid"],
        "discharge": discharge,
        "status": row.get("unitdischargestatus", "")
    }

# Store all qualifying records by stay and category.
events = defaultdict(lambda: defaultdict(list))

for row in read_csv("treatment"):
    category = classify(row.get("treatmentstring"))
    if category is None:
        continue

    try:
        offset = float(row["treatmentoffset"])
    except (ValueError, TypeError):
        continue

    stay = row["patientunitstayid"]
    events[stay][category].append({
        "offset": offset,
        "description": row.get("treatmentstring", "")
    })

categories = [
    "invasive_ventilation",
    "vasopressor",
    "rrt"
]

print("=" * 78)
print("UNIHEALTH: SUPPORT EVENT OVERLAP AND TIMING AUDIT")
print("=" * 78)

# Category-level summary.
for category in categories:
    stays = [
        stay for stay, records in events.items()
        if records.get(category)
    ]
    offsets = [
        item["offset"]
        for stay in stays
        for item in events[stay][category]
    ]

    first_offsets = [
        min(item["offset"] for item in events[stay][category])
        for stay in stays
    ]

    print(f"\n{category.upper()}")
    print("-" * 60)
    print(f"ICU stays with records: {len(stays):,}")
    print(f"Total records: {len(offsets):,}")
    print(f"Stays with repeated records: "
          f"{sum(len(events[s][category]) > 1 for s in stays):,}")
    print(f"First recorded offset before ICU admission: "
          f"{sum(x < 0 for x in first_offsets):,}")
    print(f"First recorded offset before 24 hours: "
          f"{sum(0 <= x < 1440 for x in first_offsets):,}")
    print(f"First recorded offset at/after 24 hours: "
          f"{sum(x >= 1440 for x in first_offsets):,}")

# Overlap between categories at ICU-stay level.
print("\nCATEGORY OVERLAP")
print("-" * 60)

overlap = Counter()
for stay, records in events.items():
    present = tuple(c for c in categories if records.get(c))
    if present:
        overlap[present] += 1

for combination, count in overlap.most_common():
    print(f"{' + '.join(combination)}: {count:,} ICU stays")

# First documented support record of any qualifying category per stay.
print("\nFIRST DOCUMENTED COMPOSITE EVENT")
print("-" * 60)

composite_first = {}
for stay, records in events.items():
    candidates = []
    for category in categories:
        for item in records.get(category, []):
            candidates.append((item["offset"], category))

    if candidates:
        composite_first[stay] = min(candidates)

print(f"ICU stays with at least one qualifying category: "
      f"{len(composite_first):,}")

first_composite_offsets = [
    offset for offset, category in composite_first.values()
]
print(f"First composite record before ICU admission: "
      f"{sum(x < 0 for x in first_composite_offsets):,}")
print(f"First composite record before 24 hours: "
      f"{sum(0 <= x < 1440 for x in first_composite_offsets):,}")
print(f"First composite record at/after 24 hours: "
      f"{sum(x >= 1440 for x in first_composite_offsets):,}")

# Check whether first documented composite records occur before discharge.
after_24_before_discharge = 0
after_24_discharge_unknown = 0
after_24_at_or_after_discharge = 0

for stay, (offset, category) in composite_first.items():
    discharge = patients.get(stay, {}).get("discharge")
    if offset < 1440:
        continue
    if discharge is None:
        after_24_discharge_unknown += 1
    elif offset < discharge:
        after_24_before_discharge += 1
    else:
        after_24_at_or_after_discharge += 1

print("\nCOMPOSITE RECORDS AT/AFTER 24 HOURS")
print("-" * 60)
print(f"Before recorded ICU discharge: {after_24_before_discharge:,}")
print(f"Discharge offset unavailable: {after_24_discharge_unknown:,}")
print(f"At/after recorded ICU discharge: {after_24_at_or_after_discharge:,}")

# Check repeated patient representation in the event cohort.
event_patients = {
    patients[stay]["patient"]
    for stay in composite_first
    if stay in patients
}
print("\nPATIENT-LEVEL SUMMARY")
print("-" * 60)
print(f"Distinct patients represented: {len(event_patients):,}")
print(f"ICU stays represented: {len(composite_first):,}")

print("\n" + "=" * 78)
print("AUDIT COMPLETED — NO OUTCOME LABELS CREATED")
print("=" * 78)
