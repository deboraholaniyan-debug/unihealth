
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"
COHORT_FILE = ROOT / "data" / "processed" / "adult_cohort.csv"

CATEGORIES = [
    "invasive_ventilation",
    "vasopressor",
    "rrt",
]


def read_gzip_csv(name):
    with gzip.open(
        DATA / f"{name}.csv.gz",
        "rt",
        encoding="utf-8",
        newline=""
    ) as f:
        yield from csv.DictReader(f)


def classify(description):
    s = (description or "").strip().lower()

    if "insertion of venous catheter" in s:
        return None

    if "vasopressor" in s:
        return "vasopressor"

    if any(term in s for term in [
        "dialysis", "hemodialysis", "c v v h",
        "cvvh", "cvvhd", "crrt", "renal replacement"
    ]):
        return "rrt"

    if "mechanical ventilation" in s:
        if any(term in s for term in [
            "non-invasive", "noninvasive", "face mask"
        ]):
            return None
        return "invasive_ventilation"

    return None


def to_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


# --------------------------------------------------
# 1. Load adult cohort
# --------------------------------------------------

patients = {}

with open(COHORT_FILE, encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        stay = row["patientunitstayid"]

        patients[stay] = {
            "uniquepid": row["uniquepid"],
            "hospitalid": row["hospitalid"],
            "unittype": row["unittype"],
            "discharge": to_float(row["unitdischargeoffset"]),
            "status": row["unitdischargestatus"],
        }

adult_stays = set(patients)

print("=" * 78)
print("UNIHEALTH: TREATMENT EVENT DEFINITION AUDIT")
print("=" * 78)
print(f"Adult ICU stays: {len(adult_stays):,}")


# --------------------------------------------------
# 2. Audit all classified treatment descriptions
# --------------------------------------------------

description_counts = {
    category: Counter() for category in CATEGORIES
}

first_events = defaultdict(dict)

for row in read_gzip_csv("treatment"):
    stay = row["patientunitstayid"]

    if stay not in adult_stays:
        continue

    description = (row.get("treatmentstring") or "").strip()
    category = classify(description)

    if category is None:
        continue

    description_counts[category][description] += 1

    offset = to_float(row.get("treatmentoffset"))

    if offset is None:
        continue

    old = first_events[stay].get(category)

    if old is None or offset < old["offset"]:
        first_events[stay][category] = {
            "offset": offset,
            "description": description,
        }


print("\n1. CLASSIFIED TREATMENT DESCRIPTIONS")
print("-" * 78)

for category in CATEGORIES:
    print(f"\n{category.upper()}")

    for description, count in description_counts[category].most_common():
        print(f"  {count:>6,} | {description}")


# --------------------------------------------------
# 3. Support overlap by ICU stay
# --------------------------------------------------

stay_combinations = Counter()
patient_combinations = defaultdict(set)

for stay, category_events in first_events.items():
    categories_present = tuple(
        category for category in CATEGORIES
        if category in category_events
    )

    if not categories_present:
        continue

    stay_combinations[categories_present] += 1

    patient = patients[stay]["uniquepid"]
    patient_combinations[patient].update(categories_present)


print("\n\n2. SUPPORT CATEGORY OVERLAP")
print("-" * 78)

print("\nICU stay-level combinations:")

for combination, count in sorted(
    stay_combinations.items(),
    key=lambda x: (-len(x[0]), x[0])
):
    print(f"  {' + '.join(combination)}: {count:,}")

patient_combinations_count = Counter(
    tuple(category for category in CATEGORIES if category in categories)
    for categories in patient_combinations.values()
)

print("\nDistinct patient-level combinations:")

for combination, count in sorted(
    patient_combinations_count.items(),
    key=lambda x: (-len(x[0]), x[0])
):
    print(f"  {' + '.join(combination)}: {count:,}")


# --------------------------------------------------
# 4. Inspect first events after ICU discharge
# --------------------------------------------------

print("\n\n3. FIRST EVENTS AFTER ICU DISCHARGE")
print("-" * 78)

post_discharge = []

for stay, category_events in first_events.items():
    discharge = patients[stay]["discharge"]

    if discharge is None:
        continue

    for category, event in category_events.items():
        if event["offset"] > discharge:
            post_discharge.append({
                "stay": stay,
                "patient": patients[stay]["uniquepid"],
                "hospital": patients[stay]["hospitalid"],
                "unit": patients[stay]["unittype"],
                "category": category,
                "event_offset": event["offset"],
                "discharge_offset": discharge,
                "difference": event["offset"] - discharge,
                "status": patients[stay]["status"],
                "description": event["description"],
            })

if not post_discharge:
    print("No post-discharge first events found.")

for item in sorted(post_discharge, key=lambda x: x["difference"]):
    print(
        f"\nStay: {item['stay']} | Patient: {item['patient']}"
        f"\nHospital: {item['hospital']} | Unit: {item['unit']}"
        f"\nCategory: {item['category']}"
        f"\nTreatment: {item['description']}"
        f"\nEvent offset: {item['event_offset']:.1f} min"
        f"\nDischarge offset: {item['discharge_offset']:.1f} min"
        f"\nAfter discharge: {item['difference']:.1f} min"
        f"\nDischarge status: {item['status']}"
    )

print(f"\nTotal post-discharge first-event records: {len(post_discharge)}")

print("\n" + "=" * 78)
print("TREATMENT EVENT AUDIT COMPLETED")
print("=" * 78)
