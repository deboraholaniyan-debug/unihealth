import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"

CATEGORIES = ["invasive_ventilation", "vasopressor", "rrt"]
START = 1440
STEP = 360
HORIZON = 1440

def read_csv(name):
    with gzip.open(DATA / f"{name}.csv.gz", "rt",
                   encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

def classify(description):
    s = (description or "").strip().lower()

    if "insertion of venous catheter" in s:
        return None
    if "vasopressor" in s:
        return "vasopressor"
    if any(x in s for x in [
        "dialysis", "hemodialysis", "c v v h",
        "cvvh", "cvvhd", "crrt", "renal replacement"
    ]):
        return "rrt"
    if "mechanical ventilation" in s:
        if any(x in s for x in [
            "non-invasive", "noninvasive", "face mask"
        ]):
            return None
        return "invasive_ventilation"
    return None

patients = {}
for r in read_csv("patient"):
    patients[r["patientunitstayid"]] = r["uniquepid"]

discharge = {}
for r in read_csv("patient"):
    try:
        discharge[r["patientunitstayid"]] = float(r["unitdischargeoffset"])
    except (ValueError, TypeError):
        pass

first = defaultdict(dict)
for r in read_csv("treatment"):
    category = classify(r.get("treatmentstring"))
    if category is None:
        continue
    try:
        offset = float(r["treatmentoffset"])
    except (ValueError, TypeError):
        continue

    stay = r["patientunitstayid"]
    old = first[stay].get(category)
    if old is None or offset < old:
        first[stay][category] = offset

# Count the number of landmark windows containing each first event.
event_windows = Counter()
positive_rows = Counter()
positive_stays = defaultdict(set)
positive_patients = defaultdict(set)

for stay, category_events in first.items():
    end = discharge.get(stay)
    if end is None:
        continue

    t = START
    while t < end:
        observed_end = min(t + HORIZON, end)
        qualifying = []

        for category in CATEGORIES:
            offset = category_events.get(category)
            if offset is not None and t < offset <= observed_end:
                qualifying.append((category, offset))

        if qualifying:
            positive_rows["composite"] += 1
            positive_stays["composite"].add(stay)
            positive_patients["composite"].add(patients.get(stay))

            for category, offset in qualifying:
                positive_rows[category] += 1
                positive_stays[category].add(stay)
                positive_patients[category].add(patients.get(stay))
                event_windows[(stay, category, offset)] += 1

        t += STEP

print("=" * 72)
print("UNIHEALTH: POSITIVE EVENT MULTIPLICITY AUDIT")
print("=" * 72)

for category in CATEGORIES:
    keys = [
        key for key in event_windows
        if key[1] == category
    ]
    multiplicity = Counter(event_windows[k] for k in keys)

    print(f"\n{category.upper()}")
    print("-" * 55)
    print(f"Unique stay-category events: {len(keys):,}")
    print(f"Positive landmark rows: {positive_rows[category]:,}")
    print(f"Distinct ICU stays: {len(positive_stays[category]):,}")
    print(f"Distinct patients: {len(positive_patients[category]):,}")
    print(f"Window multiplicity distribution: {dict(sorted(multiplicity.items()))}")

all_events = list(event_windows)
all_patients = positive_patients["composite"]

print("\nCOMPOSITE")
print("-" * 55)
print(f"Unique stay-category events: {len(all_events):,}")
print(f"Positive landmark rows: {positive_rows['composite']:,}")
print(f"Distinct ICU stays: {len(positive_stays['composite']):,}")
print(f"Distinct patients: {len(all_patients):,}")

print("\nPATIENT REPEAT CHECK")
print("-" * 55)
patient_stays = defaultdict(set)
for stay, patient in patients.items():
    patient_stays[patient].add(stay)

positive_patient_stays = {
    patient: patient_stays[patient]
    for patient in all_patients
    if patient is not None
}
repeated = sum(len(stays) > 1 for stays in positive_patient_stays.values())

print(f"Positive patients with multiple ICU stays in the full dataset: {repeated:,}")

print("\n" + "=" * 72)
print("AUDIT COMPLETED — NO DATASET OR LABELS CREATED")
print("=" * 72)
