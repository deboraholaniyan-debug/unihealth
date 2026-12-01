
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from event_definitions import classify_treatment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"
COHORT_FILE = ROOT / "data" / "processed" / "adult_cohort.csv"

categories = [
    "invasive_ventilation",
    "vasopressor",
    "rrt",
]

counts = Counter()
stays = defaultdict(set)
patients = defaultdict(set)
descriptions = defaultdict(Counter)

with open(COHORT_FILE, encoding="utf-8", newline="") as f:
    cohort = list(csv.DictReader(f))

adult_stays = {
    row["patientunitstayid"]: row["uniquepid"]
    for row in cohort
}

with gzip.open(
    DATA / "treatment.csv.gz",
    "rt",
    encoding="utf-8",
    newline=""
) as f:
    for row in csv.DictReader(f):
        stay = row["patientunitstayid"]

        if stay not in adult_stays:
            continue

        category, indication, decision = classify_treatment(
            row.get("treatmentstring")
        )

        key = (category or "unclassified", indication, decision)
        counts[key] += 1

        if category:
            descriptions[key][row.get("treatmentstring", "")] += 1

            if decision in ("primary", "ambiguous"):
                stays[key].add(stay)
                patients[key].add(adult_stays[stay])

print("=" * 78)
print("UNIHEALTH: REFINED TREATMENT EVENT DICTIONARY")
print("=" * 78)

for key, count in sorted(counts.items()):
    category, indication, decision = key

    print(f"\n{category} | {indication} | {decision}")
    print(f"  Records: {count:,}")
    print(f"  Distinct ICU stays: {len(stays[key]):,}")
    print(f"  Distinct patients: {len(patients[key]):,}")

    for description, n in descriptions[key].most_common():
        print(f"    {n:>5,} | {description}")

print("\n" + "=" * 78)
print("AUDIT COMPLETED")
print("=" * 78)
