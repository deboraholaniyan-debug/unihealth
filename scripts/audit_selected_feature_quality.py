import csv
import gzip
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"

VITALS = {
    "vitalPeriodic": [
        "temperature", "sao2", "heartrate", "respiration"
    ],
    "vitalAperiodic": [
        "noninvasivesystolic", "noninvasivediastolic",
        "noninvasivemean"
    ]
}

LABS = {
    "potassium", "sodium", "creatinine", "chloride", "bun",
    "glucose", "calcium", "hct", "hgb", "wbc x 1000",
    "platelets x 1000", "bicarbonate", "hco3"
}

def read_csv(name):
    path = DATA / f"{name}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)

def number(value):
    try:
        x = float(value)
        if x != x or abs(x) == float("inf"):
            return None
        return x
    except (ValueError, TypeError):
        return None

def percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * p
    low = int(pos)
    high = min(low + 1, len(values) - 1)
    fraction = pos - low
    return values[low] * (1 - fraction) + values[high] * fraction

def report(name, values):
    if not values:
        print(f"{name}: no numeric observations")
        return

    print(f"{name}")
    print(f"  Numeric observations: {len(values):,}")
    print(f"  Min: {min(values):,.4f}")
    print(f"  P01: {percentile(values, 0.01):,.4f}")
    print(f"  Median: {percentile(values, 0.50):,.4f}")
    print(f"  P99: {percentile(values, 0.99):,.4f}")
    print(f"  Max: {max(values):,.4f}")

print("=" * 78)
print("UNIHEALTH: SELECTED FEATURE DISTRIBUTION AND UNIT AUDIT")
print("=" * 78)

# Physiological variable distributions.
for table, columns in VITALS.items():
    print(f"\n{table.upper()}")
    print("-" * 65)

    values = {column: [] for column in columns}
    for row in read_csv(table):
        for column in columns:
            x = number(row.get(column))
            if x is not None:
                values[column].append(x)

    for column in columns:
        report(column, values[column])

# Laboratory distributions, grouped by name and unit metadata.
print("\nLABORATORY VARIABLES")
print("-" * 78)

lab_groups = defaultdict(list)
lab_counts = Counter()

for row in read_csv("lab"):
    name = (row.get("labname") or "").strip()
    if name.lower() not in LABS:
        continue

    value = number(row.get("labresult"))
    if value is None:
        continue

    unit_system = (row.get("labmeasurenamesystem") or "").strip()
    unit_interface = (row.get("labmeasurenameinterface") or "").strip()

    key = (name, unit_system, unit_interface)
    lab_groups[key].append(value)
    lab_counts[name] += 1

for name in sorted({key[0] for key in lab_groups}):
    print(f"\n{name}")
    groups = [
        (key, values)
        for key, values in lab_groups.items()
        if key[0] == name
    ]

    for key, values in sorted(groups, key=lambda item: -len(item[1])):
        _, unit_system, unit_interface = key
        print(
            f"  Unit system={unit_system or '[blank]'} | "
            f"Interface={unit_interface or '[blank]'}"
        )
        print(
            f"    n={len(values):,} | "
            f"min={min(values):,.4f} | "
            f"p01={percentile(values, 0.01):,.4f} | "
            f"median={percentile(values, 0.50):,.4f} | "
            f"p99={percentile(values, 0.99):,.4f} | "
            f"max={max(values):,.4f}"
        )

print("\n" + "=" * 78)
print("QUALITY AUDIT COMPLETED — NO VALUES MODIFIED OR REMOVED")
print("=" * 78)
