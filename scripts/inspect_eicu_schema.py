import csv
import gzip
from pathlib import Path

ROOT = Path("data/raw/eicu-collaborative-research-database-demo-2.0.1")

csv.field_size_limit(10_000_000)

if not ROOT.exists():
    raise FileNotFoundError(f"Dataset folder not found: {ROOT.resolve()}")

files = sorted(ROOT.rglob("*.csv.gz"))

print(f"\nEICU DATASET SCHEMA AUDIT")
print(f"CSV tables found: {len(files)}")
print("=" * 90)

for path in files:
    try:
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            headers = next(reader, [])

            row_count = sum(1 for _ in reader)

        relevant = [
            col for col in headers
            if any(term in col.lower() for term in (
                "patient", "stay", "time", "date", "offset", "id"
            ))
        ]

        print(f"\nTABLE: {path.name}")
        print(f"RECORDS: {row_count:,}")
        print(f"COLUMNS ({len(headers)}): {', '.join(headers)}")
        print(f"IDENTIFIER/TIME CANDIDATES: {', '.join(relevant)}")

    except Exception as exc:
        print(f"\nERROR: {path.name}: {exc}")

print("\n" + "=" * 90)
print("SCHEMA AUDIT COMPLETED")
