import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]

matrix_path = root / "data" / "processed" / "landmark_feature_matrix.csv"
outcomes_path = root / "data" / "processed" / "landmark_outcomes.csv"
manifest_path = root / "data" / "processed" / "feature_matrix_manifest.json"

matrix = pd.read_csv(matrix_path, nrows=5)
outcomes = pd.read_csv(outcomes_path)

print("\n========== LANDMARK MATRIX ==========")
print("Columns:")
print(matrix.columns.tolist())

print("\nRelevant matrix columns:")
for col in matrix.columns:
    if any(term in col.lower() for term in [
        "patient", "stay", "landmark", "offset", "time", "hospital"
    ]):
        print(col, "->", matrix[col].dtype)

print("\n========== LANDMARK OUTCOMES ==========")
print("Shape:", outcomes.shape)
print("Columns:")
print(outcomes.columns.tolist())

print("\nOutcome status distributions:")
for col in outcomes.columns:
    if any(term in col.lower() for term in [
        "status", "outcome", "event", "label", "composite"
    ]):
        print(f"\n{col}")
        print(outcomes[col].value_counts(dropna=False).head(15).to_string())

print("\n========== MANIFEST ==========")
with open(manifest_path, "r", encoding="utf-8") as f:
    manifest = json.load(f)

print(json.dumps(manifest, indent=2)[:6000])
