
from pathlib import Path
import pandas as pd

DATA = Path(
    r"C:\Users\USER\Documents\UniHealth_Data\text\mtsamples\mtsamples.csv"
)

OUTPUT = DATA.parent

df = pd.read_csv(DATA)

df["text_key"] = (
    df["transcription"]
    .fillna("")
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Remove empty transcription groups.
df = df[df["text_key"] != ""].copy()

# Identify groups with exactly one specialty label.
group_stats = (
    df.groupby("text_key")
    .agg(
        records=("medical_specialty", "size"),
        specialty_count=("medical_specialty", "nunique"),
        specialty=("medical_specialty", "first"),
    )
    .reset_index()
)

consistent_keys = set(
    group_stats.loc[
        group_stats["specialty_count"] == 1,
        "text_key"
    ]
)

consistent = df[
    df["text_key"].isin(consistent_keys)
].copy()

# Retain one record per unique transcription.
consistent = (
    consistent
    .drop_duplicates(subset="text_key")
    .reset_index(drop=True)
)

# Exclude helper column from final dataset.
consistent = consistent.drop(columns=["text_key"])

output_file = OUTPUT / "mtsamples_consistent.csv"

consistent.to_csv(output_file, index=False)

print("=" * 65)
print("MTSAMPLES CONSISTENT-LABEL AUDIT")
print("=" * 65)

print("Original records:", len(df))
print("Unique transcription groups:", len(group_stats))
print(
    "Consistently labelled groups:",
    len(consistent)
)
print(
    "Conflicting groups excluded:",
    int((group_stats["specialty_count"] > 1).sum())
)

print("\nRetained specialty distribution:")

distribution = consistent["medical_specialty"].value_counts()

print(distribution.to_string())

print("\nSpecialties with at least 20 unique records:")
print(int((distribution >= 20).sum()))

print("\nSpecialties with at least 10 unique records:")
print(int((distribution >= 10).sum()))

print("\nOutput:", output_file)
