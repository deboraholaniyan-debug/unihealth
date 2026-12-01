
from pathlib import Path
from collections import Counter, defaultdict
import zipfile
import pandas as pd

ARCHIVE = Path(
    r"C:\Users\USER\Desktop\github-tins\archive (5).zip"
)

with zipfile.ZipFile(ARCHIVE) as z:
    files = z.infolist()

    image_files = [
        f for f in files
        if f.filename.lower().endswith(".png")
    ]

    csv_path = "sample/sample_labels.csv"

    with z.open(csv_path) as stream:
        df = pd.read_csv(stream)

    # Identify repeated image basenames.
    by_name = defaultdict(list)

    for item in image_files:
        by_name[Path(item.filename).name].append(item)

    repeated = {
        name: entries
        for name, entries in by_name.items()
        if len(entries) > 1
    }

    identical = 0
    different = 0

    for name, entries in repeated.items():
        signatures = {
            (entry.CRC, entry.file_size)
            for entry in entries
        }

        if len(signatures) == 1:
            identical += 1
        else:
            different += 1

    expected = set(df["Image Index"].astype(str))
    available = set(by_name)

    missing = expected - available
    unlabelled = available - expected

    print("=" * 65)
    print("NIH IMAGE INTEGRITY AUDIT")
    print("=" * 65)

    print("Label records:", len(df))
    print("Unique image basenames:", len(by_name))
    print("Image files in archive:", len(image_files))
    print("Repeated basenames:", len(repeated))
    print("Repeated basenames with identical CRC/size:", identical)
    print("Repeated basenames with different CRC/size:", different)
    print("Labelled images missing from archive:", len(missing))
    print("Images without label records:", len(unlabelled))

    print("\nExample repeated image paths:")
    for name, entries in list(repeated.items())[:5]:
        print(name)
        for entry in entries:
            print("  ", entry.filename)

    if missing:
        print("\nMissing examples:", list(missing)[:10])

    if unlabelled:
        print("\nUnlabelled examples:", list(unlabelled)[:10])

    # Label consistency checks.
    print("\nLabel integrity:")
    print("Duplicate Image Index records:",
          df["Image Index"].duplicated().sum())

    print("Missing Patient IDs:",
          df["Patient ID"].isna().sum())

    print("Unique patients:",
          df["Patient ID"].nunique())

    # Check whether No Finding co-occurs with another finding.
    conflicts = df[
        df["Finding Labels"].str.contains(
            "No Finding", na=False
        )
        &
        df["Finding Labels"].str.contains(
            r"\|", na=False
        )
    ]

    print("No Finding co-occurrence conflicts:",
          len(conflicts))

    print("\nPatient image-count distribution:")
    print(
        df.groupby("Patient ID").size()
        .describe()
        .round(2)
        .to_string()
    )

print("\nAudit completed.")
