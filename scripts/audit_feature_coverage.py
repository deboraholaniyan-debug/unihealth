
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "eicu-collaborative-research-database-demo-2.0.1"
PROCESSED = ROOT / "data" / "processed"

LOOKBACK = 1440

PERIODIC = [
    "temperature", "sao2", "heartrate", "respiration", "cvp",
    "etco2", "systemicsystolic", "systemicdiastolic",
    "systemicmean", "pasystolic", "padiastolic", "pamean",
    "st1", "st2", "st3", "icp"
]

APERIODIC = [
    "noninvasivesystolic", "noninvasivediastolic",
    "noninvasivemean", "paop", "cardiacoutput",
    "cardiacinput", "svr", "svri", "pvr", "pvri"
]


def read_csv(name):
    path = DATA / f"{name}.csv.gz"

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
        newline=""
    ) as f:
        yield from csv.DictReader(f)


def numeric(value):
    try:
        x = float(value)

        if x == x and abs(x) != float("inf"):
            return x

        return None

    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------
# 1. Load validated adult ICU landmark combinations
# ---------------------------------------------------------------------

landmark_file = PROCESSED / "landmark_outcomes.csv"

if not landmark_file.exists():
    raise FileNotFoundError(
        f"Validated landmark file not found: {landmark_file}"
    )

landmarks = defaultdict(list)

with open(
    landmark_file,
    "r",
    encoding="utf-8",
    newline=""
) as f:
    for row in csv.DictReader(f):
        stay = row["patientunitstayid"]
        landmark = numeric(row.get("landmark_offset"))

        if landmark is not None:
            landmarks[stay].append(landmark)

# Sort landmark times for consistent processing.
for stay in landmarks:
    landmarks[stay].sort()

total_landmarks = sum(
    len(times) for times in landmarks.values()
)

if total_landmarks == 0:
    raise ValueError("No valid landmark observations were loaded.")

print("=" * 78)
print("UNIHEALTH: 24-HOUR LOOKBACK FEATURE COVERAGE AUDIT")
print("=" * 78)

print(f"Adult ICU stays represented: {len(landmarks):,}")
print(f"Total landmark windows: {total_landmarks:,}")


# ---------------------------------------------------------------------
# 2. Initialise feature coverage and measurement counters
# ---------------------------------------------------------------------

coverage = {
    "vitalPeriodic": defaultdict(Counter),
    "vitalAperiodic": defaultdict(Counter),
    "lab": defaultdict(Counter)
}

record_counts = {
    "vitalPeriodic": Counter(),
    "vitalAperiodic": Counter(),
    "lab": Counter()
}


# ---------------------------------------------------------------------
# 3. Audit physiological measurement tables
# ---------------------------------------------------------------------

def audit_table(table, offset_column, feature_columns):

    for row in read_csv(table):

        stay = row.get("patientunitstayid")

        if stay not in landmarks:
            continue

        offset = numeric(row.get(offset_column))

        if offset is None:
            continue

        # Identify features with numeric measurements.
        valid_features = []

        for feature in feature_columns:

            value = numeric(row.get(feature))

            if value is not None:
                valid_features.append(feature)

        if not valid_features:
            continue

        # Evaluate the measurement against each landmark
        # belonging to the same ICU stay.
        for landmark in landmarks[stay]:

            window_start = landmark - LOOKBACK

            # Include measurements in:
            # [landmark - 1440, landmark)
            #
            # The upper boundary is exclusive to prevent
            # measurements at the prediction landmark from
            # entering the predictor window.
            if window_start <= offset < landmark:

                landmark_key = (stay, landmark)

                for feature in valid_features:

                    coverage[table][feature][landmark_key] += 1

                    record_counts[table][feature] += 1


audit_table(
    "vitalPeriodic",
    "observationoffset",
    PERIODIC
)

audit_table(
    "vitalAperiodic",
    "observationoffset",
    APERIODIC
)


# ---------------------------------------------------------------------
# 4. Audit laboratory measurements
# ---------------------------------------------------------------------

for row in read_csv("lab"):

    stay = row.get("patientunitstayid")

    if stay not in landmarks:
        continue

    offset = numeric(row.get("labresultoffset"))
    result = numeric(row.get("labresult"))
    name = (row.get("labname") or "").strip()

    if offset is None or result is None or not name:
        continue

    for landmark in landmarks[stay]:

        window_start = landmark - LOOKBACK

        if window_start <= offset < landmark:

            landmark_key = (stay, landmark)

            coverage["lab"][name][landmark_key] += 1

            record_counts["lab"][name] += 1


# ---------------------------------------------------------------------
# 5. Report physiological feature coverage
# ---------------------------------------------------------------------

for table, features in [
    ("vitalPeriodic", PERIODIC),
    ("vitalAperiodic", APERIODIC)
]:

    print(f"\n{table.upper()}")
    print("-" * 78)

    for feature in features:

        windows = len(coverage[table][feature])

        percentage = (
            100 * windows / total_landmarks
            if total_landmarks else 0
        )

        measurements = record_counts[table][feature]

        print(
            f"{feature:25s} "
            f"windows={windows:6,} "
            f"coverage={percentage:6.2f}% "
            f"measurements={measurements:8,}"
        )


# ---------------------------------------------------------------------
# 6. Report the 40 most frequently observed laboratory features
# ---------------------------------------------------------------------

print("\nLABORATORY FEATURES — TOP 40 BY LANDMARK COVERAGE")
print("-" * 78)

lab_features = sorted(
    coverage["lab"],
    key=lambda feature: len(coverage["lab"][feature]),
    reverse=True
)

for name in lab_features[:40]:

    windows = len(coverage["lab"][name])

    percentage = (
        100 * windows / total_landmarks
        if total_landmarks else 0
    )

    measurements = record_counts["lab"][name]

    print(
        f"{name[:42]:42s} "
        f"windows={windows:6,} "
        f"coverage={percentage:6.2f}% "
        f"measurements={measurements:8,}"
    )


print(
    f"\nDistinct laboratory names with numeric results: "
    f"{len(lab_features):,}"
)


# ---------------------------------------------------------------------
# 7. Final audit summary
# ---------------------------------------------------------------------

print("\n" + "=" * 78)
print("FEATURE COVERAGE AUDIT COMPLETED — NO DATASET CREATED")
print("=" * 78)

print(f"Adult ICU stays audited: {len(landmarks):,}")
print(f"Landmark windows audited: {total_landmarks:,}")
print("Lookback interval: [landmark - 1440, landmark)")
print("Upper boundary: exclusive")
print("Outcome labels: unchanged")
print("Patient-level data: not exported")
