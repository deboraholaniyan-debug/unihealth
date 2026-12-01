
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

COHORT_FILE = PROCESSED / "adult_cohort.csv"
EVENT_FILE = PROCESSED / "first_primary_events.csv"
LABEL_FILE = PROCESSED / "landmark_outcomes.csv"

CATEGORIES = [
    "invasive_ventilation",
    "vasopressor",
    "rrt",
]

VALID_STATUSES = {
    "positive",
    "negative",
    "censored_discharge",
    "competing_death",
    "not_at_risk",
}


def load_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def check(condition, message):
    if not condition:
        raise AssertionError(message)


print("=" * 76)
print("UNIHEALTH: INDEPENDENT LANDMARK VALIDATION")
print("=" * 76)

cohort = load_csv(COHORT_FILE)
events = load_csv(EVENT_FILE)
rows = load_csv(LABEL_FILE)

adult_stays = {
    r["patientunitstayid"] for r in cohort
}

patient_by_stay = {
    r["patientunitstayid"]: r["uniquepid"]
    for r in cohort
}

print(f"Adult cohort stays: {len(adult_stays):,}")
print(f"First primary events: {len(events):,}")
print(f"Landmark rows: {len(rows):,}")


# --------------------------------------------------
# 1. Cohort and row identity
# --------------------------------------------------

seen = set()

for row in rows:
    stay = row["patientunitstayid"]
    landmark = number(row["landmark_offset"])

    check(stay in adult_stays, f"Non-adult stay: {stay}")
    check(landmark is not None, f"Invalid landmark: {stay}")

    check(
        row["uniquepid"] == patient_by_stay[stay],
        f"Patient ID mismatch: {stay}"
    )

    key = (stay, landmark)

    check(key not in seen, f"Duplicate landmark: {key}")
    seen.add(key)

print("\nPASS: Cohort membership and unique stay-landmark keys")


# --------------------------------------------------
# 2. Landmark timing and follow-up
# --------------------------------------------------

for row in rows:

    landmark = number(row["landmark_offset"])
    horizon = number(row["horizon_end"])
    observed = number(row["observed_end"])
    discharge = number(row["discharge_offset"])

    check(
        abs(landmark % 360) < 0.001,
        f"Landmark interval misalignment: {row}"
    )

    check(
        abs(horizon - (landmark + 1440)) < 0.001,
        f"Incorrect horizon: {row}"
    )

    check(
        landmark < discharge,
        f"Landmark at or after discharge: {row}"
    )

    check(
        abs(observed - min(horizon, discharge)) < 0.001,
        f"Incorrect observed endpoint: {row}"
    )

    check(
        int(row["full_horizon_observed"])
        == int(discharge >= horizon),
        f"Incorrect full-horizon flag: {row}"
    )

print("PASS: Landmark timing and follow-up boundaries")


# --------------------------------------------------
# 3. Category-specific labels
# --------------------------------------------------

for row in rows:

    for category in CATEGORIES:

        status = row[f"{category}_status"]
        label = row[f"{category}_label"]

        check(
            status in VALID_STATUSES,
            f"Invalid {category} status: {status}"
        )

        expected_label = (
            "1" if status == "positive"
            else "0" if status == "negative"
            else ""
        )

        check(
            label == expected_label,
            f"Incorrect {category} binary label: {row}"
        )

        event_offset = row[f"{category}_event_offset"]

        if status == "positive":

            event_offset = number(event_offset)

            check(
                event_offset is not None,
                f"Positive without event offset: {row}"
            )

            check(
                number(row["landmark_offset"]) < event_offset
                <= number(row["observed_end"]),
                f"Positive event outside prediction window: {row}"
            )

        else:

            check(
                event_offset == "",
                f"Non-positive row contains positive event offset: {row}"
            )

print("PASS: Category-specific statuses and labels")


# --------------------------------------------------
# 4. Composite endpoint consistency
# --------------------------------------------------

for row in rows:

    category_statuses = [
        row[f"{category}_status"]
        for category in CATEGORIES
    ]

    positive_categories = [
        category
        for category in CATEGORIES
        if row[f"{category}_status"] == "positive"
    ]

    full_horizon = int(row["full_horizon_observed"]) == 1
    expired = row["discharge_status"].strip().lower() == "expired"

    if positive_categories:
        expected = "positive"

    elif all(
        status == "not_at_risk"
        for status in category_statuses
    ):
        expected = "not_at_risk"

    elif full_horizon:
        expected = "negative"

    elif expired:
        expected = "competing_death"

    else:
        expected = "censored_discharge"

    check(
        row["composite_status"] == expected,
        f"Composite status mismatch: {row}"
    )

    expected_categories = ";".join(positive_categories)

    check(
        row["composite_event_categories"] == expected_categories,
        f"Composite event categories mismatch: {row}"
    )

    expected_label = (
        "1" if expected == "positive"
        else "0" if expected == "negative"
        else ""
    )

    check(
        row["composite_label"] == expected_label,
        f"Composite binary label mismatch: {row}"
    )

print("PASS: Composite endpoint consistency")


# --------------------------------------------------
# 5. First event uniqueness
# --------------------------------------------------

event_keys = set()

for event in events:

    stay = event["patientunitstayid"]
    category = event["category"]
    offset = number(event["event_offset"])

    check(stay in adult_stays, f"Invalid event stay: {stay}")
    check(category in CATEGORIES, f"Invalid event category: {category}")
    check(offset is not None, f"Invalid event offset: {event}")

    key = (stay, category)

    check(key not in event_keys, f"Duplicate first event: {key}")
    event_keys.add(key)

print("PASS: First-event table uniqueness")


# --------------------------------------------------
# 6. Reconciliation summary
# --------------------------------------------------

print("\nOUTCOME STATUS COUNTS")
print("-" * 60)

for outcome in ["composite"] + CATEGORIES:

    column = f"{outcome}_status"

    counts = Counter(row[column] for row in rows)

    print(f"\n{outcome.upper()}")

    for status in [
        "positive",
        "negative",
        "censored_discharge",
        "competing_death",
        "not_at_risk",
    ]:
        print(f"{status:22s}: {counts[status]:,}")


print("\nDATASET SUMMARY")
print("-" * 60)

print(f"Landmark rows: {len(rows):,}")
print(
    f"Distinct ICU stays: "
    f"{len({r['patientunitstayid'] for r in rows}):,}"
)
print(
    f"Distinct patients: "
    f"{len({r['uniquepid'] for r in rows}):,}"
)

print("\n" + "=" * 76)
print("ALL LANDMARK VALIDATION CHECKS PASSED")
print("=" * 76)
