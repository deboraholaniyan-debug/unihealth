
import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

from event_definitions import classify_treatment


# ============================================================
# UNIHEALTH: LANDMARK OUTCOME GENERATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = (
    ROOT / "data" / "raw" /
    "eicu-collaborative-research-database-demo-2.0.1"
)

PROCESSED = ROOT / "data" / "processed"

COHORT_FILE = PROCESSED / "adult_cohort.csv"

EVENT_OUTPUT = PROCESSED / "first_primary_events.csv"
LABEL_OUTPUT = PROCESSED / "landmark_outcomes.csv"

CATEGORIES = [
    "invasive_ventilation",
    "vasopressor",
    "rrt",
]

START = 1440       # First landmark: 24 hours
STEP = 360         # Landmark interval: 6 hours
HORIZON = 1440     # Prediction horizon: 24 hours


# ============================================================
# 1. UTILITIES
# ============================================================

def read_gzip_csv(name):
    path = DATA / f"{name}.csv.gz"

    with gzip.open(
        path,
        "rt",
        encoding="utf-8",
        newline=""
    ) as f:
        yield from csv.DictReader(f)


def to_float(value):
    try:
        result = float(value)

        if math.isfinite(result):
            return result

        return None

    except (ValueError, TypeError):
        return None


def write_csv(path, rows, fieldnames):
    with open(
        path,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 2. LOAD ADULT COHORT
# ============================================================

patients = {}

with open(
    COHORT_FILE,
    encoding="utf-8",
    newline=""
) as f:

    for row in csv.DictReader(f):

        stay = row["patientunitstayid"]

        discharge = to_float(
            row["unitdischargeoffset"]
        )

        if discharge is None:
            raise ValueError(
                f"Missing discharge offset for ICU stay {stay}"
            )

        patients[stay] = {
            "uniquepid": row["uniquepid"],
            "hospitalid": row["hospitalid"],
            "unittype": row["unittype"],
            "discharge": discharge,
            "status": (
                row["unitdischargestatus"] or ""
            ).strip(),
        }


adult_stays = set(patients)

print("=" * 78)
print("UNIHEALTH: LANDMARK OUTCOME GENERATION")
print("=" * 78)

print(f"Adult ICU stays: {len(adult_stays):,}")


# ============================================================
# 3. CLASSIFY TREATMENT RECORDS
# ============================================================

first_events = defaultdict(dict)

event_audit = []

classification_counts = Counter()

for row in read_gzip_csv("treatment"):

    stay = row["patientunitstayid"]

    if stay not in adult_stays:
        continue

    description = (
        row.get("treatmentstring") or ""
    ).strip()

    category, indication, decision = (
        classify_treatment(description)
    )

    if category is None:
        continue

    classification_counts[
        (category, decision)
    ] += 1

    offset = to_float(
        row.get("treatmentoffset")
    )

    # Preserve recognized event records for auditability.
    event_audit.append({
        "patientunitstayid": stay,
        "uniquepid": patients[stay]["uniquepid"],
        "category": category,
        "indication": indication,
        "decision": decision,
        "treatmentoffset": (
            offset if offset is not None else ""
        ),
        "treatmentstring": description,
    })

    # Only primary-eligible records contribute to
    # the primary outcome.
    if decision != "primary" or offset is None:
        continue

    previous = first_events[stay].get(category)

    if previous is None or offset < previous["offset"]:

        first_events[stay][category] = {
            "offset": offset,
            "indication": indication,
            "description": description,
        }


# ============================================================
# 4. SAVE FIRST ELIGIBLE EVENTS
# ============================================================

first_event_rows = []

for stay, category_events in first_events.items():

    for category, event in category_events.items():

        first_event_rows.append({
            "patientunitstayid": stay,
            "uniquepid": patients[stay]["uniquepid"],
            "category": category,
            "event_offset": event["offset"],
            "indication": event["indication"],
            "treatmentstring": event["description"],
        })


first_event_rows.sort(
    key=lambda x: (
        x["patientunitstayid"],
        x["category"]
    )
)

write_csv(
    EVENT_OUTPUT,
    first_event_rows,
    [
        "patientunitstayid",
        "uniquepid",
        "category",
        "event_offset",
        "indication",
        "treatmentstring",
    ]
)


# ============================================================
# 5. OUTCOME CLASSIFICATION
# ============================================================

def classify_window(
    event_offset,
    landmark,
    discharge,
    discharge_status
):

    horizon_end = landmark + HORIZON

    observed_end = min(
        horizon_end,
        discharge
    )

    full_horizon = discharge >= horizon_end

    # A newly documented event within the observed
    # prediction window takes precedence.
    if (
        event_offset is not None
        and landmark < event_offset <= observed_end
    ):
        return "positive"

    # The category has already been documented.
    if (
        event_offset is not None
        and event_offset <= landmark
    ):
        return "not_at_risk"

    # Full 24-hour follow-up without an event.
    if full_horizon:
        return "negative"

    # Death before completion of the prediction horizon.
    if discharge_status.lower() == "expired":
        return "competing_death"

    # Early discharge without a documented event or death.
    return "censored_discharge"


def binary_label(status):

    if status == "positive":
        return 1

    if status == "negative":
        return 0

    return ""


# ============================================================
# 6. GENERATE LANDMARK ROWS
# ============================================================

landmark_rows = []

for stay, patient in patients.items():

    discharge = patient["discharge"]

    category_events = first_events.get(
        stay,
        {}
    )

    landmark = START

    while landmark < discharge:

        horizon_end = landmark + HORIZON

        observed_end = min(
            horizon_end,
            discharge
        )

        full_horizon = (
            discharge >= horizon_end
        )

        row = {
            "patientunitstayid": stay,
            "uniquepid": patient["uniquepid"],
            "hospitalid": patient["hospitalid"],
            "unittype": patient["unittype"],
            "landmark_offset": landmark,
            "horizon_end": horizon_end,
            "observed_end": observed_end,
            "discharge_offset": discharge,
            "discharge_status": patient["status"],
            "full_horizon_observed": int(full_horizon),
        }

        category_statuses = {}

        # ------------------------------------------
        # Category-specific outcomes
        # ------------------------------------------

        for category in CATEGORIES:

            event = category_events.get(category)

            event_offset = (
                event["offset"]
                if event is not None
                else None
            )

            status = classify_window(
                event_offset,
                landmark,
                discharge,
                patient["status"]
            )

            category_statuses[category] = status

            row[f"{category}_status"] = status

            row[f"{category}_label"] = (
                binary_label(status)
            )

            row[f"{category}_event_offset"] = (
                event_offset
                if status == "positive"
                else ""
            )

            row[f"{category}_indication"] = (
                event["indication"]
                if status == "positive"
                else ""
            )

        # ------------------------------------------
        # Composite endpoint
        # ------------------------------------------

        positive_categories = [
            category
            for category, status in category_statuses.items()
            if status == "positive"
        ]

        if positive_categories:

            composite_status = "positive"

        elif all(
            status == "not_at_risk"
            for status in category_statuses.values()
        ):

            composite_status = "not_at_risk"

        elif full_horizon:

            composite_status = "negative"

        elif patient["status"].lower() == "expired":

            composite_status = "competing_death"

        else:

            composite_status = "censored_discharge"

        row["composite_status"] = composite_status

        row["composite_label"] = (
            binary_label(composite_status)
        )

        row["composite_event_categories"] = (
            ";".join(positive_categories)
        )

        landmark_rows.append(row)

        landmark += STEP


# ============================================================
# 7. SAVE LANDMARK DATASET
# ============================================================

if not landmark_rows:
    raise RuntimeError(
        "No landmark observations generated."
    )

fieldnames = list(landmark_rows[0].keys())

write_csv(
    LABEL_OUTPUT,
    landmark_rows,
    fieldnames
)


# ============================================================
# 8. RECONCILIATION AND SUMMARY
# ============================================================

print("\n1. TREATMENT CLASSIFICATION")
print("-" * 78)

for key, count in sorted(classification_counts.items()):
    category, decision = key

    print(
        f"{category:25s} | "
        f"{decision:12s} | "
        f"{count:,}"
    )


print("\n2. FIRST PRIMARY EVENTS")
print("-" * 78)

for category in CATEGORIES:

    events = [
        event
        for event in first_event_rows
        if event["category"] == category
    ]

    unique_stays = {
        event["patientunitstayid"]
        for event in events
    }

    unique_patients = {
        event["uniquepid"]
        for event in events
    }

    print(f"\n{category}")
    print(f"First eligible events: {len(events):,}")
    print(f"Distinct ICU stays: {len(unique_stays):,}")
    print(f"Distinct patients: {len(unique_patients):,}")


print("\n3. LANDMARK STATUS RECONCILIATION")
print("-" * 78)

print(f"Total adult ICU stays: {len(patients):,}")

print(
    f"Stays with at least one landmark: "
    f"{len(set(r['patientunitstayid'] for r in landmark_rows)):,}"
)

print(
    f"Distinct patients represented: "
    f"{len(set(r['uniquepid'] for r in landmark_rows)):,}"
)

print(f"Total landmark rows: {len(landmark_rows):,}")


outcome_columns = [
    ("composite", "composite_status"),
]

outcome_columns.extend(
    (category, f"{category}_status")
    for category in CATEGORIES
)

for name, column in outcome_columns:

    counts = Counter(
        row[column]
        for row in landmark_rows
    )

    positive_stays = {
        row["patientunitstayid"]
        for row in landmark_rows
        if row[column] == "positive"
    }

    positive_patients = {
        row["uniquepid"]
        for row in landmark_rows
        if row[column] == "positive"
    }

    print(f"\n{name.upper()}")
    print("-" * 55)

    for status in [
        "positive",
        "negative",
        "censored_discharge",
        "competing_death",
        "not_at_risk",
    ]:

        print(
            f"{status:22s}: "
            f"{counts.get(status, 0):,}"
        )

    print(
        f"Positive ICU stays: {len(positive_stays):,}"
    )

    print(
        f"Positive patients: {len(positive_patients):,}"
    )


# ============================================================
# 9. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 78)
print("LANDMARK OUTCOME GENERATION COMPLETED")
print("=" * 78)

print(f"\nSaved: {EVENT_OUTPUT}")
print(f"Saved: {LABEL_OUTPUT}")

print("\nNo patient-level data should be committed to GitHub.")
