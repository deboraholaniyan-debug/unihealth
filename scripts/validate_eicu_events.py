import csv
import gzip
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("data/raw/eicu-collaborative-research-database-demo-2.0.1")

def rows(filename):
    with gzip.open(ROOT / filename, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def number(value):
    try:
        return float(value) if value.strip() else None
    except (ValueError, AttributeError):
        return None

def show_distribution(title, values):
    counts = Counter(values)
    print(f"\n{title}")
    for value, count in counts.most_common(20):
        print(f"  {value}: {count:,}")

print("=" * 80)
print("UNIHealth: EVENT LABEL VALIDATION AUDIT")
print("=" * 80)

# A. Ventilation records
vent_rows = list(rows("respiratoryCare.csv.gz"))

print("\nA. RESPIRATORY CARE")
print("Total records:", len(vent_rows))

for col in ["ventstartoffset", "ventendoffset",
            "priorventstartoffset", "priorventendoffset"]:
    values = [number(r[col]) for r in vent_rows]
    valid = [v for v in values if v is not None]
    print(
        f"{col}: populated={len(valid):,}, "
        f"zero={sum(v == 0 for v in valid):,}, "
        f"nonzero={sum(v != 0 for v in valid):,}, "
        f"missing={len(values) - len(valid):,}"
    )

print("Distinct ICU stays with respiratory records:",
      len({r["patientunitstayid"] for r in vent_rows}))

show_distribution(
    "Airway type",
    [r["airwaytype"].strip() or "[blank]" for r in vent_rows]
)

print("\nSample ventilation records with nonzero vent start:")
shown = 0
for r in vent_rows:
    start = number(r["ventstartoffset"])
    if start not in (None, 0):
        print({
            k: r[k] for k in [
                "patientunitstayid", "respcarestatusoffset",
                "currenthistoryseqnum", "airwaytype",
                "ventstartoffset", "ventendoffset",
                "priorventstartoffset", "priorventendoffset"
            ]
        })
        shown += 1
        if shown == 8:
            break

# B. Vasoactive infusion records
infusions = list(rows("infusiondrug.csv.gz"))

vasoactive_terms = (
    "norepinephrine", "noradrenaline", "vasopressin",
    "phenylephrine", "epinephrine", "adrenaline",
    "dopamine", "dobutamine"
)

vaso = [
    r for r in infusions
    if any(term in r["drugname"].lower() for term in vasoactive_terms)
]

print("\nB. VASOACTIVE INFUSIONS")
print("All infusion records:", len(infusions))
print("Candidate vasoactive records:", len(vaso))
print("Distinct stays with candidate records:",
      len({r["patientunitstayid"] for r in vaso}))

show_distribution(
    "Candidate vasoactive drug names",
    [r["drugname"].strip() for r in vaso]
)

for col in ["drugrate", "infusionrate", "drugamount",
            "volumeoffluid", "patientweight"]:
    nonempty = sum(bool(r[col].strip()) for r in vaso)
    print(f"{col}: populated in {nonempty:,}/{len(vaso):,} candidate records")

print("\nSample candidate infusion records:")
for r in vaso[:12]:
    print({
        k: r[k] for k in [
            "patientunitstayid", "infusionoffset", "drugname",
            "drugrate", "infusionrate", "drugamount",
            "volumeoffluid", "patientweight"
        ]
    })

# C. Structured treatment evidence
treatments = list(rows("treatment.csv.gz"))

keywords = (
    "dialysis", "renal replacement", "hemodialysis",
    "haemodialysis", "hemofiltration", "haemofiltration",
    "crrt", "continuous renal", "mechanical ventilation",
    "vasopressor"
)

print("\nC. RELEVANT STRUCTURED TREATMENTS")
matched = [
    r for r in treatments
    if any(term in r["treatmentstring"].lower() for term in keywords)
]

print("Matching treatment records:", len(matched))
print("Distinct stays:", len({r["patientunitstayid"] for r in matched}))

for r in matched:
    print(
        r["patientunitstayid"],
        r["treatmentoffset"],
        r["treatmentstring"],
        "active at discharge:", r["activeupondischarge"]
    )

# D. Dialysis fluid records
io_rows = list(rows("intakeOutput.csv.gz"))

dialysis_values = [
    number(r["dialysistotal"]) for r in io_rows
]
dialysis_values = [v for v in dialysis_values if v is not None]

nonzero_dialysis = [r for r in io_rows
                    if (number(r["dialysistotal"]) or 0) != 0]

print("\nD. DIALYSIS FLUID MEASUREMENTS")
print("Rows with numeric dialysisTotal:", len(dialysis_values))
print("Nonzero dialysisTotal rows:", len(nonzero_dialysis))
print("Distinct stays with nonzero dialysisTotal:",
      len({r["patientunitstayid"] for r in nonzero_dialysis}))

if dialysis_values:
    print("DialysisTotal range:",
          min(dialysis_values), "to", max(dialysis_values))

# E. Dialysis-related notes
notes = list(rows("note.csv.gz"))
dialysis_notes = [
    r for r in notes
    if any(term in (
        r["notetype"] + " " + r["notepath"] + " " +
        r["notevalue"] + " " + r["notetext"]
    ).lower() for term in (
        "dialysis", "hemodialysis", "haemodialysis",
        "hemofiltration", "haemofiltration", "crrt"
    ))
]

print("\nE. DIALYSIS-RELATED NOTES")
print("Matching note records:", len(dialysis_notes))
print("Distinct stays:", len({r["patientunitstayid"] for r in dialysis_notes}))
show_distribution(
    "Matching note types",
    [r["notetype"].strip() or "[blank]" for r in dialysis_notes]
)

# F. ICU stay duration and discharge information
patients = list(rows("patient.csv.gz"))

durations = [
    number(r["unitdischargeoffset"]) for r in patients
]
durations = [v for v in durations if v is not None]

print("\nF. ICU STAY FOLLOW-UP")
print("Stays:", len(patients))
print("Stays with numeric discharge offset:", len(durations))
if durations:
    print("ICU stay duration (minutes):",
          "min =", min(durations),
          "median =", sorted(durations)[len(durations)//2],
          "max =", max(durations))

print("Distinct patients:", len({r["uniquepid"] for r in patients}))
print("Distinct hospital stays:",
      len({r["patienthealthsystemstayid"] for r in patients}))

print("\n" + "=" * 80)
print("EVENT VALIDATION AUDIT COMPLETED")
print("=" * 80)
