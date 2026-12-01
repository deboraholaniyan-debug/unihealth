
from pathlib import Path

import pandas as pd

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ROOT / "data" / "raw"
    / "eicu-collaborative-research-database-demo-2.0.1"
)

NURSE_PATH = DATA / "nurseCharting.csv.gz"
LANDMARK_PATH = ROOT / "data" / "processed" / "landmark_outcomes.csv"

OUTPUT_PATH = (
    ROOT / "data" / "processed"
    / "temperature_landmark_coverage_audit.csv"
)

LOOKBACK_MINUTES = 1440

# ---------------------------------------------------------
# 1. Load validated landmarks and nursing temperature data
# ---------------------------------------------------------

landmarks = pd.read_csv(LANDMARK_PATH)

required_landmark_columns = [
    "patientunitstayid",
    "uniquepid",
    "landmark_offset",
    "discharge_offset",
]

missing = set(required_landmark_columns) - set(landmarks.columns)
if missing:
    raise ValueError(f"Missing landmark columns: {sorted(missing)}")

nurse = pd.read_csv(
    NURSE_PATH,
    compression="gzip",
    usecols=[
        "patientunitstayid",
        "nursingchartcelltypevalname",
        "nursingchartvalue",
        "nursingchartoffset",
        "nursingchartentryoffset",
    ],
    low_memory=False,
)

# Use Celsius-labelled records only.
# The paired Fahrenheit records are not independent observations.
temperature = nurse[
    nurse["nursingchartcelltypevalname"]
    .astype("string")
    .str.strip()
    .str.lower()
    .eq("temperature (c)")
].copy()

for column in [
    "nursingchartvalue",
    "nursingchartoffset",
    "nursingchartentryoffset",
]:
    temperature[column] = pd.to_numeric(
        temperature[column], errors="coerce"
    )

temperature = temperature.reset_index(drop=True)
temperature["temperature_record_id"] = temperature.index

# ---------------------------------------------------------
# 2. Apply the temperature harmonisation policy
# ---------------------------------------------------------

from unihealth.temperature import harmonise_temperature

harmonised = harmonise_temperature(
    temperature["nursingchartvalue"]
)

temperature = pd.concat(
    [temperature, harmonised],
    axis=1,
)

# ---------------------------------------------------------
# 3. Record-level timestamp audit
# ---------------------------------------------------------

stay_discharge = (
    landmarks[
        ["patientunitstayid", "discharge_offset"]
    ]
    .drop_duplicates("patientunitstayid")
)

temperature = temperature.merge(
    stay_discharge,
    on="patientunitstayid",
    how="left",
    validate="many_to_one",
)

temperature["entry_delay_minutes"] = (
    temperature["nursingchartentryoffset"]
    - temperature["nursingchartoffset"]
)

record_checks = {
    "Celsius-labelled records": len(temperature),
    "Missing numeric temperature": temperature["temperature_raw"].isna().sum(),
    "Primary-eligible harmonised values": temperature[
        "temperature_primary_eligible"
    ].sum(),
    "Fahrenheit-like conversions": temperature[
        "temperature_unit_converted"
    ].sum(),
    "Negative observation offsets": temperature[
        "nursingchartoffset"
    ].lt(0).sum(),
    "Beyond ICU discharge": (
        temperature["nursingchartoffset"]
        > temperature["discharge_offset"]
    ).sum(),
    "Entry before observation": temperature[
        "entry_delay_minutes"
    ].lt(0).sum(),
}

print("\nRECORD-LEVEL TEMPERATURE AUDIT")
print("=" * 60)

for name, value in record_checks.items():
    print(f"{name}: {value:,}")

# ---------------------------------------------------------
# 4. Join observations to actual prediction landmarks
# ---------------------------------------------------------

landmark_keys = [
    "patientunitstayid",
    "uniquepid",
    "landmark_offset",
    "discharge_offset",
]

joined = temperature.merge(
    landmarks[landmark_keys],
    on="patientunitstayid",
    how="inner",
    suffixes=("_record", "_landmark"),
)

obs = joined["nursingchartoffset"]
entry = joined["nursingchartentryoffset"]
discharge = joined["discharge_offset_landmark"]
landmark = joined["landmark_offset"]

# ---------------------------------------------------------
# 5. Construct progressively stricter eligibility masks
# ---------------------------------------------------------

candidate = joined["temperature_primary_eligible"].fillna(False)

valid_observation_time = (
    obs.notna()
    & obs.ge(0)
    & obs.le(discharge)
)

valid_documentation_order = (
    entry.notna()
    & entry.ge(obs)
)

available_at_landmark = (
    entry.notna()
    & entry.le(landmark)
)

inside_lookback = (
    obs.ge(landmark - LOOKBACK_MINUTES)
    & obs.lt(landmark)
)

stages = {
    "1. Harmonised primary-eligible temperature": candidate,
    "2. Valid ICU observation time": (
        candidate & valid_observation_time
    ),
    "3. Valid documentation ordering": (
        candidate
        & valid_observation_time
        & valid_documentation_order
    ),
    "4. Documented by prediction landmark": (
        candidate
        & valid_observation_time
        & valid_documentation_order
        & available_at_landmark
    ),
    "5. Within preceding 24-hour lookback": (
        candidate
        & valid_observation_time
        & valid_documentation_order
        & available_at_landmark
        & inside_lookback
    ),
}

window_keys = ["patientunitstayid", "landmark_offset"]

# ---------------------------------------------------------
# 6. Report progressive landmark coverage
# ---------------------------------------------------------

print("\nPROGRESSIVE LANDMARK COVERAGE")
print("=" * 75)

coverage_results = []

total_windows = landmarks[window_keys].drop_duplicates().shape[0]
total_stays = landmarks["patientunitstayid"].nunique()

for name, mask in stages.items():
    selected = joined.loc[mask]

    covered_windows = selected[window_keys].drop_duplicates().shape[0]
    covered_stays = selected["patientunitstayid"].nunique()

    contributions = len(selected)

    result = {
        "stage": name,
        "covered_windows": covered_windows,
        "total_windows": total_windows,
        "window_coverage_pct": (
            100 * covered_windows / total_windows
        ),
        "covered_stays": covered_stays,
        "total_stays": total_stays,
        "stay_coverage_pct": (
            100 * covered_stays / total_stays
        ),
        "measurement_window_contributions": contributions,
    }

    coverage_results.append(result)

    print(f"\n{name}")
    print(
        f"  Windows: {covered_windows:,}/{total_windows:,} "
        f"({result['window_coverage_pct']:.2f}%)"
    )
    print(
        f"  ICU stays: {covered_stays:,}/{total_stays:,} "
        f"({result['stay_coverage_pct']:.2f}%)"
    )
    print(f"  Measurement-window contributions: {contributions:,}")

# ---------------------------------------------------------
# 7. Summarise final eligible temperature features
# ---------------------------------------------------------

final_mask = stages[
    "5. Within preceding 24-hour lookback"
]

eligible = joined.loc[final_mask].copy()

eligible["temperature_recency_minutes"] = (
    eligible["landmark_offset"]
    - eligible["nursingchartoffset"]
)

summary = (
    eligible.groupby(window_keys)
    .agg(
        temperature_mean=("temperature_c_primary", "mean"),
        temperature_min=("temperature_c_primary", "min"),
        temperature_max=("temperature_c_primary", "max"),
        temperature_sd=("temperature_c_primary", "std"),
        temperature_count=("temperature_c_primary", "count"),
        temperature_recency_minutes=(
            "temperature_recency_minutes", "min"
        ),
        temperature_converted_count=(
            "temperature_unit_converted", "sum"
        ),
    )
    .reset_index()
)

summary["temperature_conversion_fraction"] = (
    summary["temperature_converted_count"]
    / summary["temperature_count"]
)

summary.to_csv(OUTPUT_PATH, index=False)

print("\nFINAL ELIGIBLE TEMPERATURE SUMMARY")
print("=" * 60)

print(f"Eligible measurement-window contributions: {len(eligible):,}")
print(f"Covered landmark windows: {len(summary):,}")
print(
    "Windows with converted observations:",
    summary["temperature_converted_count"].gt(0).sum()
)
print(
    "Mean temperature across landmark-level means:",
    round(summary["temperature_mean"].mean(), 3)
)
print(
    "Median temperature recency (minutes):",
    round(summary["temperature_recency_minutes"].median(), 1)
)

print("\nTEMPERATURE COUNT DISTRIBUTION")
print(
    summary["temperature_count"]
    .describe(percentiles=[0.50, 0.90, 0.95, 0.99])
    .to_string()
)

print(f"\nSaved audit feature summary to: {OUTPUT_PATH}")
