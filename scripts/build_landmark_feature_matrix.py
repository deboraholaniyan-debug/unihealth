
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 0. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = (
    ROOT
    / "data"
    / "raw"
    / "eicu-collaborative-research-database-demo-2.0.1"
)

PROCESSED = ROOT / "data" / "processed"

LANDMARK_FILE = PROCESSED / "landmark_outcomes.csv"
COHORT_FILE = PROCESSED / "adult_cohort.csv"
TEMPERATURE_FILE = (
    PROCESSED / "temperature_landmark_coverage_audit.csv"
)

OUTPUT_FILE = PROCESSED / "landmark_feature_matrix.csv"
MANIFEST_FILE = PROCESSED / "feature_matrix_manifest.json"

LOOKBACK_MINUTES = 1440
CHUNK_SIZE = 50_000


# ============================================================
# 1. FEATURE DEFINITIONS
# ============================================================

VITAL_PERIODIC = {
    "heartrate": "heart_rate",
    "sao2": "spo2",
    "respiration": "respiratory_rate",
}

VITAL_APERIODIC = {
    "noninvasivesystolic": "nibp_systolic",
    "noninvasivediastolic": "nibp_diastolic",
    "noninvasivemean": "nibp_mean",
}


# Exact laboratory-name mapping after strip/lower normalisation.
LAB_NAME_MAP = {
    "bedside glucose": "lab_glucose",
    "glucose": "lab_glucose",
    "sodium": "lab_sodium",
    "potassium": "lab_potassium",
    "chloride": "lab_chloride",
    "bicarbonate": "lab_bicarbonate",
    "hco3": "lab_bicarbonate",
    "creatinine": "lab_creatinine",
    "bun": "lab_bun",
    "calcium": "lab_calcium",
    "magnesium": "lab_magnesium",
    "hgb": "lab_hemoglobin",
    "hct": "lab_hematocrit",
    "wbc x 1000": "lab_wbc",
    "platelets x 1000": "lab_platelets",
    "albumin": "lab_albumin",
    "ast (sgot)": "lab_ast",
    "alt (sgpt)": "lab_alt",
    "total bilirubin": "lab_total_bilirubin",
    "phosphate": "lab_phosphate",
    "lactate": "lab_lactate",
    "pt - inr": "lab_inr",
}


# Accepted measurement-system units.
# Values are not converted between incompatible units.
LAB_ACCEPTED_UNITS = {
    "lab_glucose": {"mg/dl"},
    "lab_sodium": {"mmol/l", "meq/l"},
    "lab_potassium": {"mmol/l", "meq/l"},
    "lab_chloride": {"mmol/l", "meq/l"},
    "lab_bicarbonate": {"mmol/l", "meq/l"},
    "lab_creatinine": {"mg/dl"},
    "lab_bun": {"mg/dl"},
    "lab_calcium": {"mg/dl"},
    "lab_magnesium": {"mg/dl"},
    "lab_hemoglobin": {"g/dl"},
    "lab_hematocrit": {"%"},
    "lab_wbc": {"k/mcl"},
    "lab_platelets": {"k/mcl"},
    "lab_albumin": {"g/dl"},
    "lab_ast": {"units/l"},
    "lab_alt": {"units/l"},
    "lab_total_bilirubin": {"mg/dl"},
    "lab_phosphate": {"mg/dl"},
    "lab_lactate": {"mmol/l"},
    "lab_inr": {"ratio"},
}

LAB_FEATURES = sorted(set(LAB_NAME_MAP.values()))

VITAL_FEATURES = (
    list(VITAL_PERIODIC.values())
    + list(VITAL_APERIODIC.values())
)


STATIC_PREDICTORS = [
    "age_category",
    "gender",
    "unittype",
    "unitstaytype",
]


OUTCOME_COLUMNS = [
    "invasive_ventilation_status",
    "invasive_ventilation_label",
    "invasive_ventilation_event_offset",
    "invasive_ventilation_indication",
    "vasopressor_status",
    "vasopressor_label",
    "vasopressor_event_offset",
    "vasopressor_indication",
    "rrt_status",
    "rrt_label",
    "rrt_event_offset",
    "rrt_indication",
    "composite_status",
    "composite_label",
    "composite_event_categories",
]


IDENTIFIER_COLUMNS = [
    "patientunitstayid",
    "uniquepid",
    "hospitalid",
    "landmark_offset",
    "horizon_end",
    "observed_end",
    "discharge_offset",
    "discharge_status",
    "full_horizon_observed",
]


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def require_file(path: Path) -> None:
    """Raise an explicit error when a required file is unavailable."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def normalise_text(series: pd.Series) -> pd.Series:
    """Normalise text fields for exact mapping."""

    return (
        series
        .astype("string")
        .str.strip()
        .str.casefold()
    )


def initialise_accumulator():
    """
    Create a feature-specific accumulator.

    Each feature stores one state per landmark:

        [
            count,
            sum,
            sum_of_squares,
            minimum,
            maximum,
            latest_observation_offset
        ]
    """

    return defaultdict(dict)


def update_feature(
    joined: pd.DataFrame,
    value_column: str,
    feature_name: str,
    offset_column: str,
    accumulator: dict,
    median_store: dict | None = None,
) -> None:
    """
    Update sufficient statistics for one feature.

    Exact measurement arrays are retained only for laboratory
    features because their median is required in the final matrix.
    """

    required = [
        "_landmark_id",
        offset_column,
        value_column,
    ]

    temp = joined[required].copy()

    temp[value_column] = pd.to_numeric(
        temp[value_column],
        errors="coerce",
    )

    temp[offset_column] = pd.to_numeric(
        temp[offset_column],
        errors="coerce",
    )

    temp = temp.dropna(
        subset=[
            "_landmark_id",
            offset_column,
            value_column,
        ]
    )

    if temp.empty:
        return

    temp["_square"] = temp[value_column] ** 2

    grouped = temp.groupby(
        "_landmark_id",
        sort=False,
    ).agg(
        n=(value_column, "count"),
        total=(value_column, "sum"),
        sumsq=("_square", "sum"),
        minimum=(value_column, "min"),
        maximum=(value_column, "max"),
        latest=(offset_column, "max"),
    )

    feature_accumulator = accumulator[feature_name]

    for landmark_id, row in grouped.iterrows():

        landmark_id = int(landmark_id)

        new_state = [
            int(row["n"]),
            float(row["total"]),
            float(row["sumsq"]),
            float(row["minimum"]),
            float(row["maximum"]),
            float(row["latest"]),
        ]

        if landmark_id not in feature_accumulator:

            feature_accumulator[landmark_id] = new_state

        else:

            old_state = feature_accumulator[landmark_id]

            feature_accumulator[landmark_id] = [
                old_state[0] + new_state[0],
                old_state[1] + new_state[1],
                old_state[2] + new_state[2],
                min(old_state[3], new_state[3]),
                max(old_state[4], new_state[4]),
                max(old_state[5], new_state[5]),
            ]

    # Retain raw measurement arrays for exact laboratory medians.
    if median_store is not None:

        feature_values = median_store[feature_name]

        for landmark_id, group in temp.groupby(
            "_landmark_id",
            sort=False,
        ):

            feature_values[int(landmark_id)].append(
                group[value_column].to_numpy(
                    dtype="float64"
                )
            )


# ============================================================
# 3. VITAL SIGN PROCESSING
# ============================================================

def process_vital_table(
    filename: str,
    usecols: list[str],
    offset_column: str,
    feature_map: dict[str, str],
    landmark_index: pd.DataFrame,
    accumulator: dict,
) -> None:
    """
    Process a compressed eICU vital-sign table in chunks.

    Measurements are assigned to the preceding 24-hour window:

        [landmark_offset - 1440, landmark_offset)

    The observation must occur strictly before the landmark.
    """

    path = RAW / filename
    require_file(path)

    print(f"\nProcessing {filename}...")

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            compression="gzip",
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):

        chunk[offset_column] = pd.to_numeric(
            chunk[offset_column],
            errors="coerce",
        )

        chunk = chunk.dropna(
            subset=[
                "patientunitstayid",
                offset_column,
            ]
        )

        if chunk.empty:
            continue

        chunk = chunk.rename(
            columns={
                offset_column: "_measurement_offset"
            }
        )

        joined = chunk.merge(
            landmark_index,
            on="patientunitstayid",
            how="inner",
        )

        valid = (
            joined["_measurement_offset"].ge(
                joined["landmark_offset"] - LOOKBACK_MINUTES
            )
            & joined["_measurement_offset"].lt(
                joined["landmark_offset"]
            )
        )

        joined = joined.loc[valid]

        if joined.empty:
            continue

        for raw_column, feature_name in feature_map.items():

            update_feature(
                joined=joined,
                value_column=raw_column,
                feature_name=feature_name,
                offset_column="_measurement_offset",
                accumulator=accumulator,
            )

        if chunk_number % 5 == 0:
            print(
                f"  Processed {chunk_number} chunks"
            )


# ============================================================
# 4. LABORATORY PROCESSING
# ============================================================

def process_laboratory_table(
    landmark_index: pd.DataFrame,
    accumulator: dict,
    median_store: dict,
) -> dict:
    """
    Process eICU laboratory measurements in chunks.

    Clinical measurement time:
        labresultoffset

    Conservative prediction-time availability:
        max(labresultoffset, labresultrevisedoffset)

    A result is included only when:
        1. Its measurement occurred in the preceding 24 hours.
        2. Its availability timestamp is no later than the landmark.
        3. Its measurement system unit is accepted.
    """

    path = RAW / "lab.csv.gz"
    require_file(path)

    print("\nProcessing lab.csv.gz...")

    audit = {
        "rows_seen": 0,
        "rows_mapped": 0,
        "rows_unit_accepted": 0,
        "rows_unit_rejected": 0,
        "rows_unknown_or_unselected": 0,
    }

    usecols = [
        "patientunitstayid",
        "labname",
        "labresult",
        "labresultoffset",
        "labresultrevisedoffset",
        "labmeasurenamesystem",
    ]

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            path,
            compression="gzip",
            usecols=usecols,
            chunksize=CHUNK_SIZE,
            low_memory=False,
        ),
        start=1,
    ):

        audit["rows_seen"] += len(chunk)

        chunk["labresult"] = pd.to_numeric(
            chunk["labresult"],
            errors="coerce",
        )

        chunk["labresultoffset"] = pd.to_numeric(
            chunk["labresultoffset"],
            errors="coerce",
        )

        chunk["labresultrevisedoffset"] = pd.to_numeric(
            chunk["labresultrevisedoffset"],
            errors="coerce",
        )

        # The later timestamp is used as a conservative
        # approximation of prediction-time availability.
        chunk["_availability_offset"] = chunk[
            [
                "labresultoffset",
                "labresultrevisedoffset",
            ]
        ].max(axis=1)

        chunk["_lab_name"] = normalise_text(
            chunk["labname"]
        )

        chunk["_lab_unit"] = normalise_text(
            chunk["labmeasurenamesystem"]
        )

        chunk["_lab_feature"] = chunk[
            "_lab_name"
        ].map(LAB_NAME_MAP)

        mapped = chunk["_lab_feature"].notna()

        audit["rows_mapped"] += int(
            mapped.sum()
        )

        accepted_unit = pd.Series(
            False,
            index=chunk.index,
        )

        for feature_name, accepted_units in (
            LAB_ACCEPTED_UNITS.items()
        ):

            feature_mask = chunk[
                "_lab_feature"
            ].eq(feature_name)

            unit_mask = chunk[
                "_lab_unit"
            ].isin(accepted_units)

            accepted_unit |= (
                feature_mask & unit_mask
            )

        audit["rows_unit_accepted"] += int(
            accepted_unit.sum()
        )

        audit["rows_unit_rejected"] += int(
            (mapped & ~accepted_unit).sum()
        )

        audit["rows_unknown_or_unselected"] += int(
            (~mapped).sum()
        )

        chunk = chunk.loc[
            accepted_unit
        ].copy()

        chunk = chunk.dropna(
            subset=[
                "patientunitstayid",
                "labresult",
                "labresultoffset",
                "_availability_offset",
            ]
        )

        if chunk.empty:
            continue

        joined = chunk.merge(
            landmark_index,
            on="patientunitstayid",
            how="inner",
        )

        valid = (
            joined["labresultoffset"].ge(
                joined["landmark_offset"] - LOOKBACK_MINUTES
            )
            & joined["labresultoffset"].lt(
                joined["landmark_offset"]
            )
            & joined["_availability_offset"].le(
                joined["landmark_offset"]
            )
        )

        joined = joined.loc[valid]

        if joined.empty:
            continue

        # Each laboratory feature is processed once.
        for feature_name in LAB_FEATURES:

            subset = joined.loc[
                joined["_lab_feature"].eq(feature_name)
            ]

            if subset.empty:
                continue

            update_feature(
                joined=subset,
                value_column="labresult",
                feature_name=feature_name,
                offset_column="labresultoffset",
                accumulator=accumulator,
                median_store=median_store,
            )

        if chunk_number % 5 == 0:
            print(
                f"  Processed {chunk_number} chunks"
            )

    return audit


# ============================================================
# 5. AGGREGATION OF MEASUREMENTS
# ============================================================

def build_feature_summary(
    accumulator: dict,
    landmark_offsets: dict,
    median_store: dict | None = None,
    use_median: bool = False,
) -> pd.DataFrame:
    """
    Convert accumulated measurements into landmark-level features.

    Vital signs:
        mean, standard deviation, minimum, maximum,
        count and recency.

    Laboratory features:
        median, minimum, maximum, count and recency.
    """

    output = {}

    for feature_name, landmark_values in accumulator.items():

        for landmark_id, state in landmark_values.items():

            (
                n,
                total,
                sumsq,
                minimum,
                maximum,
                latest,
            ) = state

            mean = total / n

            if n > 1:

                variance = (
                    sumsq - (total * total / n)
                ) / (n - 1)

                sd = float(
                    np.sqrt(max(variance, 0.0))
                )

            else:
                sd = np.nan

            row = output.setdefault(
                int(landmark_id),
                {},
            )

            if use_median:

                if median_store is None:
                    raise ValueError(
                        "median_store is required "
                        "when use_median=True."
                    )

                arrays = median_store[
                    feature_name
                ][landmark_id]

                median = float(
                    np.median(
                        np.concatenate(arrays)
                    )
                )

                row[
                    f"{feature_name}_median"
                ] = median

            else:

                row[
                    f"{feature_name}_mean"
                ] = mean

                row[
                    f"{feature_name}_sd"
                ] = sd

            row[
                f"{feature_name}_min"
            ] = minimum

            row[
                f"{feature_name}_max"
            ] = maximum

            row[
                f"{feature_name}_count"
            ] = n

            row[
                f"{feature_name}_recency_minutes"
            ] = (
                landmark_offsets[int(landmark_id)]
                - latest
            )

    if not output:

        return pd.DataFrame(
            index=pd.Index(
                [],
                name="_landmark_id",
            )
        )

    return (
        pd.DataFrame
        .from_dict(output, orient="index")
        .rename_axis("_landmark_id")
    )


def merge_feature_summary(
    matrix: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge one feature summary using a validated one-to-one join.
    """

    if features.empty:
        return matrix

    if features.index.has_duplicates:
        raise ValueError(
            "Feature summary contains duplicate landmark IDs."
        )

    return matrix.merge(
        features,
        left_on="_landmark_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )


# ============================================================
# 6. FEATURE COLUMN COMPLETION AND MISSINGNESS
# ============================================================

def ensure_measurement_feature_columns(
    matrix: pd.DataFrame,
    feature_name: str,
    statistics: list[str],
) -> pd.DataFrame:
    """
    Ensure a feature has a complete and consistent schema.

    Missing summary statistics remain NaN.
    Missing measurement counts are set to zero.
    Missingness is derived from the actual measurement count.
    """

    for statistic in statistics:

        column = f"{feature_name}_{statistic}"

        if column not in matrix.columns:
            matrix[column] = np.nan

    count_column = f"{feature_name}_count"

    matrix[count_column] = (
        pd.to_numeric(
            matrix[count_column],
            errors="coerce",
        )
        .fillna(0)
        .astype("int64")
    )

    matrix[
        f"{feature_name}_missing"
    ] = (
        matrix[count_column]
        .eq(0)
        .astype("int8")
    )

    return matrix


# ============================================================
# 7. STATIC COHORT FEATURES
# ============================================================

def build_static_features(
    landmarks: pd.DataFrame,
    adult: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach static characteristics from the validated adult cohort.
    """

    static_columns = [
        "patientunitstayid",
        "age_category",
        "gender",
        "unitstaytype",
    ]

    missing = [
        column
        for column in static_columns
        if column not in adult.columns
    ]

    if missing:
        raise ValueError(
            f"Missing adult cohort columns: {missing}"
        )

    adult_static = adult[
        static_columns
    ].copy()

    # Identical duplicate rows can be collapsed.
    # Conflicting rows for the same stay are rejected.
    conflicts = (
        adult_static
        .groupby(
            "patientunitstayid",
            dropna=False,
        )[static_columns[1:]]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )

    if conflicts.any():
        raise ValueError(
            "Conflicting static cohort records found "
            "for one or more ICU stays."
        )

    adult_static = adult_static.drop_duplicates(
        "patientunitstayid"
    )

    matrix = landmarks.merge(
        adult_static,
        on="patientunitstayid",
        how="left",
        validate="many_to_one",
        suffixes=("", "_cohort"),
    )

    return matrix


# ============================================================
# 8. TEMPERATURE FEATURES
# ============================================================

def attach_temperature_features(
    matrix: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach the separately validated temperature landmark summary.

    Temperature harmonisation and timestamp filtering are performed
    by the dedicated temperature audit pipeline.
    """

    require_file(TEMPERATURE_FILE)

    print(
        "\nJoining validated temperature features..."
    )

    temperature = pd.read_csv(
        TEMPERATURE_FILE,
        low_memory=False,
    )

    temperature_keys = [
        "patientunitstayid",
        "landmark_offset",
    ]

    if temperature.duplicated(
        temperature_keys
    ).any():
        raise ValueError(
            "Duplicate keys in temperature landmark summary."
        )

    temperature_columns = [
        "patientunitstayid",
        "landmark_offset",
        "temperature_mean",
        "temperature_min",
        "temperature_max",
        "temperature_sd",
        "temperature_count",
        "temperature_recency_minutes",
        "temperature_converted_count",
        "temperature_conversion_fraction",
    ]

    missing = [
        column
        for column in temperature_columns
        if column not in temperature.columns
    ]

    if missing:
        raise ValueError(
            "Missing temperature summary columns: "
            f"{missing}"
        )

    temperature = temperature[
        temperature_columns
    ].copy()

    matrix = matrix.merge(
        temperature,
        on=temperature_keys,
        how="left",
        validate="one_to_one",
    )

    matrix["temperature_count"] = (
        pd.to_numeric(
            matrix["temperature_count"],
            errors="coerce",
        )
        .fillna(0)
        .astype("int64")
    )

    matrix["temperature_converted_count"] = (
        pd.to_numeric(
            matrix["temperature_converted_count"],
            errors="coerce",
        )
        .fillna(0)
        .astype("int64")
    )

    matrix["temperature_missing"] = (
        matrix["temperature_count"]
        .eq(0)
        .astype("int8")
    )

    return matrix


# ============================================================
# 9. EXPECTED PREDICTOR SCHEMA
# ============================================================

def expected_predictor_columns() -> list[str]:
    """
    Define the complete initial predictor schema.

    This list is independent of whether a feature happens to have
    observations in the current dataset.
    """

    predictors = list(STATIC_PREDICTORS)

    # Vital signs: 7 predictors per feature.
    for feature in VITAL_FEATURES:

        predictors.extend([
            f"{feature}_mean",
            f"{feature}_sd",
            f"{feature}_min",
            f"{feature}_max",
            f"{feature}_count",
            f"{feature}_recency_minutes",
            f"{feature}_missing",
        ])

    # Laboratory features: 6 predictors per feature.
    for feature in LAB_FEATURES:

        predictors.extend([
            f"{feature}_median",
            f"{feature}_min",
            f"{feature}_max",
            f"{feature}_count",
            f"{feature}_recency_minutes",
            f"{feature}_missing",
        ])

    # Temperature: 9 predictors.
    predictors.extend([
        "temperature_mean",
        "temperature_min",
        "temperature_max",
        "temperature_sd",
        "temperature_count",
        "temperature_recency_minutes",
        "temperature_converted_count",
        "temperature_conversion_fraction",
        "temperature_missing",
    ])

    return predictors


# ============================================================
# 10. MATRIX VALIDATION
# ============================================================

def validate_feature_matrix(
    matrix: pd.DataFrame,
    landmarks: pd.DataFrame,
    predictor_columns: list[str],
) -> None:
    """
    Validate matrix integrity, feature completeness and leakage.
    """

    print(
        "\nRunning feature matrix integrity checks..."
    )

    if len(matrix) != len(landmarks):
        raise ValueError(
            "Feature construction changed the landmark row count."
        )

    if matrix.duplicated(
        [
            "patientunitstayid",
            "landmark_offset",
        ]
    ).any():
        raise ValueError(
            "Duplicate stay-landmark keys detected."
        )

    if matrix["_landmark_id"].duplicated().any():
        raise ValueError(
            "Duplicate internal landmark IDs detected."
        )

    # Every declared predictor must exist.
    missing_predictors = [
        column
        for column in predictor_columns
        if column not in matrix.columns
    ]

    if missing_predictors:
        raise ValueError(
            "Predictor columns missing from matrix: "
            f"{missing_predictors}"
        )

    # No predictor may contain an identifier or outcome.
    forbidden = set(
        OUTCOME_COLUMNS
        + IDENTIFIER_COLUMNS
        + ["_landmark_id"]
    )

    leakage = forbidden.intersection(
        predictor_columns
    )

    if leakage:
        raise ValueError(
            "Outcome or identifier leakage detected: "
            f"{sorted(leakage)}"
        )

    # No duplicate merge artefacts.
    suffix_columns = [
        column
        for column in matrix.columns
        if column.endswith("_x")
        or column.endswith("_y")
    ]

    if suffix_columns:
        raise ValueError(
            "Duplicate merge artefacts detected: "
            f"{suffix_columns[:20]}"
        )

    # Check vital and laboratory counts.
    count_columns = [
        column
        for column in matrix.columns
        if column.endswith("_count")
    ]

    for column in count_columns:

        values = pd.to_numeric(
            matrix[column],
            errors="coerce",
        )

        if values.isna().any():
            raise ValueError(
                f"Missing values in count column: {column}"
            )

        if values.lt(0).any():
            raise ValueError(
                f"Negative counts in {column}"
            )

    # Recency must be non-negative.
    recency_columns = [
        column
        for column in matrix.columns
        if column.endswith("_recency_minutes")
    ]

    for column in recency_columns:

        values = pd.to_numeric(
            matrix[column],
            errors="coerce",
        )

        if values.dropna().lt(0).any():
            raise ValueError(
                f"Negative recency values in {column}"
            )

    # Missingness indicators must agree with counts.
    measurement_features = (
        VITAL_FEATURES + LAB_FEATURES
    )

    for feature in measurement_features:

        count_column = f"{feature}_count"
        missing_column = f"{feature}_missing"

        expected_missing = (
            matrix[count_column].eq(0).astype("int8")
        )

        if not matrix[
            missing_column
        ].equals(expected_missing):
            raise ValueError(
                "Missingness indicator inconsistent with "
                f"measurement count: {feature}"
            )

    # Temperature missingness must also agree with its count.
    expected_temperature_missing = (
        matrix["temperature_count"]
        .eq(0)
        .astype("int8")
    )

    if not matrix[
        "temperature_missing"
    ].equals(expected_temperature_missing):
        raise ValueError(
            "Temperature missingness indicator is inconsistent."
        )

    # Laboratory median must be present exactly when count > 0.
    for feature in LAB_FEATURES:

        count_column = f"{feature}_count"
        median_column = f"{feature}_median"

        observed = matrix[count_column].gt(0)

        if matrix.loc[
            observed,
            median_column,
        ].isna().any():

            raise ValueError(
                f"Missing laboratory medians for observed "
                f"feature: {feature}"
            )

        if matrix.loc[
            ~observed,
            median_column,
        ].notna().any():

            raise ValueError(
                f"Unexpected laboratory medians for unobserved "
                f"feature: {feature}"
            )

    # Composite labels must agree with the status field.
    if "composite_status" not in matrix.columns:
        raise ValueError(
            "Composite outcome status is missing."
        )

    if "composite_label" not in matrix.columns:
        raise ValueError(
            "Composite outcome label is missing."
        )

    expected_binary = matrix[
        "composite_status"
    ].isin(["positive", "negative"])

    if matrix.loc[
        expected_binary,
        "composite_label",
    ].isna().any():

        raise ValueError(
            "Binary outcome labels are missing for eligible rows."
        )

    if matrix.loc[
        ~expected_binary,
        "composite_label",
    ].notna().any():

        raise ValueError(
            "Non-binary outcome rows contain composite labels."
        )

    print("PASS: landmark row count preserved.")
    print("PASS: stay-landmark keys are unique.")
    print("PASS: predictor schema is complete.")
    print("PASS: no identifier or outcome leakage.")
    print("PASS: no duplicate merge artefacts.")
    print("PASS: count and recency checks.")
    print("PASS: missingness indicators are consistent.")
    print("PASS: laboratory median consistency.")
    print("PASS: composite outcome consistency.")


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main() -> None:

    print("=" * 65)
    print("UNIHEALTH LANDMARK FEATURE MATRIX BUILDER")
    print("=" * 65)

    # --------------------------------------------------------
    # 11.1 Required files
    # --------------------------------------------------------

    for path in [
        LANDMARK_FILE,
        COHORT_FILE,
        TEMPERATURE_FILE,
    ]:
        require_file(path)

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 11.2 Load landmarks and adult cohort
    # --------------------------------------------------------

    print("\nLoading validated landmarks and adult cohort...")

    landmarks = pd.read_csv(
        LANDMARK_FILE,
        low_memory=False,
    )

    adult = pd.read_csv(
        COHORT_FILE,
        low_memory=False,
    )

    required_landmark_columns = [
        "patientunitstayid",
        "uniquepid",
        "hospitalid",
        "unittype",
        "landmark_offset",
        "composite_status",
        "composite_label",
    ]

    missing = [
        column
        for column in required_landmark_columns
        if column not in landmarks.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required landmark columns: {missing}"
        )

    landmarks["landmark_offset"] = pd.to_numeric(
        landmarks["landmark_offset"],
        errors="raise",
    )

    if landmarks[
        "patientunitstayid"
    ].isna().any():

        raise ValueError(
            "Missing ICU stay identifiers in landmarks."
        )

    if landmarks[
        "uniquepid"
    ].isna().any():

        raise ValueError(
            "Missing patient identifiers in landmarks."
        )

    if landmarks.duplicated(
        [
            "patientunitstayid",
            "landmark_offset",
        ]
    ).any():

        raise ValueError(
            "Duplicate stay-landmark keys in source outcomes."
        )

    # Stable internal index for feature aggregation.
    landmarks = landmarks.reset_index(drop=True)

    landmarks["_landmark_id"] = np.arange(
        len(landmarks),
        dtype="int64",
    )

    landmark_index = landmarks[
        [
            "_landmark_id",
            "patientunitstayid",
            "landmark_offset",
        ]
    ].copy()

    landmark_offsets = (
        landmarks
        .set_index("_landmark_id")[
            "landmark_offset"
        ]
        .to_dict()
    )

    # --------------------------------------------------------
    # 11.3 Attach static cohort features
    # --------------------------------------------------------

    print("\nAttaching static cohort features...")

    matrix = build_static_features(
        landmarks=landmarks,
        adult=adult,
    )

    # Verify that all static predictors are available.
    missing_static_predictors = [
        column
        for column in STATIC_PREDICTORS
        if column not in matrix.columns
    ]

    if missing_static_predictors:
        raise ValueError(
            "Static predictors missing from matrix: "
            f"{missing_static_predictors}"
        )

    # --------------------------------------------------------
    # 11.4 Attach temperature features
    # --------------------------------------------------------

    matrix = attach_temperature_features(
        matrix
    )

    # --------------------------------------------------------
    # 11.5 Initialise measurement accumulators
    # --------------------------------------------------------

    accumulator = initialise_accumulator()

    median_store = defaultdict(
        lambda: defaultdict(list)
    )

    # --------------------------------------------------------
    # 11.6 Process periodic vital signs
    # --------------------------------------------------------

    process_vital_table(
        filename="vitalPeriodic.csv.gz",
        usecols=[
            "patientunitstayid",
            "observationoffset",
            "heartrate",
            "sao2",
            "respiration",
        ],
        offset_column="observationoffset",
        feature_map=VITAL_PERIODIC,
        landmark_index=landmark_index,
        accumulator=accumulator,
    )

    # --------------------------------------------------------
    # 11.7 Process aperiodic vital signs
    # --------------------------------------------------------

    process_vital_table(
        filename="vitalAperiodic.csv.gz",
        usecols=[
            "patientunitstayid",
            "observationoffset",
            "noninvasivesystolic",
            "noninvasivediastolic",
            "noninvasivemean",
        ],
        offset_column="observationoffset",
        feature_map=VITAL_APERIODIC,
        landmark_index=landmark_index,
        accumulator=accumulator,
    )

    # --------------------------------------------------------
    # 11.8 Process laboratory measurements
    # --------------------------------------------------------

    lab_audit = process_laboratory_table(
        landmark_index=landmark_index,
        accumulator=accumulator,
        median_store=median_store,
    )

    # --------------------------------------------------------
    # 11.9 Aggregate vital signs ONLY
    # --------------------------------------------------------

    print("\nAggregating vital sign features...")

    vital_accumulator = {
        feature: accumulator[feature]
        for feature in VITAL_FEATURES
    }

    vital_features = build_feature_summary(
        accumulator=vital_accumulator,
        landmark_offsets=landmark_offsets,
        use_median=False,
    )

    matrix = merge_feature_summary(
        matrix=matrix,
        features=vital_features,
    )

    # --------------------------------------------------------
    # 11.10 Aggregate laboratory features ONLY
    # --------------------------------------------------------

    print("\nAggregating laboratory features...")

    lab_accumulator = {
        feature: accumulator[feature]
        for feature in LAB_FEATURES
    }

    lab_features = build_feature_summary(
        accumulator=lab_accumulator,
        landmark_offsets=landmark_offsets,
        median_store=median_store,
        use_median=True,
    )

    matrix = merge_feature_summary(
        matrix=matrix,
        features=lab_features,
    )

    # --------------------------------------------------------
    # 11.11 Complete vital feature schemas
    # --------------------------------------------------------

    print("\nCompleting vital sign feature schemas...")

    vital_statistics = [
        "mean",
        "sd",
        "min",
        "max",
        "count",
        "recency_minutes",
    ]

    for feature in VITAL_FEATURES:

        matrix = ensure_measurement_feature_columns(
            matrix=matrix,
            feature_name=feature,
            statistics=vital_statistics,
        )

    # --------------------------------------------------------
    # 11.12 Complete laboratory feature schemas
    # --------------------------------------------------------

    print("\nCompleting laboratory feature schemas...")

    laboratory_statistics = [
        "median",
        "min",
        "max",
        "count",
        "recency_minutes",
    ]

    for feature in LAB_FEATURES:

        matrix = ensure_measurement_feature_columns(
            matrix=matrix,
            feature_name=feature,
            statistics=laboratory_statistics,
        )

    # --------------------------------------------------------
    # 11.13 Construct predictor manifest
    # --------------------------------------------------------

    predictor_columns = expected_predictor_columns()

    # Ensure the temperature predictor schema is complete.
    temperature_predictors = [
        "temperature_mean",
        "temperature_min",
        "temperature_max",
        "temperature_sd",
        "temperature_count",
        "temperature_recency_minutes",
        "temperature_converted_count",
        "temperature_conversion_fraction",
        "temperature_missing",
    ]

    for column in temperature_predictors:

        if column not in matrix.columns:
            matrix[column] = np.nan

    # --------------------------------------------------------
    # 11.14 Validate the matrix
    # --------------------------------------------------------

    validate_feature_matrix(
        matrix=matrix,
        landmarks=landmarks,
        predictor_columns=predictor_columns,
    )

    # --------------------------------------------------------
    # 11.15 Remove internal index and save
    # --------------------------------------------------------

    matrix = matrix.drop(
        columns=["_landmark_id"]
    )

    matrix.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------------
    # 11.16 Build manifest
    # --------------------------------------------------------

    manifest = {
        "project": "UniHealth",
        "schema_version": "2.0",
        "lookback_minutes": LOOKBACK_MINUTES,
        "landmark_rows": int(len(matrix)),
        "unique_icu_stays": int(
            matrix["patientunitstayid"].nunique()
        ),
        "unique_patients": int(
            matrix["uniquepid"].nunique()
        ),
        "predictor_columns": predictor_columns,
        "predictor_count": len(predictor_columns),
        "outcome_columns": [
            column
            for column in OUTCOME_COLUMNS
            if column in matrix.columns
        ],
        "identifier_columns": [
            column
            for column in IDENTIFIER_COLUMNS
            if column in matrix.columns
        ],
        "hospitalid_used_as_predictor": False,
        "vital_features": VITAL_FEATURES,
        "laboratory_features": LAB_FEATURES,
        "temperature_source": TEMPERATURE_FILE.name,
        "laboratory_audit": lab_audit,
        "feature_schema": {
            "static": STATIC_PREDICTORS,
            "vital_statistics": [
                "mean",
                "sd",
                "min",
                "max",
                "count",
                "recency_minutes",
                "missing",
            ],
            "laboratory_statistics": [
                "median",
                "min",
                "max",
                "count",
                "recency_minutes",
                "missing",
            ],
            "temperature": temperature_predictors,
        },
        "notes": [
            (
                "Vital signs use observation time and a strict "
                "preceding 24-hour lookback."
            ),
            (
                "Laboratory lookback uses labresultoffset."
            ),
            (
                "Laboratory prediction-time availability uses "
                "the later of result and revision offsets."
            ),
            (
                "Laboratory features are aggregated once per "
                "feature using median, minimum, maximum, count "
                "and recency."
            ),
            (
                "Laboratory units are restricted to the accepted "
                "measurement-system units."
            ),
            (
                "Laboratory values are not automatically "
                "winsorised or deleted."
            ),
            (
                "Temperature uses the separately validated "
                "harmonisation and landmark audit."
            ),
            (
                "Censored, competing-death and not-at-risk "
                "landmark rows are retained."
            ),
            (
                "Outcome and identifier columns must not be "
                "used as predictors."
            ),
            (
                "Patient-grouped splitting is required before "
                "model training."
            ),
            (
                "Repeated landmark windows are not independent "
                "observations."
            ),
        ],
    }

    MANIFEST_FILE.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 11.17 Final build summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("LANDMARK FEATURE MATRIX BUILD COMPLETE")
    print("=" * 65)

    print(f"Rows: {len(matrix):,}")
    print(f"Columns: {len(matrix.columns):,}")

    print(
        "Unique ICU stays:",
        f"{matrix['patientunitstayid'].nunique():,}",
    )

    print(
        "Unique patients:",
        f"{matrix['uniquepid'].nunique():,}",
    )

    print(
        "Predictor columns:",
        f"{len(predictor_columns):,}",
    )

    print("\nComposite outcome status:")
    print(
        matrix["composite_status"]
        .value_counts(dropna=False)
    )

    print("\nComposite outcome labels:")
    print(
        matrix["composite_label"]
        .value_counts(dropna=False)
    )

    print("\nTemperature coverage:")

    temperature_observed = (
        matrix["temperature_missing"].eq(0).sum()
    )

    print(
        f"{temperature_observed:,}/"
        f"{len(matrix):,} windows"
    )

    print("\nLaboratory source audit:")

    for key, value in lab_audit.items():
        print(f"  {key}: {value:,}")

    print("\nLaboratory feature coverage:")

    for feature in LAB_FEATURES:

        count = matrix[
            f"{feature}_count"
        ].gt(0).sum()

        print(
            f"  {feature}: "
            f"{count:,}/{len(matrix):,} windows"
        )

    print("\nSaved files:")
    print(OUTPUT_FILE)
    print(MANIFEST_FILE)

    print("\nFeature matrix construction finished successfully.")


if __name__ == "__main__":
    main()
