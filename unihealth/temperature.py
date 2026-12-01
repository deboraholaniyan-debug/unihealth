import numpy as np
import pandas as pd


def harmonise_temperature(raw_values):
    """
    Harmonise eICU nursing temperature observations.

    Preserve raw values and harmonised candidate values.
    Only values between 30 and 42 degrees Celsius are eligible
    for primary modelling features.
    """

    raw = pd.to_numeric(raw_values, errors="coerce")

    temperature_c = pd.Series(
        np.nan, index=raw.index, dtype="float64"
    )

    quality_flag = pd.Series(
        "missing", index=raw.index, dtype="string"
    )

    unit_converted = pd.Series(
        False, index=raw.index, dtype="bool"
    )

    # Plausible Celsius-like observations
    celsius_mask = raw.between(30, 45, inclusive="both")

    # Conservative Fahrenheit-like range
    fahrenheit_mask = raw.between(86, 110, inclusive="both")

    # Values requiring exclusion or further review
    low_mask = raw.lt(30)
    ambiguous_mask = raw.gt(45) & raw.lt(86)
    extreme_mask = raw.gt(110)

    # Retain Celsius observations as harmonised candidates
    temperature_c.loc[celsius_mask] = raw.loc[celsius_mask]
    quality_flag.loc[celsius_mask] = "valid_celsius"

    # Convert Fahrenheit-like observations
    temperature_c.loc[fahrenheit_mask] = (
        raw.loc[fahrenheit_mask] - 32
    ) / 1.8

    unit_converted.loc[fahrenheit_mask] = True
    quality_flag.loc[fahrenheit_mask] = "converted_from_fahrenheit"

    # Assign quality flags
    quality_flag.loc[low_mask] = "excluded_below_30"
    quality_flag.loc[ambiguous_mask] = "ambiguous_unit"
    quality_flag.loc[extreme_mask] = "excluded_above_110"

    # Flag candidate values outside the primary modelling range
    extreme_candidate = (
        temperature_c.notna() & temperature_c.gt(42)
    )

    quality_flag.loc[extreme_candidate] = "extreme_requires_review"

    # Primary modelling eligibility: 30–42 degrees Celsius
    primary_eligible = temperature_c.between(
        30, 42, inclusive="both"
    )

    temperature_c_primary = temperature_c.where(primary_eligible)

    return pd.DataFrame({
        "temperature_raw": raw,
        "temperature_c": temperature_c,
        "temperature_c_primary": temperature_c_primary,
        "temperature_unit_converted": unit_converted,
        "temperature_primary_eligible": primary_eligible,
        "temperature_quality_flag": quality_flag,
    })
