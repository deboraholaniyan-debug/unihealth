
def classify_treatment(description):
    """
    Classify eICU treatment descriptions.

    Returns:
        (category, indication, decision)

    decision:
        primary   = eligible for primary outcome
        ambiguous = sensitivity analysis only
        exclude   = not eligible for primary outcome
    """

    s = (description or "").strip().lower()

    if not s:
        return None, "unknown", "exclude"

    # ------------------------------------------
    # 1. Explicit exclusions
    # ------------------------------------------

    if "insertion of venous catheter" in s:
        return None, "vascular_access", "exclude"

    if "arteriovenous shunt" in s:
        return None, "vascular_access", "exclude"

    # ------------------------------------------
    # 2. Renal replacement therapy
    # ------------------------------------------

    # Chronic dialysis is excluded from the primary
    # acute RRT endpoint but retained for sensitivity analysis.
    if "chronic renal failure" in s:
        return "rrt", "chronic_renal_disease", "exclude"

    # Explicit continuous renal replacement descriptions.
    if any(term in s for term in [
        "c v v h",
        "cvvh",
        "cvvhd",
        "crrt",
    ]):
        return "rrt", "acute_or_continuous_rrt", "primary"

    # Explicit acute renal failure dialysis.
    if "hemodialysis" in s and "acute renal failure" in s:
        return "rrt", "acute_or_continuous_rrt", "primary"

    # Emergency dialysis, not any unrelated emergency procedure.
    if "hemodialysis" in s and "emergent" in s:
        return "rrt", "acute_or_continuous_rrt", "primary"

    # Hyperkalemia-related dialysis remains ambiguous.
    if "dialysis" in s and "hyperkalemia" in s:
        return "rrt", "unspecified_dialysis", "ambiguous"

    # Generic dialysis descriptions remain ambiguous.
    if any(term in s for term in [
        "dialysis",
        "hemodialysis",
        "renal replacement",
    ]):
        return "rrt", "unspecified_dialysis", "ambiguous"

    # ------------------------------------------
    # 3. Vasopressor support
    # ------------------------------------------

    if "vasopressor" in s:

        if "cerebral perfusion pressure" in s:
            indication = "cerebral_perfusion"

        elif "surgery|cardiac therapies" in s:
            indication = "surgical_cardiac"

        elif "cardiovascular|shock" in s:
            indication = "cardiovascular_shock"

        else:
            indication = "unspecified"

        return "vasopressor", indication, "primary"

    # ------------------------------------------
    # 4. Invasive mechanical ventilation
    # ------------------------------------------

    if "mechanical ventilation" in s:

        if any(term in s for term in [
            "non-invasive",
            "noninvasive",
            "face mask",
        ]):
            return None, "non_invasive_ventilation", "exclude"

        return (
            "invasive_ventilation",
            "mechanical_ventilation",
            "primary",
        )

    return None, "unclassified", "exclude"
