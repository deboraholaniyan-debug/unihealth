
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

INPUT_PATH = DATA_DIR / "category_baseline_6h_oof_predictions.csv"
OUTPUT_PATH = DATA_DIR / "category_baseline_6h_bootstrap_ci.csv"

N_BOOTSTRAPS = 2000
RANDOM_STATE = 42
CONFIDENCE_LEVEL = 0.95

OUTCOMES = [
    "invasive_ventilation",
    "vasopressor",
]

EXPERIMENTS = [
    "logistic_unweighted",
    "dummy_prevalence",
]


def calculate_metrics(data):
    y_true = data["y_true"].to_numpy()
    probabilities = data["y_probability"].to_numpy()

    if len(np.unique(y_true)) < 2:
        return None

    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


def patient_cluster_bootstrap(data, rng):

    # Keep every prediction window belonging to each patient together.
    patient_groups = {
        patient: group.index.to_numpy()
        for patient, group in data.groupby("uniquepid")
    }

    patients = np.array(list(patient_groups.keys()))
    n_patients = len(patients)

    point_estimates = calculate_metrics(data)

    if point_estimates is None:
        raise ValueError("Original predictions contain only one class.")

    bootstrap_results = []

    for iteration in range(N_BOOTSTRAPS):

        sampled_patients = rng.choice(
            patients,
            size=n_patients,
            replace=True,
        )

        sampled_indices = np.concatenate([
            patient_groups[patient]
            for patient in sampled_patients
        ])

        bootstrap_sample = data.loc[sampled_indices]

        result = calculate_metrics(bootstrap_sample)

        if result is not None:
            bootstrap_results.append(result)

    bootstrap_df = pd.DataFrame(bootstrap_results)

    if bootstrap_df.empty:
        raise ValueError("No valid bootstrap samples were generated.")

    alpha = 1 - CONFIDENCE_LEVEL

    output = {
        "n_patients": n_patients,
        "n_rows": len(data),
        "n_positive_patients": data.loc[
            data["y_true"] == 1, "uniquepid"
        ].nunique(),
        "n_positive_windows": int(data["y_true"].sum()),
        "valid_bootstrap_samples": len(bootstrap_df),
    }

    for metric in ["roc_auc", "average_precision"]:

        output[f"{metric}_estimate"] = point_estimates[metric]

        output[f"{metric}_ci_lower"] = float(
            bootstrap_df[metric].quantile(alpha / 2)
        )

        output[f"{metric}_ci_upper"] = float(
            bootstrap_df[metric].quantile(1 - alpha / 2)
        )

    return output


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "outcome",
        "experiment",
        "uniquepid",
        "y_true",
        "y_probability",
    ]

    missing = [
        col for col in required_columns if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["y_true"] = pd.to_numeric(
        df["y_true"], errors="coerce"
    )

    df["y_probability"] = pd.to_numeric(
        df["y_probability"], errors="coerce"
    )

    df = df.dropna(subset=required_columns).copy()

    rng = np.random.default_rng(RANDOM_STATE)

    results = []

    for outcome in OUTCOMES:

        for experiment in EXPERIMENTS:

            subset = df[
                (df["outcome"] == outcome)
                & (df["experiment"] == experiment)
            ].copy()

            if subset.empty:
                raise ValueError(
                    f"No predictions found for {outcome}, {experiment}"
                )

            print("\n" + "=" * 70)
            print(f"{outcome.upper()} | {experiment}")
            print("=" * 70)

            result = patient_cluster_bootstrap(subset, rng)

            result["outcome"] = outcome
            result["experiment"] = experiment
            result["confidence_level"] = CONFIDENCE_LEVEL
            result["bootstrap_repetitions"] = N_BOOTSTRAPS

            results.append(result)

            print(
                f"Patients: {result['n_patients']:,} | "
                f"Positive patients: {result['n_positive_patients']:,}"
            )

            print(
                f"ROC-AUC: {result['roc_auc_estimate']:.4f} "
                f"({result['roc_auc_ci_lower']:.4f}–"
                f"{result['roc_auc_ci_upper']:.4f})"
            )

            print(
                f"Average precision: "
                f"{result['average_precision_estimate']:.4f} "
                f"({result['average_precision_ci_lower']:.4f}–"
                f"{result['average_precision_ci_upper']:.4f})"
            )

            print(
                "Valid bootstrap samples:",
                result["valid_bootstrap_samples"],
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 70)
    print("BOOTSTRAP SUMMARY")
    print("=" * 70)

    print(results_df[
        [
            "outcome",
            "experiment",
            "roc_auc_estimate",
            "roc_auc_ci_lower",
            "roc_auc_ci_upper",
            "average_precision_estimate",
            "average_precision_ci_lower",
            "average_precision_ci_upper",
        ]
    ].to_string(index=False))

    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
