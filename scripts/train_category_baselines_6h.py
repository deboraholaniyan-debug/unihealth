
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

MATRIX_PATH = DATA_DIR / "landmark_feature_matrix.csv"
MANIFEST_PATH = DATA_DIR / "feature_matrix_manifest.json"

OUTPUT_METRICS = DATA_DIR / "hospital_holdout_6h_metrics.csv"
OUTPUT_PREDICTIONS = DATA_DIR / "hospital_holdout_6h_oof_predictions.csv"
OUTPUT_SUMMARY = DATA_DIR / "hospital_holdout_6h_summary.json"
OUTPUT_BOOTSTRAP = DATA_DIR / "hospital_holdout_6h_bootstrap_ci.csv"

CATEGORY = "invasive_ventilation"

MINIMUM_LEAD_TIME = 360
N_SPLITS = 5
RANDOM_STATE = 42

BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 42


def load_predictors():
    df = pd.read_csv(MATRIX_PATH, low_memory=False)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    predictors = manifest["predictor_columns"]

    missing = [c for c in predictors if c not in df.columns]

    if missing:
        raise ValueError(f"Missing predictors: {missing}")

    X_all = df[predictors].copy()

    categorical = X_all.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical = [
        c for c in X_all.columns if c not in categorical
    ]

    for col in numerical:
        X_all[col] = pd.to_numeric(
            X_all[col], errors="coerce"
        )

    return df, X_all, numerical, categorical


def make_preprocessor(numerical, categorical):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numerical),
        ("categorical", categorical_pipeline, categorical),
    ])


def calculate_metrics(y_true, probabilities):
    return {
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "brier_score": float(
            brier_score_loss(y_true, probabilities)
        ),
    }


def build_hospital_groups(eligible):
    """
    Merge hospitals connected by patients appearing in
    multiple hospitals.

    All hospitals in a connected component receive the
    same group identifier.
    """

    parent = {
        hospital: hospital
        for hospital in eligible["hospitalid"].unique()
    }

    def find(hospital):
        if parent[hospital] != hospital:
            parent[hospital] = find(parent[hospital])
        return parent[hospital]

    def union(hospital_a, hospital_b):
        root_a = find(hospital_a)
        root_b = find(hospital_b)

        if root_a != root_b:
            parent[root_b] = root_a

    for _, patient_group in eligible.groupby("uniquepid"):
        hospitals = patient_group["hospitalid"].unique()

        if len(hospitals) > 1:
            first_hospital = hospitals[0]

            for hospital in hospitals[1:]:
                union(first_hospital, hospital)

    hospital_groups = {
        hospital: find(hospital)
        for hospital in eligible["hospitalid"].unique()
    }

    return eligible["hospitalid"].map(hospital_groups)


def audit_fold_separation(train, test):
    train_hospitals = set(train["hospitalid"])
    test_hospitals = set(test["hospitalid"])

    train_patients = set(train["uniquepid"])
    test_patients = set(test["uniquepid"])

    hospital_overlap = train_hospitals.intersection(
        test_hospitals
    )

    patient_overlap = train_patients.intersection(
        test_patients
    )

    if hospital_overlap:
        raise ValueError(
            f"Hospital leakage detected: {sorted(hospital_overlap)}"
        )

    if patient_overlap:
        raise ValueError(
            f"Patient leakage detected: {sorted(patient_overlap)}"
        )

    return (
        len(train_hospitals),
        len(test_hospitals),
        len(train_patients),
        len(test_patients),
    )


def patient_cluster_bootstrap(
    predictions,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=BOOTSTRAP_SEED,
):
    """
    Resample unique patients with replacement.

    All prediction windows belonging to a sampled patient
    are retained together.

    Confidence intervals are conditional on the existing
    out-of-fold predictions; model fitting is not repeated.
    """

    rng = np.random.default_rng(seed)

    predictions = predictions.reset_index(drop=True)

    patient_indices = {
        patient: indices
        for patient, indices in predictions.groupby(
            "uniquepid"
        ).indices.items()
    }

    patients = np.array(list(patient_indices.keys()))

    bootstrap_results = []

    for iteration in range(iterations):
        sampled_patients = rng.choice(
            patients,
            size=len(patients),
            replace=True,
        )

        sampled_indices = np.concatenate([
            patient_indices[patient]
            for patient in sampled_patients
        ])

        sample = predictions.iloc[sampled_indices]

        y_true = sample["y_true"].to_numpy()
        probabilities = sample["y_probability"].to_numpy()

        # ROC-AUC is undefined if a replicate contains one class.
        if len(np.unique(y_true)) < 2:
            continue

        result = calculate_metrics(
            y_true,
            probabilities,
        )

        result["iteration"] = iteration + 1
        bootstrap_results.append(result)

    if not bootstrap_results:
        raise ValueError(
            "No valid bootstrap replicates were generated."
        )

    bootstrap_df = pd.DataFrame(bootstrap_results)

    summary = {}

    for metric in [
        "roc_auc",
        "average_precision",
        "brier_score",
    ]:
        summary[metric] = {
            "lower_95_ci": float(
                bootstrap_df[metric].quantile(0.025)
            ),
            "upper_95_ci": float(
                bootstrap_df[metric].quantile(0.975)
            ),
        }

    summary["valid_iterations"] = len(bootstrap_df)
    summary["requested_iterations"] = iterations

    return summary


def main():
    df, X_all, numerical, categorical = load_predictors()

    status_col = f"{CATEGORY}_status"
    label_col = f"{CATEGORY}_label"
    event_col = f"{CATEGORY}_event_offset"

    required_columns = [
        status_col,
        label_col,
        event_col,
        "landmark_offset",
        "uniquepid",
        "patientunitstayid",
        "hospitalid",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Select eligible positive and negative windows.
    eligible = df[
        df[status_col].isin(["positive", "negative"])
    ].copy()

    eligible[label_col] = pd.to_numeric(
        eligible[label_col],
        errors="coerce",
    )

    eligible[event_col] = pd.to_numeric(
        eligible[event_col],
        errors="coerce",
    )

    eligible = eligible[
        eligible[label_col].isin([0, 1])
    ].copy()

    # Apply the six-hour minimum lead-time requirement.
    positive = eligible[
        eligible[label_col] == 1
    ].copy()

    negative = eligible[
        eligible[label_col] == 0
    ].copy()

    positive["lead_time_minutes"] = (
        positive[event_col] - positive["landmark_offset"]
    )

    positive = positive[
        positive["lead_time_minutes"] >= MINIMUM_LEAD_TIME
    ].copy()

    eligible = pd.concat(
        [positive, negative],
        ignore_index=False,
    ).sort_index()

    eligible = eligible.dropna(
        subset=["hospitalid", "uniquepid"]
    ).copy()

    eligible[label_col] = eligible[label_col].astype(int)

    if eligible.empty:
        raise ValueError("No eligible observations.")

    # Construct connected hospital groups.
    eligible["hospital_group"] = build_hospital_groups(
        eligible
    )

    X = X_all.loc[eligible.index].copy()
    y = eligible[label_col].to_numpy()
    groups = eligible["hospital_group"].to_numpy()

    print("\nCOHORT SUMMARY")
    print("=" * 75)
    print(f"Outcome: {CATEGORY}")
    print(f"Eligible rows: {len(eligible):,}")
    print(f"Patients: {eligible['uniquepid'].nunique():,}")
    print(f"Original hospitals: {eligible['hospitalid'].nunique():,}")
    print(f"Independent hospital groups: {eligible['hospital_group'].nunique():,}")
    print(f"Positive windows: {int(y.sum()):,}")
    print(f"Negative windows: {int((y == 0).sum()):,}")
    print(f"Positive patients: {positive['uniquepid'].nunique():,}")
    print(f"Positive ICU stays: {positive['patientunitstayid'].nunique():,}")
    print(f"Positive hospitals: {positive['hospitalid'].nunique():,}")
    print(f"Prevalence: {y.mean():.4%}")
    print(
        "Minimum positive lead time: "
        f"{positive['lead_time_minutes'].min():.0f} minutes"
    )
    print(f"Predictors: {len(X.columns)}")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    all_fold_metrics = []
    all_predictions = []

    print("\nHOSPITAL-HELD-OUT MODEL EVALUATION")
    print("=" * 75)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):
        train = eligible.iloc[train_idx]
        test = eligible.iloc[test_idx]

        (
            train_hospitals,
            test_hospitals,
            train_patients,
            test_patients,
        ) = audit_fold_separation(train, test)

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        if len(np.unique(y_train)) < 2:
            raise ValueError(
                f"Training fold {fold} lacks both classes."
            )

        if len(np.unique(y_test)) < 2:
            raise ValueError(
                f"Test fold {fold} lacks both classes."
            )

        # Prevalence-based dummy comparator.
        dummy = DummyClassifier(strategy="prior")

        dummy.fit(
            np.zeros((len(train_idx), 1)),
            y_train,
        )

        dummy_prob = dummy.predict_proba(
            np.zeros((len(test_idx), 1))
        )[:, 1]

        # Unweighted logistic regression.
        model = Pipeline([
            (
                "preprocessor",
                make_preprocessor(numerical, categorical),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    penalty="l2",
                    solver="liblinear",
                    class_weight=None,
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ])

        model.fit(X_train, y_train)
        model_prob = model.predict_proba(X_test)[:, 1]

        train_positive = train[
            train[label_col] == 1
        ]

        test_positive = test[
            test[label_col] == 1
        ]

        print(f"\nFOLD {fold}")
        print("-" * 75)
        print(
            f"Train hospitals={train_hospitals} | "
            f"Test hospitals={test_hospitals}"
        )
        print(
            f"Train patients={train_patients} | "
            f"Test patients={test_patients}"
        )
        print(
            f"Test positive windows={len(test_positive)} | "
            f"Test positive patients={test_positive['uniquepid'].nunique()} | "
            f"Test positive hospitals={test_positive['hospitalid'].nunique()}"
        )

        for model_name, probabilities in [
            ("dummy_prevalence", dummy_prob),
            ("logistic_unweighted", model_prob),
        ]:
            fold_result = {
                "outcome": CATEGORY,
                "analysis": "hospital_held_out_minimum_6h",
                "minimum_lead_time_minutes": MINIMUM_LEAD_TIME,
                "experiment": model_name,
                "fold": fold,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "train_hospitals": train_hospitals,
                "test_hospitals": test_hospitals,
                "train_patients": train_patients,
                "test_patients": test_patients,
                "train_positive_windows": int(y_train.sum()),
                "test_positive_windows": int(y_test.sum()),
                "train_positive_patients": train_positive[
                    "uniquepid"
                ].nunique(),
                "test_positive_patients": test_positive[
                    "uniquepid"
                ].nunique(),
                "test_positive_hospitals": test_positive[
                    "hospitalid"
                ].nunique(),
                "train_prevalence": float(y_train.mean()),
                "test_prevalence": float(y_test.mean()),
                "hospital_overlap": 0,
                "patient_overlap": 0,
                **calculate_metrics(y_test, probabilities),
            }

            all_fold_metrics.append(fold_result)

            prediction = pd.DataFrame({
                "outcome": CATEGORY,
                "analysis": "hospital_held_out_minimum_6h",
                "experiment": model_name,
                "fold": fold,
                "patientunitstayid": test[
                    "patientunitstayid"
                ].to_numpy(),
                "uniquepid": test["uniquepid"].to_numpy(),
                "hospitalid": test["hospitalid"].to_numpy(),
                "landmark_offset": test[
                    "landmark_offset"
                ].to_numpy(),
                "y_true": y_test,
                "y_probability": probabilities,
            })

            all_predictions.append(prediction)

            print(
                f"{model_name}: "
                f"ROC-AUC={fold_result['roc_auc']:.4f} | "
                f"AP={fold_result['average_precision']:.4f} | "
                f"Brier={fold_result['brier_score']:.4f}"
            )

    # Combine out-of-fold predictions.
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    metrics_df = pd.DataFrame(all_fold_metrics)

    summary = {
        "outcome": CATEGORY,
        "analysis": "hospital_held_out_minimum_6h",
        "minimum_lead_time_minutes": MINIMUM_LEAD_TIME,
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "eligible_rows": len(eligible),
        "unique_patients": eligible["uniquepid"].nunique(),
        "original_hospitals": eligible["hospitalid"].nunique(),
        "independent_hospital_groups": eligible[
            "hospital_group"
        ].nunique(),
        "positive_windows": int(y.sum()),
        "negative_windows": int((y == 0).sum()),
        "positive_patients": positive["uniquepid"].nunique(),
        "positive_icu_stays": positive[
            "patientunitstayid"
        ].nunique(),
        "prevalence": float(y.mean()),
        "hospital_separation": "passed",
        "patient_separation": "passed",
        "experiments": {},
    }

    # Pooled OOF metrics and patient-cluster bootstrap intervals.
    print("\nPOOLED OUT-OF-FOLD RESULTS")
    print("=" * 75)

    for model_name in [
        "dummy_prevalence",
        "logistic_unweighted",
    ]:
        subset = predictions_df[
            predictions_df["experiment"] == model_name
        ].copy()

        pooled_metrics = calculate_metrics(
            subset["y_true"].to_numpy(),
            subset["y_probability"].to_numpy(),
        )

        fold_subset = metrics_df[
            metrics_df["experiment"] == model_name
        ]

        fold_mean = {
            metric: float(fold_subset[metric].mean())
            for metric in [
                "roc_auc",
                "average_precision",
                "brier_score",
            ]
        }

        fold_sd = {
            metric: float(fold_subset[metric].std(ddof=1))
            for metric in [
                "roc_auc",
                "average_precision",
                "brier_score",
            ]
        }

        bootstrap_ci = patient_cluster_bootstrap(subset)

        summary["experiments"][model_name] = {
            "pooled_oof_metrics": pooled_metrics,
            "fold_mean": fold_mean,
            "fold_sd": fold_sd,
            "patient_cluster_bootstrap_95_ci": bootstrap_ci,
        }

        print(f"\n{model_name}")
        print(
            f"Pooled ROC-AUC: {pooled_metrics['roc_auc']:.4f}"
        )
        print(
            f"Pooled AP: {pooled_metrics['average_precision']:.4f}"
        )
        print(
            f"Pooled Brier: {pooled_metrics['brier_score']:.4f}"
        )

        print("Fold mean:")
        for metric, value in fold_mean.items():
            print(f"  {metric}: {value:.4f}")

        print("Patient-cluster bootstrap 95% CIs:")
        for metric, interval in bootstrap_ci.items():
            if metric in [
                "lower_95_ci",
                "upper_95_ci",
            ]:
                continue

        for metric in [
            "roc_auc",
            "average_precision",
            "brier_score",
        ]:
            interval = bootstrap_ci[metric]

            print(
                f"  {metric}: "
                f"{interval['lower_95_ci']:.4f}–"
                f"{interval['upper_95_ci']:.4f}"
            )

        print(
            "  Valid bootstrap iterations:",
            bootstrap_ci["valid_iterations"],
        )

    # Save fold-level metrics.
    metrics_df.to_csv(
        OUTPUT_METRICS,
        index=False,
    )

    # Save patient-level linked OOF predictions.
    predictions_df.to_csv(
        OUTPUT_PREDICTIONS,
        index=False,
    )

    # Save summary and confidence intervals.
    with open(
        OUTPUT_SUMMARY,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    bootstrap_rows = []

    for model_name, experiment in summary["experiments"].items():
        for metric, interval in experiment[
            "patient_cluster_bootstrap_95_ci"
        ].items():
            if metric in [
                "valid_iterations",
                "requested_iterations",
            ]:
                continue

            bootstrap_rows.append({
                "outcome": CATEGORY,
                "experiment": model_name,
                "metric": metric,
                "lower_95_ci": interval["lower_95_ci"],
                "upper_95_ci": interval["upper_95_ci"],
                "valid_iterations": experiment[
                    "patient_cluster_bootstrap_95_ci"
                ]["valid_iterations"],
            })

    pd.DataFrame(bootstrap_rows).to_csv(
        OUTPUT_BOOTSTRAP,
        index=False,
    )

    print("\nSAVED OUTPUTS")
    print("=" * 75)
    print(OUTPUT_METRICS)
    print(OUTPUT_PREDICTIONS)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_BOOTSTRAP)

    print("\nFINAL VALIDATION")
    print("=" * 75)
    print("Hospital separation: PASSED")
    print("Patient separation: PASSED")
    print("Evaluation: completed")


if __name__ == "__main__":
    main()
