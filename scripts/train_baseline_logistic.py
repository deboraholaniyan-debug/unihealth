
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

MATRIX_FILE = PROCESSED / "landmark_feature_matrix.csv"
MANIFEST_FILE = PROCESSED / "feature_matrix_manifest.json"

PREDICTIONS_FILE = PROCESSED / "baseline_oof_predictions.csv"
METRICS_FILE = PROCESSED / "baseline_cv_metrics.json"

N_SPLITS = 5
RANDOM_STATE = 42

TARGET = "composite_label"
STATUS = "composite_status"
GROUP = "uniquepid"

CATEGORICAL_FEATURES = [
    "age_category",
    "gender",
    "unittype",
    "unitstaytype",
]


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    if not MATRIX_FILE.exists():
        raise FileNotFoundError(MATRIX_FILE)

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    df = pd.read_csv(
        MATRIX_FILE,
        low_memory=False,
    )

    manifest = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8")
    )

    predictors = manifest["predictor_columns"]

    required = (
        predictors
        + [
            TARGET,
            STATUS,
            GROUP,
            "patientunitstayid",
            "landmark_offset",
        ]
    )

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required columns missing: {missing}"
        )

    if len(predictors) != len(set(predictors)):
        raise ValueError(
            "Duplicate predictor names in manifest."
        )

    if df[GROUP].isna().any():
        raise ValueError(
            "Missing patient identifiers prevent grouped splitting."
        )

    if df.duplicated(
        ["patientunitstayid", "landmark_offset"]
    ).any():
        raise ValueError(
            "Duplicate stay-landmark keys detected."
        )

    forbidden = {
        "patientunitstayid",
        "uniquepid",
        "hospitalid",
        "landmark_offset",
        "horizon_end",
        "observed_end",
        "discharge_offset",
        "discharge_status",
        "full_horizon_observed",
        TARGET,
        STATUS,
        "composite_event_categories",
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
    }

    leakage = forbidden.intersection(predictors)

    if leakage:
        raise ValueError(
            f"Forbidden predictors detected: {sorted(leakage)}"
        )

    # Only fully observed positive and negative outcomes.
    eligible = df.loc[
        df[STATUS].isin(["positive", "negative"])
    ].copy()

    eligible[TARGET] = pd.to_numeric(
        eligible[TARGET],
        errors="raise",
    )

    if eligible[TARGET].isna().any():
        raise ValueError(
            "Missing labels in eligible modelling cohort."
        )

    if not set(eligible[TARGET].unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary values 0 and 1."
        )

    # Confirm status and binary target agree.
    if not (
        eligible.loc[
            eligible[STATUS] == "positive", TARGET
        ].eq(1).all()
    ):
        raise ValueError(
            "Positive status does not agree with target labels."
        )

    if not (
        eligible.loc[
            eligible[STATUS] == "negative", TARGET
        ].eq(0).all()
    ):
        raise ValueError(
            "Negative status does not agree with target labels."
        )

    return eligible, predictors


# ============================================================
# 3. PREPARE PREDICTORS
# ============================================================

def prepare_predictors(df, predictors):

    X = df[predictors].copy()

    categorical = [
        column for column in CATEGORICAL_FEATURES
        if column in predictors
    ]

    numerical = [
        column for column in predictors
        if column not in categorical
    ]

    # Explicitly convert numeric predictors.
    for column in numerical:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    # Treat categorical values consistently.
    for column in categorical:
        X[column] = (
            X[column]
            .astype("string")
            .fillna("__MISSING__")
            .astype(str)
        )

    return X, numerical, categorical


# ============================================================
# 4. BUILD MODEL PIPELINE
# ============================================================

def build_model(numerical, categorical):

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numerical,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical,
            ),
        ],
        remainder="drop",
    )

    model = LogisticRegression(
    C=1.0,
    l1_ratio=0,
    solver="liblinear",
    class_weight="balanced",
    max_iter=3000,
    random_state=RANDOM_STATE,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", model),
        ]
    )

    return pipeline


# ============================================================
# 5. PATIENT-GROUPED CROSS-VALIDATION
# ============================================================

def run_grouped_cross_validation(
    df,
    X,
    numerical,
    categorical,
):

    y = df[TARGET].astype(int).to_numpy()
    groups = df[GROUP].to_numpy()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_probability = np.full(
        len(df),
        np.nan,
        dtype="float64",
    )

    oof_fold = np.full(
        len(df),
        -1,
        dtype="int64",
    )

    fold_results = []

    print("\n" + "=" * 65)
    print("PATIENT-GROUPED CROSS-VALIDATION")
    print("=" * 65)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        # Explicit patient-level leakage check.
        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise ValueError(
                f"Patient leakage in fold {fold}: "
                f"{len(overlap)} overlapping patients."
            )

        if len(np.unique(y_train)) < 2:
            raise ValueError(
                f"Training fold {fold} contains only one class."
            )

        if len(np.unique(y_test)) < 2:
            raise ValueError(
                f"Test fold {fold} contains only one class. "
                "Reduce the number of folds or reconsider "
                "the validation strategy."
            )

        pipeline = build_model(
            numerical=numerical,
            categorical=categorical,
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        probabilities = pipeline.predict_proba(
            X_test
        )[:, 1]

        oof_probability[test_idx] = probabilities
        oof_fold[test_idx] = fold

        fold_auc = roc_auc_score(
            y_test,
            probabilities,
        )

        fold_ap = average_precision_score(
            y_test,
            probabilities,
        )

        fold_brier = brier_score_loss(
            y_test,
            probabilities,
        )

        fold_result = {
            "fold": fold,
            "train_rows": int(len(train_idx)),
            "test_rows": int(len(test_idx)),
            "train_patients": int(len(train_groups)),
            "test_patients": int(len(test_groups)),
            "train_positive_rows": int(y_train.sum()),
            "test_positive_rows": int(y_test.sum()),
            "test_positive_patients": int(
                pd.Series(groups[test_idx][y_test == 1]).nunique()
            ),
            "test_prevalence": float(y_test.mean()),
            "roc_auc": float(fold_auc),
            "average_precision": float(fold_ap),
            "brier_score": float(fold_brier),
        }

        fold_results.append(fold_result)

        print(f"\nFold {fold}")
        print("-" * 40)

        for key, value in fold_result.items():
            if key != "fold":
                print(f"{key}: {value}")

    if np.isnan(oof_probability).any():
        raise ValueError(
            "Some rows did not receive out-of-fold predictions."
        )

    if (oof_fold < 1).any():
        raise ValueError(
            "Some rows were not assigned to a validation fold."
        )

    # Aggregate out-of-fold performance.
    overall_auc = roc_auc_score(
        y,
        oof_probability,
    )

    overall_ap = average_precision_score(
        y,
        oof_probability,
    )

    overall_brier = brier_score_loss(
        y,
        oof_probability,
    )

    metrics = {
        "model": "L2_regularised_logistic_regression",
        "class_weight": "balanced",
        "C": 1.0,
        "validation": "StratifiedGroupKFold",
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "group_variable": GROUP,
        "eligible_rows": int(len(df)),
        "unique_patients": int(df[GROUP].nunique()),
        "positive_rows": int(y.sum()),
        "negative_rows": int((y == 0).sum()),
        "positive_patients": int(
            df.loc[df[TARGET] == 1, GROUP].nunique()
        ),
        "overall_prevalence": float(y.mean()),
        "oof_roc_auc": float(overall_auc),
        "oof_average_precision": float(overall_ap),
        "oof_brier_score": float(overall_brier),
        "fold_results": fold_results,
        "interpretation_notes": [
            (
                "Out-of-fold predictions are generated with "
                "patient-level grouping."
            ),
            (
                "Average precision should be interpreted "
                "relative to the positive-class prevalence."
            ),
            (
                "Class weighting changes the fitted probability "
                "scale; raw probabilities require calibration "
                "assessment before clinical interpretation."
            ),
            (
                "Landmark-level observations are correlated "
                "within patients and across overlapping windows."
            ),
            (
                "This is an exploratory baseline using the "
                "eICU Demo cohort, not evidence of clinical "
                "generalisation."
            ),
        ],
    }

    return (
        oof_probability,
        oof_fold,
        metrics,
    )


# ============================================================
# 6. SAVE PREDICTIONS AND METRICS
# ============================================================

def save_results(
    df,
    probabilities,
    folds,
    metrics,
):

    prediction_output = df[
        [
            "patientunitstayid",
            GROUP,
            "landmark_offset",
            TARGET,
            STATUS,
        ]
    ].copy()

    prediction_output["predicted_probability"] = (
        probabilities
    )

    prediction_output["validation_fold"] = folds

    prediction_output.to_csv(
        PREDICTIONS_FILE,
        index=False,
    )

    METRICS_FILE.write_text(
        json.dumps(
            metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("OVERALL OUT-OF-FOLD PERFORMANCE")
    print("=" * 65)

    print(
        f"ROC-AUC: "
        f"{metrics['oof_roc_auc']:.4f}"
    )

    print(
        f"Average precision: "
        f"{metrics['oof_average_precision']:.4f}"
    )

    print(
        f"Brier score: "
        f"{metrics['oof_brier_score']:.4f}"
    )

    print(
        f"Positive prevalence: "
        f"{metrics['overall_prevalence']:.4%}"
    )

    print("\nSaved:")
    print(PREDICTIONS_FILE)
    print(METRICS_FILE)


# ============================================================
# 7. MAIN
# ============================================================

def main():

    print("=" * 65)
    print("UNIHEALTH: LOGISTIC REGRESSION BASELINE")
    print("=" * 65)

    df, predictors = load_data()

    print("\nEligible modelling cohort")
    print("-" * 40)

    print("Rows:", len(df))
    print("Unique patients:", df[GROUP].nunique())
    print("Positive rows:", int(df[TARGET].sum()))
    print("Negative rows:", int((df[TARGET] == 0).sum()))

    print(
        "Positive patients:",
        df.loc[df[TARGET] == 1, GROUP].nunique(),
    )

    print(
        "Positive prevalence:",
        f"{df[TARGET].mean():.4%}",
    )

    X, numerical, categorical = prepare_predictors(
        df,
        predictors,
    )

    print("\nPredictor configuration")
    print("-" * 40)
    print("Total predictors:", len(predictors))
    print("Numerical predictors:", len(numerical))
    print("Categorical predictors:", len(categorical))

    (
        probabilities,
        folds,
        metrics,
    ) = run_grouped_cross_validation(
        df=df,
        X=X,
        numerical=numerical,
        categorical=categorical,
    )

    save_results(
        df=df,
        probabilities=probabilities,
        folds=folds,
        metrics=metrics,
    )

    print("\nBaseline training completed.")


if __name__ == "__main__":
    main()
