
from pathlib import Path
import json
import warnings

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

OUTPUT_METRICS = DATA_DIR / "baseline_comparison_metrics.csv"
OUTPUT_PREDICTIONS = DATA_DIR / "baseline_comparison_oof_predictions.csv"
OUTPUT_SUMMARY = DATA_DIR / "baseline_comparison_summary.json"

RANDOM_STATE = 42
N_SPLITS = 5


def load_data():
    if not MATRIX_PATH.exists():
        raise FileNotFoundError(f"Feature matrix not found: {MATRIX_PATH}")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Feature manifest not found: {MANIFEST_PATH}")

    df = pd.read_csv(MATRIX_PATH, low_memory=False)

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    predictor_columns = manifest["predictor_columns"]

    required = [
        "composite_status",
        "uniquepid",
        "patientunitstayid",
        "landmark_offset",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    missing_predictors = [
        c for c in predictor_columns if c not in df.columns
    ]
    if missing_predictors:
        raise ValueError(
            f"Manifest predictors absent from matrix: {missing_predictors}"
        )

    # Use only fully observed outcome windows.
    eligible = df[
        df["composite_status"].isin(["positive", "negative"])
    ].copy()

    eligible["target"] = (
        eligible["composite_status"] == "positive"
    ).astype(int)

    if eligible["uniquepid"].isna().any():
        raise ValueError("Missing uniquepid values in eligible cohort.")

    X = eligible[predictor_columns].copy()
    y = eligible["target"].to_numpy()
    groups = eligible["uniquepid"].to_numpy()

    # Identify numerical and categorical predictors.
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_columns = [
        c for c in X.columns if c not in categorical_columns
    ]

    # Ensure numerical predictors are numeric.
    for col in numerical_columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    return eligible, X, y, groups, numerical_columns, categorical_columns


def make_preprocessor(numerical_columns, categorical_columns):
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def calculate_metrics(y_true, probabilities):
    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "brier_score": brier_score_loss(y_true, probabilities),
    }


def main():
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="sklearn",
    )

    (
        eligible,
        X,
        y,
        groups,
        numerical_columns,
        categorical_columns,
    ) = load_data()

    print("\nCOHORT SUMMARY")
    print("-" * 60)
    print(f"Eligible rows: {len(eligible):,}")
    print(f"Unique patients: {pd.Series(groups).nunique():,}")
    print(f"Positive rows: {int(y.sum()):,}")
    print(f"Negative rows: {int((y == 0).sum()):,}")
    print(f"Prevalence: {y.mean():.6f}")
    print(f"Numerical predictors: {len(numerical_columns)}")
    print(f"Categorical predictors: {len(categorical_columns)}")

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    experiments = {
        "dummy_prevalence": "dummy",
        "logistic_unweighted": None,
        "logistic_balanced": "balanced",
    }

    fold_results = []
    prediction_results = []

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        train_groups = groups[train_idx]
        test_groups = groups[test_idx]

        train_prevalence = float(y_train.mean())
        test_prevalence = float(y_test.mean())

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            raise ValueError(
                f"Fold {fold} does not contain both outcome classes."
            )

        print(f"\nFOLD {fold}")
        print("-" * 60)
        print(
            f"Train rows: {len(train_idx):,} | "
            f"Test rows: {len(test_idx):,}"
        )
        print(
            f"Train patients: {pd.Series(train_groups).nunique():,} | "
            f"Test patients: {pd.Series(test_groups).nunique():,}"
        )
        print(
            f"Train prevalence: {train_prevalence:.6f} | "
            f"Test prevalence: {test_prevalence:.6f}"
        )

        for experiment_name, class_weight in experiments.items():

            if class_weight == "dummy":
                model = DummyClassifier(
                    strategy="prior"
                )

                model.fit(
                    np.zeros((len(train_idx), 1)),
                    y_train,
                )

                probabilities = model.predict_proba(
                    np.zeros((len(test_idx), 1))
                )[:, 1]

            else:
                preprocessor = make_preprocessor(
                    numerical_columns,
                    categorical_columns,
                )

                classifier = LogisticRegression(
                    C=1.0,
                    l1_ratio=0,
                    solver="liblinear",
                    class_weight=class_weight,
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                )

                model = Pipeline(
                    steps=[
                        ("preprocessor", preprocessor),
                        ("classifier", classifier),
                    ]
                )

                model.fit(X_train, y_train)
                probabilities = model.predict_proba(X_test)[:, 1]

            metrics = calculate_metrics(y_test, probabilities)

            fold_result = {
                "experiment": experiment_name,
                "fold": fold,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "train_patients": pd.Series(train_groups).nunique(),
                "test_patients": pd.Series(test_groups).nunique(),
                "train_positive_rows": int(y_train.sum()),
                "test_positive_rows": int(y_test.sum()),
                "train_prevalence": train_prevalence,
                "test_prevalence": test_prevalence,
                **metrics,
            }

            fold_results.append(fold_result)

            fold_predictions = pd.DataFrame({
                "experiment": experiment_name,
                "fold": fold,
                "patientunitstayid": eligible.iloc[test_idx][
                    "patientunitstayid"
                ].to_numpy(),
                "uniquepid": groups[test_idx],
                "landmark_offset": eligible.iloc[test_idx][
                    "landmark_offset"
                ].to_numpy(),
                "y_true": y_test,
                "y_probability": probabilities,
            })

            prediction_results.append(fold_predictions)

            print(
                f"{experiment_name}: "
                f"ROC-AUC={metrics['roc_auc']:.4f}, "
                f"AP={metrics['average_precision']:.4f}, "
                f"Brier={metrics['brier_score']:.4f}"
            )

    metrics_df = pd.DataFrame(fold_results)
    predictions_df = pd.concat(
        prediction_results,
        ignore_index=True,
    )

    metrics_df.to_csv(OUTPUT_METRICS, index=False)
    predictions_df.to_csv(OUTPUT_PREDICTIONS, index=False)

    # Calculate pooled out-of-fold metrics and fold variability.
    summary = {
        "cohort_rows": int(len(eligible)),
        "unique_patients": int(pd.Series(groups).nunique()),
        "positive_rows": int(y.sum()),
        "negative_rows": int((y == 0).sum()),
        "prevalence": float(y.mean()),
        "n_splits": N_SPLITS,
        "random_state": RANDOM_STATE,
        "experiments": {},
    }

    for experiment_name in experiments:
        subset = predictions_df[
            predictions_df["experiment"] == experiment_name
        ]

        pooled_metrics = calculate_metrics(
            subset["y_true"].to_numpy(),
            subset["y_probability"].to_numpy(),
        )

        fold_subset = metrics_df[
            metrics_df["experiment"] == experiment_name
        ]

        summary["experiments"][experiment_name] = {
            "pooled_oof_metrics": pooled_metrics,
            "fold_mean": {
                metric: float(fold_subset[metric].mean())
                for metric in [
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
            "fold_sd": {
                metric: float(fold_subset[metric].std(ddof=1))
                for metric in [
                    "roc_auc",
                    "average_precision",
                    "brier_score",
                ]
            },
        }

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nSAVED OUTPUTS")
    print("-" * 60)
    print(OUTPUT_METRICS)
    print(OUTPUT_PREDICTIONS)
    print(OUTPUT_SUMMARY)

    print("\nPOOLED OUT-OF-FOLD COMPARISON")
    print("-" * 60)

    for name, result in summary["experiments"].items():
        m = result["pooled_oof_metrics"]
        print(
            f"{name:24s} "
            f"ROC-AUC={m['roc_auc']:.4f} | "
            f"AP={m['average_precision']:.4f} | "
            f"Brier={m['brier_score']:.4f}"
        )


if __name__ == "__main__":
    main()
