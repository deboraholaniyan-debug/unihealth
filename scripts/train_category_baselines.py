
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

OUTPUT_METRICS = DATA_DIR / "category_baseline_metrics.csv"
OUTPUT_PREDICTIONS = DATA_DIR / "category_baseline_oof_predictions.csv"
OUTPUT_SUMMARY = DATA_DIR / "category_baseline_summary.json"

CATEGORIES = [
    "invasive_ventilation",
    "vasopressor",
]

N_SPLITS = 5
RANDOM_STATE = 42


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
        X_all[col] = pd.to_numeric(X_all[col], errors="coerce")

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


def metrics(y_true, probabilities):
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


def main():
    df, X_all, numerical, categorical = load_predictors()

    all_fold_metrics = []
    all_predictions = []
    summary = {}

    for category in CATEGORIES:

        print("\n" + "=" * 75)
        print(f"OUTCOME: {category.upper()}")
        print("=" * 75)

        status_col = f"{category}_status"
        label_col = f"{category}_label"

        eligible = df[
            df[status_col].isin(["positive", "negative"])
        ].copy()

        eligible[label_col] = pd.to_numeric(
            eligible[label_col],
            errors="coerce",
        )

        eligible = eligible[
            eligible[label_col].isin([0, 1])
        ].copy()

        X = X_all.loc[eligible.index].copy()
        y = eligible[label_col].astype(int).to_numpy()
        groups = eligible["uniquepid"].to_numpy()

        print(f"Rows: {len(eligible):,}")
        print(f"Patients: {eligible['uniquepid'].nunique():,}")
        print(f"Positive rows: {int(y.sum()):,}")
        print(
            "Positive patients:",
            eligible.loc[
                eligible[label_col] == 1, "uniquepid"
            ].nunique(),
        )
        print(f"Prevalence: {y.mean():.4%}")

        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        category_predictions = []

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

            if train_groups.intersection(test_groups):
                raise ValueError(
                    f"Patient leakage detected: {category}, fold {fold}"
                )

            if len(np.unique(y_train)) < 2:
                raise ValueError(
                    f"Training fold lacks both classes: {category}, {fold}"
                )

            if len(np.unique(y_test)) < 2:
                raise ValueError(
                    f"Test fold lacks both classes: {category}, {fold}"
                )

            # Dummy prevalence baseline
            dummy = DummyClassifier(strategy="prior")

            dummy.fit(
                np.zeros((len(train_idx), 1)),
                y_train,
            )

            dummy_prob = dummy.predict_proba(
                np.zeros((len(test_idx), 1))
            )[:, 1]

            # Unweighted logistic regression
            model = Pipeline([
                (
                    "preprocessor",
                    make_preprocessor(numerical, categorical),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        l1_ratio=0,
                        solver="liblinear",
                        class_weight=None,
                        max_iter=3000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ])

            model.fit(X_train, y_train)
            model_prob = model.predict_proba(X_test)[:, 1]

            for model_name, probabilities in [
                ("dummy_prevalence", dummy_prob),
                ("logistic_unweighted", model_prob),
            ]:

                result = {
                    "outcome": category,
                    "experiment": model_name,
                    "fold": fold,
                    "train_rows": len(train_idx),
                    "test_rows": len(test_idx),
                    "train_patients": len(train_groups),
                    "test_patients": len(test_groups),
                    "train_positive_rows": int(y_train.sum()),
                    "test_positive_rows": int(y_test.sum()),
                    "train_positive_patients": (
                        eligible.iloc[train_idx]
                        .loc[
                            eligible.iloc[train_idx][label_col] == 1,
                            "uniquepid",
                        ]
                        .nunique()
                    ),
                    "test_positive_patients": (
                        eligible.iloc[test_idx]
                        .loc[
                            eligible.iloc[test_idx][label_col] == 1,
                            "uniquepid",
                        ]
                        .nunique()
                    ),
                    "train_prevalence": float(y_train.mean()),
                    "test_prevalence": float(y_test.mean()),
                    **metrics(y_test, probabilities),
                }

                all_fold_metrics.append(result)

                prediction = pd.DataFrame({
                    "outcome": category,
                    "experiment": model_name,
                    "fold": fold,
                    "patientunitstayid": eligible.iloc[test_idx][
                        "patientunitstayid"
                    ].to_numpy(),
                    "uniquepid": groups[test_idx],
                    "hospitalid": eligible.iloc[test_idx][
                        "hospitalid"
                    ].to_numpy(),
                    "landmark_offset": eligible.iloc[test_idx][
                        "landmark_offset"
                    ].to_numpy(),
                    "y_true": y_test,
                    "y_probability": probabilities,
                })

                category_predictions.append(prediction)

                print(
                    f"Fold {fold} | {model_name} | "
                    f"ROC-AUC={result['roc_auc']:.4f} | "
                    f"AP={result['average_precision']:.4f} | "
                    f"Brier={result['brier_score']:.4f}"
                )

        category_predictions = pd.concat(
            category_predictions,
            ignore_index=True,
        )

        all_predictions.append(category_predictions)

        summary[category] = {}

        for model_name in [
            "dummy_prevalence",
            "logistic_unweighted",
        ]:

            subset = category_predictions[
                category_predictions["experiment"] == model_name
            ]

            pooled = metrics(
                subset["y_true"].to_numpy(),
                subset["y_probability"].to_numpy(),
            )

            fold_subset = pd.DataFrame([
                r for r in all_fold_metrics
                if r["outcome"] == category
                and r["experiment"] == model_name
            ])

            summary[category][model_name] = {
                "pooled_oof_metrics": pooled,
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

    metrics_df = pd.DataFrame(all_fold_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    metrics_df.to_csv(OUTPUT_METRICS, index=False)
    predictions_df.to_csv(OUTPUT_PREDICTIONS, index=False)

    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print("POOLED OUT-OF-FOLD RESULTS")
    print("=" * 75)

    for category, experiments in summary.items():
        print(f"\n{category.upper()}")

        for model_name, result in experiments.items():
            m = result["pooled_oof_metrics"]

            print(
                f"{model_name}: "
                f"ROC-AUC={m['roc_auc']:.4f} | "
                f"AP={m['average_precision']:.4f} | "
                f"Brier={m['brier_score']:.4f}"
            )

    print("\nSAVED OUTPUTS:")
    print(OUTPUT_METRICS)
    print(OUTPUT_PREDICTIONS)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
