from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class UniHealthFeatureBuilder:
    """
    Builds the two UniHealth modality inputs from the landmark feature matrix.

    Clinical branch:
        demographics, ICU context and laboratory summaries.

    Physiological branch:
        vital-sign summaries and temperature summaries.

    All imputation and scaling parameters are fitted on training data only.
    """

    LOOKBACK_MINUTES = 1440

    def __init__(
        self,
        manifest_path: str = "data/processed/feature_matrix_manifest.json",
    ):
        self.manifest_path = Path(manifest_path)

        with self.manifest_path.open("r", encoding="utf-8-sig") as f:
            self.manifest = json.load(f)

        schema = self.manifest["feature_schema"]

        self.static_columns = list(schema["static"])
        self.lab_features = list(self.manifest["laboratory_features"])
        self.vital_features = list(self.manifest["vital_features"])

        self.lab_statistics = list(schema["laboratory_statistics"])
        self.vital_statistics = list(schema["vital_statistics"])
        self.temperature_columns = list(schema["temperature"])

        self.clinical_columns = self.static_columns + [
            f"{feature}_{stat}"
            for feature in self.lab_features
            for stat in self.lab_statistics
        ]

        self.physiological_columns = [
            f"{feature}_{stat}"
            for feature in self.vital_features
            for stat in self.vital_statistics
        ] + self.temperature_columns

        self.clinical_categorical = self.static_columns
        self.clinical_numeric = [
            c for c in self.clinical_columns
            if c not in self.clinical_categorical
        ]

        self.physiological_categorical: List[str] = []
        self.physiological_numeric = self.physiological_columns

        self.clinical_preprocessor = self._make_preprocessor(
            self.clinical_numeric,
            self.clinical_categorical,
        )

        self.physiological_preprocessor = self._make_preprocessor(
            self.physiological_numeric,
            self.physiological_categorical,
        )

        self.fitted = False

    @staticmethod
    def _make_preprocessor(numeric_columns, categorical_columns):
        transformers = []

        if numeric_columns:
            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                )),
                ("scaler", StandardScaler()),
            ])
            transformers.append(
                ("numeric", numeric_pipeline, numeric_columns)
            )

        if categorical_columns:
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                )),
                ("onehot", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                )),
            ])
            transformers.append(
                ("categorical", categorical_pipeline, categorical_columns)
            )

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
        )

    @staticmethod
    def _validate_columns(df, columns, branch_name):
        missing = sorted(set(columns) - set(df.columns))
        if missing:
            raise ValueError(
                f"{branch_name} input columns missing from matrix: {missing}"
            )

    def _quality_descriptors(self, df, modality):
        """
        Returns three bounded quality descriptors:
        1. measurement coverage fraction
        2. mean freshness of observed measurements
        3. log-scaled measurement density

        These are operational quality proxies, not clinical reliability scores.
        """

        if modality == "clinical":
            features = self.lab_features
            count_columns = [f"{f}_count" for f in features]
            recency_columns = [
                f"{f}_recency_minutes" for f in features
            ]
            density_reference = 10.0

        elif modality == "physiological":
            features = self.vital_features + ["temperature"]
            count_columns = [f"{f}_count" for f in features]
            recency_columns = [
                f"{f}_recency_minutes" for f in features
            ]
            density_reference = 288.0

        else:
            raise ValueError(f"Unknown modality: {modality}")

        self._validate_columns(
            df, count_columns + recency_columns, modality
        )

        counts = (
            df[count_columns]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0)
            .clip(lower=0)
            .to_numpy(dtype=np.float64)
        )

        recencies = (
            df[recency_columns]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float64)
        )

        observed = counts > 0

        # Fraction of modality features with at least one measurement.
        coverage = observed.mean(axis=1)

        # Freshness is calculated only for features with measurements.
        valid_recency = (
            observed
            & np.isfinite(recencies)
            & (recencies >= 0)
        )

        freshness_values = np.zeros_like(recencies, dtype=np.float64)

        freshness_values[valid_recency] = (
            1.0
            - np.clip(
                recencies[valid_recency] / self.LOOKBACK_MINUTES,
                0.0,
                1.0,
            )
        )

        freshness_count = valid_recency.sum(axis=1)
        freshness = np.divide(
            freshness_values.sum(axis=1),
            freshness_count,
            out=np.zeros(len(df), dtype=np.float64),
            where=freshness_count > 0,
        )

        # Average measurement count, log-scaled to [0, 1].
        mean_count = counts.mean(axis=1)
        density = (
            np.log1p(mean_count)
            / np.log1p(density_reference)
        )
        density = np.clip(density, 0.0, 1.0)

        return np.column_stack([
            coverage,
            freshness,
            density,
        ]).astype(np.float32)

    def _availability(self, df, modality):
        if modality == "clinical":
            # Static patient and ICU context are part of this branch.
            static_available = df[self.static_columns].notna().any(axis=1)

            lab_counts = df[
                [f"{f}_count" for f in self.lab_features]
            ].fillna(0)

            lab_available = lab_counts.gt(0).any(axis=1)

            return (static_available | lab_available).to_numpy(
                dtype=bool
            )

        if modality == "physiological":
            count_columns = [
                f"{f}_count"
                for f in self.vital_features + ["temperature"]
            ]

            counts = df[count_columns].fillna(0)
            return counts.gt(0).any(axis=1).to_numpy(dtype=bool)

        raise ValueError(f"Unknown modality: {modality}")

    def fit(self, train_df: pd.DataFrame):
        """Fit imputers, categorical encoders and scalers on training data."""

        self._validate_columns(
            train_df, self.clinical_columns, "Clinical"
        )
        self._validate_columns(
            train_df, self.physiological_columns, "Physiological"
        )

        self.clinical_preprocessor.fit(
            train_df[self.clinical_columns]
        )

        self.physiological_preprocessor.fit(
            train_df[self.physiological_columns]
        )

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Transform data using parameters learned from training data."""

        if not self.fitted:
            raise RuntimeError(
                "Call fit(train_df) before transforming data."
            )

        self._validate_columns(
            df, self.clinical_columns, "Clinical"
        )
        self._validate_columns(
            df, self.physiological_columns, "Physiological"
        )

        clinical_x = self.clinical_preprocessor.transform(
            df[self.clinical_columns]
        )

        physiological_x = self.physiological_preprocessor.transform(
            df[self.physiological_columns]
        )

        clinical_quality = self._quality_descriptors(
            df, "clinical"
        )

        physiological_quality = self._quality_descriptors(
            df, "physiological"
        )

        clinical_available = self._availability(
            df, "clinical"
        )

        physiological_available = self._availability(
            df, "physiological"
        )

        return {
            "clinical_x": np.asarray(
                clinical_x, dtype=np.float32
            ),
            "physiological_x": np.asarray(
                physiological_x, dtype=np.float32
            ),
            "clinical_quality": clinical_quality,
            "physiological_quality": physiological_quality,
            "clinical_available": clinical_available,
            "physiological_available": physiological_available,
        }

    def dimensions(self):
        if not self.fitted:
            raise RuntimeError("Fit the feature builder first.")

        return {
            "clinical_input_dim": len(
                self.clinical_preprocessor.get_feature_names_out()
            ),
            "physiological_input_dim": len(
                self.physiological_preprocessor.get_feature_names_out()
            ),
        }
