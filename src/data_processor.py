import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)


class DataProcessor:
    """Handles missing values, encoding, feature selection, scaling, and splitting."""

    def __init__(self, config: dict):
        self.test_size = config["data"]["test_size"]
        self.random_state = config["data"]["random_state"]
        self.scaling_method = config["processing"]["scaling"]
        self.missing_strategy = config["processing"]["handle_missing"]
        self.correlation_threshold = config["processing"].get("correlation_threshold", 0.95)
        self.target_column = config["data"].get("target_column", "") or "target"
        self.scaler = None
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.dropped_features: List[str] = []
        self.feature_names: List[str] = []

    def process(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows_before = len(df)
        missing_before = df.isnull().sum().sum()
        df = self._handle_missing(df)
        if missing_before > 0:
            logger.info("Filled %d missing values using '%s' strategy",
                        missing_before, self.missing_strategy)
            if self.missing_strategy == "drop":
                logger.info("Dropped %d rows", rows_before - len(df))

        df, encoded_cols = self._encode_categoricals(df)
        if encoded_cols:
            logger.info("Encoded %d categorical columns: %s", len(encoded_cols), encoded_cols)

        X, y = self._split_features_target(df)

        features_before = X.shape[1]
        X = self._drop_correlated(X)
        if self.dropped_features:
            logger.info("Dropped %d correlated features (threshold=%.2f): %s",
                        len(self.dropped_features), self.correlation_threshold,
                        self.dropped_features)
            logger.info("Features: %d -> %d", features_before, X.shape[1])

        self.feature_names = list(X.columns) if hasattr(X, "columns") else []

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        logger.info("Split: %d train / %d test (%.0f%% test)",
                     X_train.shape[0], X_test.shape[0], self.test_size * 100)

        X_train, X_test = self._scale(X_train, X_test)
        if self.scaling_method != "none":
            logger.info("Scaled features using %s scaler", self.scaling_method)

        return X_train, X_test, y_train, y_test

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        if not df.isnull().any().any():
            return df

        if self.missing_strategy == "drop":
            return df.dropna()
        elif self.missing_strategy == "mean":
            df = df.fillna(df.mean(numeric_only=True))
            return df.fillna(df.mode().iloc[0])
        elif self.missing_strategy == "median":
            df = df.fillna(df.median(numeric_only=True))
            return df.fillna(df.mode().iloc[0])
        elif self.missing_strategy == "most_frequent":
            return df.fillna(df.mode().iloc[0])
        else:
            raise ValueError(f"Unknown missing strategy: {self.missing_strategy}")

    def _encode_categoricals(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        target = self.target_column if self.target_column in df.columns else "target"
        categorical_cols = [c for c in categorical_cols if c != target]

        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        return df, categorical_cols

    def _drop_correlated(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.correlation_threshold >= 1.0:
            return X

        corr = X.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > self.correlation_threshold)]
        self.dropped_features = to_drop
        return X.drop(columns=to_drop)

    def _split_features_target(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        target_col = self.target_column if self.target_column in df.columns else "target"
        y = df[target_col]
        X = df.drop(columns=[target_col])
        return X, y

    def _scale(self, X_train: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.scaling_method == "none":
            return X_train, X_test

        if self.scaling_method == "standard":
            self.scaler = StandardScaler()
        elif self.scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.scaling_method}")

        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        return X_train, X_test
