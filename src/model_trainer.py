import logging
from typing import Dict, List, Optional, Type

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


def _optional_import(module: str, cls_name: str):
    """Import a class from an optional dependency, returning None on failure."""
    try:
        mod = __import__(module, fromlist=[cls_name])
        return getattr(mod, cls_name)
    except Exception:
        logger.debug("%s not available — pip install %s", cls_name, module)
        return None


XGBClassifier = _optional_import("xgboost", "XGBClassifier")
LGBMClassifier = _optional_import("lightgbm", "LGBMClassifier")


class ModelTrainer:
    """Trains a classification model with optional hyperparameter tuning."""

    ALGORITHMS: Dict[str, Type] = {
        "random_forest": RandomForestClassifier,
        "logistic_regression": LogisticRegression,
        "svm": SVC,
        "knn": KNeighborsClassifier,
        **({"xgboost": XGBClassifier} if XGBClassifier else {}),
        **({"lightgbm": LGBMClassifier} if LGBMClassifier else {}),
    }

    TUNING_GRIDS: Dict[str, dict] = {
        "random_forest": {
            "n_estimators": [100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
        },
        "logistic_regression": {
            "C": [0.1, 1.0, 10.0],
            "max_iter": [1000],
        },
        "svm": {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["rbf", "linear"],
        },
        "xgboost": {
            "n_estimators": [100, 200],
            "max_depth": [3, 6, 10],
            "learning_rate": [0.01, 0.1],
        },
        "lightgbm": {
            "n_estimators": [100, 200],
            "max_depth": [-1, 10, 20],
            "learning_rate": [0.01, 0.1],
        },
        "knn": {
            "n_neighbors": [3, 5, 7, 11],
            "weights": ["uniform", "distance"],
        },
    }

    def __init__(self, algorithm_name: str, params: dict, cv_folds: int = 5):
        self.algorithm_name = algorithm_name
        self.params = params
        self.cv_folds = cv_folds
        self.model = None
        self.cv_scores: Optional[np.ndarray] = None
        self.oob_score: Optional[float] = None

    def _inject_defaults(self, params: dict) -> dict:
        """Ensure models support probability estimation for AUC scoring."""
        params = dict(params)
        if self.algorithm_name == "random_forest":
            params["oob_score"] = True
        if self.algorithm_name == "svm":
            params["probability"] = True
        return params

    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        model_class = self.ALGORITHMS.get(self.algorithm_name)
        if model_class is None:
            raise ValueError(
                f"Unknown algorithm: {self.algorithm_name}. "
                f"Available: {list(self.ALGORITHMS.keys())}"
            )

        params = self._inject_defaults(self.params)
        self.model = model_class(**params)
        self.model.fit(X_train, y_train)

        if hasattr(self.model, "oob_score_"):
            self.oob_score = self.model.oob_score_

        return self.model

    def tune(self, X_train: np.ndarray, y_train: np.ndarray):
        model_class = self.ALGORITHMS[self.algorithm_name]
        grid = self.TUNING_GRIDS.get(self.algorithm_name, {})

        logger.info("Tuning %s with GridSearchCV (%d-fold)...",
                     self.algorithm_name, self.cv_folds)

        base_params = self._inject_defaults(
            {k: v for k, v in self.params.items() if k not in grid}
        )
        search = GridSearchCV(
            model_class(**base_params), grid, cv=self.cv_folds, scoring="roc_auc"
        )
        search.fit(X_train, y_train)

        logger.info("Best params: %s (score: %.4f)",
                     search.best_params_, search.best_score_)

        self.params = {**base_params, **search.best_params_}
        return self.train(X_train, y_train)

    def cross_validate(self, X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
        self.cv_scores = cross_val_score(
            self.model, X_train, y_train, cv=self.cv_folds, scoring="roc_auc"
        )
        return self.cv_scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> Optional[np.ndarray]:
        """Return positive-class probabilities, or None if unsupported."""
        if self.model is None:
            raise RuntimeError("Model has not been trained yet. Call train() first.")
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)[:, 1]
        if hasattr(self.model, "decision_function"):
            return self.model.decision_function(X)
        return None
