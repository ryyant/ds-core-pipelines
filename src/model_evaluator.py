import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

SEP = "-" * 50


class ModelEvaluator:
    """Evaluates model predictions with standard classification metrics."""

    def __init__(self):
        self.train_metrics: Dict[str, float] = {}
        self.test_metrics: Dict = {}

    @staticmethod
    def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                         y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="weighted"),
            "recall": recall_score(y_true, y_pred, average="weighted"),
            "f1": f1_score(y_true, y_pred, average="weighted"),
        }
        if y_proba is not None:
            metrics["auc"] = roc_auc_score(y_true, y_proba)
        return metrics

    def evaluate(self, y_train: np.ndarray, y_train_pred: np.ndarray,
                 y_test: np.ndarray, y_test_pred: np.ndarray,
                 y_train_proba: Optional[np.ndarray] = None,
                 y_test_proba: Optional[np.ndarray] = None) -> dict:
        self.train_metrics = self._compute_metrics(y_train, y_train_pred, y_train_proba)
        self.test_metrics = self._compute_metrics(y_test, y_test_pred, y_test_proba)
        self.test_metrics["confusion_matrix"] = confusion_matrix(y_test, y_test_pred)
        return self.test_metrics

    def log_report(self, algorithm: str,
                   cv_scores: Optional[np.ndarray] = None,
                   oob_score: Optional[float] = None):
        logger.info(SEP)
        logger.info("  %s", algorithm)
        logger.info(SEP)

        has_auc = "auc" in self.test_metrics
        display_metrics = ["accuracy", "precision", "recall", "f1"]
        if has_auc:
            display_metrics.append("auc")

        logger.info("  %-12s %7s  %7s  %7s", "", "Train", "Test", "Gap")
        logger.info("  %s", "-" * 38)
        for metric in display_metrics:
            tr = self.train_metrics.get(metric, 0.0)
            te = self.test_metrics.get(metric, 0.0)
            logger.info("  %-12s %7.4f  %7.4f  %+7.4f", metric, tr, te, tr - te)

        f1_gap = self.train_metrics["f1"] - self.test_metrics["f1"]
        if f1_gap > 0.05:
            logger.info("  ! Train/test F1 gap is %.2f%% — possible overfitting", f1_gap * 100)

        if oob_score is not None or cv_scores is not None:
            logger.info("  Validation:")
        if oob_score is not None:
            logger.info("    OOB:     %.4f", oob_score)
        if cv_scores is not None:
            logger.info("    CV mean: %.4f  (+/- %.4f)", cv_scores.mean(), cv_scores.std())
            folds = "  ".join(f"{s:.4f}" for s in cv_scores)
            logger.info("    Folds:   %s", folds)

    @staticmethod
    def log_leaderboard(results: List[dict]):
        has_auc = "auc" in results[0]
        sort_key = "auc" if has_auc else "f1"
        ranked = sorted(results, key=lambda r: r.get(sort_key, 0), reverse=True)

        logger.info("=" * 66)
        logger.info("  MODEL LEADERBOARD (ranked by %s)", sort_key.upper())
        logger.info("=" * 66)

        if has_auc:
            logger.info("  %-4s %-22s %8s  %8s  %8s", "#", "Model", "Accuracy", "F1", "AUC")
        else:
            logger.info("  %-4s %-22s %8s  %8s", "#", "Model", "Accuracy", "F1")
        logger.info("  %s", "-" * 56)

        for i, r in enumerate(ranked, 1):
            marker = " *" if i == 1 else ""
            if has_auc:
                logger.info("  %-4d %-22s %8.4f  %8.4f  %8.4f%s",
                            i, r["algorithm"], r["accuracy"], r["f1"], r["auc"], marker)
            else:
                logger.info("  %-4d %-22s %8.4f  %8.4f%s",
                            i, r["algorithm"], r["accuracy"], r["f1"], marker)

        logger.info("  * = best model")
        logger.info("=" * 66)
