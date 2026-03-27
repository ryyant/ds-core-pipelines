import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

TOP_N = 15


class Visualizer:
    """Generates consolidated comparison plots."""

    def __init__(self, output_dir: str = "plots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _save(self, fig, name: str):
        path = os.path.join(self.output_dir, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved plot: %s", path)

    @staticmethod
    def _get_importances(model) -> Optional[np.ndarray]:
        """Extract feature importances from any supported model type."""
        if hasattr(model, "feature_importances_"):
            return model.feature_importances_
        if hasattr(model, "coef_"):
            coef = np.array(model.coef_)
            return np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef).flatten()
        return None

    # ===== MODEL EVALUATION PLOTS =====

    def plot_evaluation_grid(self, model_data: List[dict]):
        """Confusion matrices (top row) + ROC curves (bottom row) for all models."""
        n = len(model_data)
        is_binary = len(np.unique(model_data[0]["y_test"])) == 2
        rows = 2 if is_binary else 1

        fig, axes = plt.subplots(rows, n, figsize=(5 * n, 5 * rows))
        axes = np.atleast_2d(axes) if rows == 1 else axes
        if n == 1:
            axes = axes.reshape(rows, 1)

        for col, data in enumerate(model_data):
            ax_cm = axes[0, col]
            ConfusionMatrixDisplay.from_predictions(
                data["y_test"], data["y_pred"], ax=ax_cm, cmap="Blues", colorbar=False
            )
            ax_cm.set_title(data["algorithm"], fontsize=13, fontweight="bold")
            if col > 0:
                ax_cm.set_ylabel("")

            if is_binary:
                ax_roc = axes[1, col]
                self._plot_roc(data, ax_roc)
                ax_roc.set_title("")
                if col == 0:
                    ax_roc.set_ylabel("ROC Curve")

        fig.suptitle("Model Evaluation", fontsize=15, fontweight="bold", y=1.02)
        fig.tight_layout()
        self._save(fig, "evaluation_grid")

    def _plot_roc(self, data: dict, ax):
        """Plot a single ROC curve, handling models with and without predict_proba."""
        try:
            RocCurveDisplay.from_estimator(data["model"], data["X_test"], data["y_test"], ax=ax)
        except Exception:
            model = data["model"]
            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(data["X_test"])[:, 1]
            else:
                scores = model.decision_function(data["X_test"])
            RocCurveDisplay.from_predictions(data["y_test"], scores, ax=ax)

    def plot_feature_importance(self, model_data: List[dict], feature_names: List[str]):
        """Feature importances for all models that support it, side by side."""
        plottable = []
        for data in model_data:
            importances = self._get_importances(data["model"])
            if importances is not None:
                plottable.append((data["algorithm"], importances))

        if not plottable:
            return

        n = len(plottable)
        fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
        if n == 1:
            axes = [axes]

        for ax, (algorithm, importances) in zip(axes, plottable):
            indices = np.argsort(importances)[-TOP_N:]
            ax.barh(range(len(indices)), importances[indices], color="steelblue")
            ax.set_yticks(range(len(indices)))
            ax.set_yticklabels([feature_names[i] for i in indices])
            label = "Importance" if hasattr(self, "_tree") else "Importance (|coef|)"
            ax.set_xlabel(label)
            ax.set_title(algorithm, fontsize=13, fontweight="bold")

        fig.suptitle(f"Top {TOP_N} Feature Importances", fontsize=15, fontweight="bold", y=1.02)
        fig.tight_layout()
        self._save(fig, "feature_importance")

    def plot_model_comparison(self, results: List[dict]):
        """Bar chart comparing metrics across all models."""
        if len(results) < 2:
            return

        algorithms = [r["algorithm"] for r in results]
        metrics = ["accuracy", "precision", "recall", "f1"]
        if "auc" in results[0]:
            metrics.append("auc")

        x = np.arange(len(algorithms))
        width = 0.8 / len(metrics)
        fig, ax = plt.subplots(figsize=(10, 5))

        for i, metric in enumerate(metrics):
            values = [r[metric] for r in results]
            ax.bar(x + i * width, values, width, label=metric)

        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels(algorithms)
        ax.set_ylim(0.85, 1.0)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison")
        ax.legend()
        self._save(fig, "model_comparison")

    # ===== EDA PLOTS =====

    def plot_eda(self, eda_report: Dict):
        """Dispatch EDA plots based on feature-count tier."""
        tier = eda_report["tier"]
        df = eda_report["df"]
        feature_cols = eda_report["feature_cols"]
        target_col = eda_report["target_col"]

        if tier == "small":
            self._plot_distributions(df, feature_cols, target_col)
        elif tier == "medium":
            self._plot_correlation_heatmap(df, feature_cols)
            self._plot_distributions(df, feature_cols, target_col)
        else:
            self._plot_correlation_heatmap(df, feature_cols)
            self._plot_null_heatmap(df)
            self._plot_pca(df, feature_cols, target_col)

    def _plot_distributions(self, df: pd.DataFrame, feature_cols: List[str], target_col: str):
        """Histograms + box plots per feature, colored by target class."""
        cols = feature_cols[:20]
        n = len(cols)
        has_target = target_col in df.columns
        classes = sorted(df[target_col].unique()) if has_target else [None]

        fig, axes = plt.subplots(n, 2, figsize=(12, 2.5 * n))
        if n == 1:
            axes = axes.reshape(1, -1)

        for i, col in enumerate(cols):
            ax_hist, ax_box = axes[i, 0], axes[i, 1]

            if has_target:
                for cls in classes:
                    ax_hist.hist(df[df[target_col] == cls][col].dropna(),
                                 bins=25, alpha=0.6, label=f"class {cls}")
                ax_hist.legend(fontsize=7)
                groups = [df[df[target_col] == cls][col].dropna().values for cls in classes]
                ax_box.boxplot(groups, labels=[f"class {c}" for c in classes])
            else:
                ax_hist.hist(df[col].dropna(), bins=25, alpha=0.7, color="steelblue")
                ax_box.boxplot(df[col].dropna().values)

            ax_hist.set_title(col, fontsize=10, fontweight="bold")
            ax_hist.set_ylabel("Count")
            ax_box.set_title(col, fontsize=10, fontweight="bold")

        fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
        fig.tight_layout()
        self._save(fig, "eda_distributions")

    def _plot_correlation_heatmap(self, df: pd.DataFrame, feature_cols: List[str]):
        """Correlation heatmap, truncated to top 30 features by variance."""
        cols = feature_cols
        if len(cols) > 30:
            cols = df[cols].var().nlargest(30).index.tolist()

        corr = df[cols].corr()
        size = max(8, len(cols) * 0.4)
        fig, ax = plt.subplots(figsize=(size, size * 0.85))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_yticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=90, fontsize=7)
        ax.set_yticklabels(cols, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Correlation Heatmap", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save(fig, "eda_correlation")

    def _plot_null_heatmap(self, df: pd.DataFrame):
        """Null-value heatmap for 50+ feature datasets."""
        if not df.isnull().any().any():
            logger.info("No missing values — skipping null heatmap")
            return

        fig, ax = plt.subplots(figsize=(max(10, df.shape[1] * 0.2), 6))
        ax.imshow(df.isnull().values.T, cmap="Greys", aspect="auto", interpolation="nearest")
        ax.set_yticks(range(df.shape[1]))
        ax.set_yticklabels(df.columns, fontsize=6)
        ax.set_xlabel("Sample index")
        ax.set_title("Missing Value Heatmap (white = missing)", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save(fig, "eda_nulls")

    def _plot_pca(self, df: pd.DataFrame, feature_cols: List[str], target_col: str):
        """PCA 2D scatter + cumulative variance plot."""
        X = df[feature_cols].dropna()
        y = df.loc[X.index, target_col] if target_col in df.columns else None
        X_scaled = StandardScaler().fit_transform(X)

        pca = PCA().fit(X_scaled)
        X_2d = pca.transform(X_scaled)[:, :2]
        cumulative = np.cumsum(pca.explained_variance_ratio_)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        if y is not None:
            for cls in sorted(y.unique()):
                mask = y.values == cls
                ax1.scatter(X_2d[mask, 0], X_2d[mask, 1], alpha=0.5, s=15, label=f"class {cls}")
            ax1.legend()
        else:
            ax1.scatter(X_2d[:, 0], X_2d[:, 1], alpha=0.5, s=15)
        ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax1.set_title("PCA — 2D Projection")

        ax2.plot(range(1, len(cumulative) + 1), cumulative, "o-", markersize=3)
        ax2.axhline(0.95, color="red", linestyle="--", alpha=0.7, label="95% threshold")
        ax2.axhline(0.90, color="orange", linestyle="--", alpha=0.7, label="90% threshold")
        ax2.set_xlabel("Number of Components")
        ax2.set_ylabel("Cumulative Variance Explained")
        ax2.set_title("PCA — Variance Explained")
        ax2.legend()

        fig.suptitle("PCA Analysis", fontsize=14, fontweight="bold")
        fig.tight_layout()
        self._save(fig, "eda_pca")
