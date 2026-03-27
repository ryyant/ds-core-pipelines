import logging
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

SEP = "-" * 50


class EDAAnalyzer:
    """Scale-aware Exploratory Data Analysis.

    Adapts analysis depth based on feature count:
      <=10  : Individual distributions (histograms, box plots)
      11-50 : Bivariate relationships (correlation heatmap, scatter matrix)
      50+   : Global structure (PCA, null heatmap, variance thresholds)
    """

    def __init__(self, target_column: str = "target"):
        self.target_column = target_column
        self.report: Dict = {}

    def analyze(self, df: pd.DataFrame) -> Dict:
        target_col = self.target_column if self.target_column in df.columns else "target"
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c != target_col]
        n_features = len(feature_cols)

        self._log_overview(df, target_col, n_features)
        self._log_missing_summary(df)
        self._log_class_balance(df, target_col)
        self._log_basic_stats(df, feature_cols)

        if n_features <= 10:
            tier = "small"
            logger.info("EDA tier: SMALL (<=10 features) — individual distributions")
        elif n_features <= 50:
            tier = "medium"
            logger.info("EDA tier: MEDIUM (11-50 features) — bivariate relationships")
        else:
            tier = "large"
            logger.info("EDA tier: LARGE (50+ features) — global structure")
            self._log_low_variance(df, feature_cols)
            self._log_pca_summary(df, feature_cols)

        self.report = {
            "tier": tier,
            "n_features": n_features,
            "feature_cols": feature_cols,
            "target_col": target_col,
            "df": df,
        }
        return self.report

    def _log_overview(self, df: pd.DataFrame, target_col: str, n_features: int):
        logger.info(SEP)
        logger.info("  EXPLORATORY DATA ANALYSIS")
        logger.info(SEP)
        logger.info("  Shape:       %d rows x %d columns", df.shape[0], df.shape[1])
        logger.info("  Features:    %d numeric", n_features)
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        cat_cols = [c for c in cat_cols if c != target_col]
        if cat_cols:
            preview = ", ".join(cat_cols[:5])
            suffix = "..." if len(cat_cols) > 5 else ""
            logger.info("  Categorical: %d (%s%s)", len(cat_cols), preview, suffix)
        logger.info("  Target:      '%s'", target_col)

    def _log_missing_summary(self, df: pd.DataFrame):
        missing = df.isnull().sum()
        total_missing = missing.sum()
        if total_missing == 0:
            logger.info("  Missing:     None")
            return

        cols_with_missing = missing[missing > 0].sort_values(ascending=False)
        pct = total_missing / (df.shape[0] * df.shape[1]) * 100
        logger.info("  Missing:     %d (%.1f%% of all cells)", total_missing, pct)
        for col, count in cols_with_missing.head(10).items():
            logger.info("    %-28s %5d  %5.1f%%", col, count, count / len(df) * 100)
        if len(cols_with_missing) > 10:
            logger.info("    ... and %d more columns", len(cols_with_missing) - 10)

    def _log_class_balance(self, df: pd.DataFrame, target_col: str):
        if target_col not in df.columns:
            return

        counts = df[target_col].value_counts()
        total = len(df)
        logger.info("  Class balance:")
        for cls, count in counts.items():
            bar = "\u2588" * int(count / total * 30)
            logger.info("    class %s: %5d (%5.1f%%) %s", cls, count, count / total * 100, bar)

        ratio = counts.min() / counts.max()
        if ratio < 0.5:
            logger.info("  ! Imbalanced (minority/majority ratio: %.2f)", ratio)

    def _log_basic_stats(self, df: pd.DataFrame, feature_cols: List[str]):
        stats = df[feature_cols].describe().T
        logger.info("  Top features by std:")
        logger.info("  %-28s %10s %10s %10s %10s", "Feature", "Mean", "Std", "Min", "Max")
        logger.info("  %s", "-" * 70)
        for name, row in stats.nlargest(10, "std").iterrows():
            logger.info("  %-28s %10.2f %10.2f %10.2f %10.2f",
                        str(name), row["mean"], row["std"], row["min"], row["max"])

    def _log_low_variance(self, df: pd.DataFrame, feature_cols: List[str]):
        variances = df[feature_cols].var()
        threshold = variances.quantile(0.05)
        low_var = variances[variances <= threshold].sort_values()

        if low_var.empty:
            return

        logger.info("  Low-variance features (bottom 5%%):")
        for name, var in low_var.items():
            logger.info("    %-28s  variance=%.6f", str(name), var)
        logger.info("  Consider dropping these — they carry little signal")

    def _log_pca_summary(self, df: pd.DataFrame, feature_cols: List[str]):
        X = df[feature_cols].dropna()
        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA().fit(X_scaled)
        cumulative = np.cumsum(pca.explained_variance_ratio_)

        n_90 = int(np.searchsorted(cumulative, 0.90)) + 1
        n_95 = int(np.searchsorted(cumulative, 0.95)) + 1

        logger.info("  PCA variance summary:")
        logger.info("    90%% variance: %d / %d components", n_90, len(feature_cols))
        logger.info("    95%% variance: %d / %d components", n_95, len(feature_cols))
        logger.info("    Top 5 explain: %.1f%%", cumulative[4] * 100)
