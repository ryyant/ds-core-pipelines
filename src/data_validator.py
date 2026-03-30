import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

SEP = "-" * 50


class ValidationError(Exception):
    """Raised when data fails a blocking validation check."""


class DataValidator:
    """Validates data quality, schema, and distribution between pipeline stages.

    Runs between extraction and processing to catch data issues early.
    Checks are split into blocking (raise on failure) and advisory (warn only).
    """

    def __init__(self, config: dict):
        v = config.get("validation", {})
        self.enabled = v.get("enabled", True)
        self.target_column = config["data"].get("target_column", "") or "target"

        self.null_threshold = v.get("null_threshold", 0.5)
        self.duplicate_threshold = v.get("duplicate_threshold", 0.1)
        self.constant_threshold = v.get("constant_threshold", 0.99)
        self.leakage_threshold = v.get("leakage_threshold", 0.95)
        self.drift_p_value = v.get("drift_p_value", 0.01)
        self.expected_columns: Optional[List[str]] = v.get("expected_columns")
        self.min_rows = v.get("min_rows", 50)
        self.block_on_failure = v.get("block_on_failure", False)

        self.warnings: List[str] = []
        self.errors: List[str] = []

    def validate(
        self, df: pd.DataFrame, reference_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        if not self.enabled:
            return df

        self.warnings.clear()
        self.errors.clear()

        logger.info(SEP)
        logger.info("  DATA VALIDATION")
        logger.info(SEP)

        self._check_row_count(df)
        self._check_schema(df)
        self._check_nulls(df)
        self._check_duplicates(df)
        self._check_constant_columns(df)
        self._check_target_integrity(df)
        self._check_target_leakage(df)

        if reference_df is not None:
            self._check_drift(df, reference_df)

        self._log_summary()

        if self.errors and self.block_on_failure:
            raise ValidationError(
                f"Data validation failed with {len(self.errors)} error(s). "
                "Set validation.block_on_failure=false to continue with warnings."
            )

        return df

    def _check_row_count(self, df: pd.DataFrame):
        if len(df) < self.min_rows:
            msg = f"Dataset has only {len(df)} rows (minimum: {self.min_rows})"
            self.errors.append(msg)
            logger.warning("  FAIL  %s", msg)
        else:
            logger.info("  OK    Row count: %d (min: %d)", len(df), self.min_rows)

    def _check_schema(self, df: pd.DataFrame):
        if self.expected_columns is None:
            logger.info("  SKIP  Schema check (no expected_columns configured)")
            return

        expected = set(self.expected_columns)
        actual = set(df.columns)
        missing = expected - actual
        extra = actual - expected

        if missing:
            msg = f"Missing expected columns: {sorted(missing)}"
            self.errors.append(msg)
            logger.warning("  FAIL  %s", msg)
        if extra:
            msg = f"Unexpected columns found: {sorted(extra)}"
            self.warnings.append(msg)
            logger.warning("  WARN  %s", msg)
        if not missing and not extra:
            logger.info("  OK    Schema matches (%d columns)", len(expected))

    def _check_nulls(self, df: pd.DataFrame):
        null_fractions = df.isnull().mean()
        high_null = null_fractions[null_fractions > self.null_threshold]

        if high_null.empty:
            total_pct = df.isnull().mean().mean() * 100
            logger.info("  OK    Nulls within threshold (overall: %.1f%%)", total_pct)
            return

        for col, frac in high_null.items():
            msg = f"Column '{col}' is {frac:.0%} null (threshold: {self.null_threshold:.0%})"
            self.warnings.append(msg)
            logger.warning("  WARN  %s", msg)

    def _check_duplicates(self, df: pd.DataFrame):
        n_dupes = df.duplicated().sum()
        dupe_frac = n_dupes / len(df) if len(df) > 0 else 0

        if dupe_frac > self.duplicate_threshold:
            msg = (
                f"{n_dupes} duplicate rows ({dupe_frac:.1%}) "
                f"exceeds threshold ({self.duplicate_threshold:.0%})"
            )
            self.warnings.append(msg)
            logger.warning("  WARN  %s", msg)
        else:
            logger.info("  OK    Duplicates: %d (%.1f%%)", n_dupes, dupe_frac * 100)

    def _check_constant_columns(self, df: pd.DataFrame):
        constant_cols = []
        for col in df.columns:
            if col == self.target_column:
                continue
            top_freq = df[col].value_counts(normalize=True).iloc[0]
            if top_freq >= self.constant_threshold:
                constant_cols.append((col, top_freq))

        if constant_cols:
            for col, freq in constant_cols:
                msg = f"Column '{col}' is near-constant ({freq:.1%} single value)"
                self.warnings.append(msg)
                logger.warning("  WARN  %s", msg)
        else:
            logger.info("  OK    No near-constant columns (threshold: %.0f%%)",
                        self.constant_threshold * 100)

    def _check_target_integrity(self, df: pd.DataFrame):
        target = self.target_column
        if target not in df.columns:
            msg = f"Target column '{target}' not found in data"
            self.errors.append(msg)
            logger.warning("  FAIL  %s", msg)
            return

        null_count = df[target].isnull().sum()
        if null_count > 0:
            msg = f"Target column has {null_count} null values"
            self.errors.append(msg)
            logger.warning("  FAIL  %s", msg)

        n_classes = df[target].nunique()
        if n_classes < 2:
            msg = f"Target has only {n_classes} unique value(s) — cannot train a classifier"
            self.errors.append(msg)
            logger.warning("  FAIL  %s", msg)
        else:
            logger.info("  OK    Target '%s': %d classes, 0 nulls", target, n_classes)

    def _check_target_leakage(self, df: pd.DataFrame):
        target = self.target_column
        if target not in df.columns:
            return

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [c for c in numeric_cols if c != target]

        if not feature_cols:
            return

        leaky = []
        for col in feature_cols:
            corr = df[col].corr(df[target])
            if abs(corr) >= self.leakage_threshold:
                leaky.append((col, corr))

        if leaky:
            for col, corr in leaky:
                msg = (
                    f"Possible target leakage: '{col}' has {corr:.3f} correlation "
                    f"with target (threshold: {self.leakage_threshold})"
                )
                self.warnings.append(msg)
                logger.warning("  WARN  %s", msg)
        else:
            logger.info("  OK    No target leakage detected (threshold: %.2f)",
                        self.leakage_threshold)

    def _check_drift(self, df: pd.DataFrame, reference_df: pd.DataFrame):
        """Kolmogorov-Smirnov test for distribution drift on numeric features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        ref_numeric = reference_df.select_dtypes(include=[np.number]).columns.tolist()
        shared = [c for c in numeric_cols if c in ref_numeric and c != self.target_column]

        if not shared:
            logger.info("  SKIP  Drift check (no shared numeric columns)")
            return

        drifted = []
        for col in shared:
            stat, p_value = stats.ks_2samp(
                reference_df[col].dropna(), df[col].dropna()
            )
            if p_value < self.drift_p_value:
                drifted.append((col, stat, p_value))

        if drifted:
            for col, stat, p in drifted:
                msg = (
                    f"Distribution drift in '{col}': "
                    f"KS={stat:.4f}, p={p:.2e} (threshold: {self.drift_p_value})"
                )
                self.warnings.append(msg)
                logger.warning("  WARN  %s", msg)
        else:
            logger.info("  OK    No distribution drift detected across %d features", len(shared))

    def _log_summary(self):
        total = len(self.errors) + len(self.warnings)
        if total == 0:
            logger.info(SEP)
            logger.info("  VALIDATION PASSED — all checks OK")
            logger.info(SEP)
        else:
            logger.info(SEP)
            logger.info("  VALIDATION COMPLETE — %d error(s), %d warning(s)",
                        len(self.errors), len(self.warnings))
            logger.info(SEP)
