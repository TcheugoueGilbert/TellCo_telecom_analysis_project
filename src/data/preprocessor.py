"""
Data preprocessing and cleaning utilities.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ..utils.logger import LoggerMixin
from ..utils.metrics import track_performance


class MissingValueHandler(BaseEstimator, TransformerMixin):
    """
    Handle missing values with configurable strategies.
    """

    def __init__(self, numeric_strategy: str = "mean", categorical_strategy: str = "mode"):
        """
        Initialize missing value handler.

        Args:
            numeric_strategy: Strategy for numeric columns ('mean', 'median', 'constant')
            categorical_strategy: Strategy for categorical columns ('mode', 'constant')
        """
        self.numeric_strategy = numeric_strategy
        self.categorical_strategy = categorical_strategy
        self.numeric_imputer = None
        self.categorical_imputer = None
        self.numeric_columns = []
        self.categorical_columns = []

    def fit(self, X: pd.DataFrame, y=None):
        """Fit imputers on the data."""
        self.numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

        if self.numeric_columns:
            self.numeric_imputer = SimpleImputer(strategy=self.numeric_strategy)
            self.numeric_imputer.fit(X[self.numeric_columns])

        if self.categorical_columns:
            strategy = (
                "most_frequent"
                if self.categorical_strategy == "mode"
                else self.categorical_strategy
            )
            self.categorical_imputer = SimpleImputer(strategy=strategy, fill_value="unknown")
            self.categorical_imputer.fit(X[self.categorical_columns])

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data by imputing missing values."""
        X = X.copy()

        if self.numeric_columns:
            X[self.numeric_columns] = self.numeric_imputer.transform(X[self.numeric_columns])

        if self.categorical_columns:
            X[self.categorical_columns] = self.categorical_imputer.transform(
                X[self.categorical_columns]
            )

        return X


class OutlierHandler(BaseEstimator, TransformerMixin):
    """
    Handle outliers using IQR method.
    """

    def __init__(self, method: str = "iqr", threshold: float = 1.5):
        """
        Initialize outlier handler.

        Args:
            method: Method to handle outliers ('iqr', 'zscore')
            threshold: Threshold for outlier detection
        """
        self.method = method
        self.threshold = threshold
        self.bounds = {}

    def fit(self, X: pd.DataFrame, y=None):
        """Calculate bounds for outlier detection."""
        for col in X.select_dtypes(include=[np.number]).columns:
            if self.method == "iqr":
                Q1 = X[col].quantile(0.25)
                Q3 = X[col].quantile(0.75)
                IQR = Q3 - Q1
                self.bounds[col] = {
                    "lower": Q1 - self.threshold * IQR,
                    "upper": Q3 + self.threshold * IQR,
                }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Cap outliers to bounds."""
        X = X.copy()

        for col, bounds in self.bounds.items():
            X[col] = X[col].clip(bounds["lower"], bounds["upper"])

        return X


class MeanModeCleaner(BaseEstimator, TransformerMixin):
    """
    Replace missing values and IQR outliers by the column mean (numeric) or mode
    (categorical), as required by the 10 Academy brief.

    The replacement mean is computed on the *inlier, non-missing* values of each
    column so that extreme observations do not contaminate the imputed value.
    """

    def __init__(
        self,
        columns=None,
        categorical=None,
        iqr_factor: float = 1.5,
        categorical_fill=None,
    ):
        self.columns = columns
        self.categorical = categorical
        self.iqr_factor = iqr_factor
        self.categorical_fill = categorical_fill  # None -> use the mode

    def fit(self, X: pd.DataFrame, y=None):
        self.numeric_ = list(
            self.columns
            if self.columns is not None
            else X.select_dtypes(include=[np.number]).columns
        )
        self.categorical_ = list(self.categorical or [])
        self.bounds_, self.fill_ = {}, {}
        for col in self.numeric_:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - self.iqr_factor * iqr, q3 + self.iqr_factor * iqr
            inliers = X[col][(X[col] >= lo) & (X[col] <= hi)]
            self.bounds_[col] = (lo, hi)
            self.fill_[col] = inliers.mean() if len(inliers) else X[col].mean()
        for col in self.categorical_:
            mode = X[col].mode(dropna=True)
            if self.categorical_fill is not None:
                self.fill_[col] = self.categorical_fill
            else:
                self.fill_[col] = mode.iat[0] if len(mode) else "unknown"
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        self.report_ = {}
        for col in self.numeric_:
            lo, hi = self.bounds_[col]
            X[col] = X[col].astype("float64")
            bad = X[col].isna() | (X[col] < lo) | (X[col] > hi)
            self.report_[col] = {
                "missing": int(X[col].isna().sum()),
                "outliers": int((bad & X[col].notna()).sum()),
            }
            X.loc[bad, col] = self.fill_[col]
        for col in self.categorical_:
            self.report_[col] = {"missing": int(X[col].isna().sum()), "outliers": 0}
            X[col] = X[col].fillna(self.fill_[col])
        return X


def build_cleaning_pipeline(
    numeric_columns, categorical_columns=None, categorical_fill=None
) -> Pipeline:
    """Return the sklearn pipeline used by the end-to-end analysis.

    ``categorical_fill=None`` imputes categoricals with the mode (brief default);
    pass e.g. ``"Unknown"`` to keep missing categories explicit.
    """
    return Pipeline(
        [
            (
                "clean",
                MeanModeCleaner(
                    numeric_columns,
                    categorical_columns or [],
                    categorical_fill=categorical_fill,
                ),
            )
        ]
    )


class DataPreprocessor(LoggerMixin):
    """
    Main data preprocessing pipeline.
    """

    def __init__(self):
        """Initialize preprocessor with pipeline."""
        self.pipeline = Pipeline(
            [
                ("missing_values", MissingValueHandler()),
                ("outliers", OutlierHandler()),
            ]
        )
        self.scaler = RobustScaler()  # More robust to outliers

    @track_performance
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform the data.

        Args:
            df: Input DataFrame

        Returns:
            Preprocessed DataFrame
        """
        self.logger.info("Starting data preprocessing...")

        # Handle non-numeric columns
        df_processed = self.pipeline.fit_transform(df)

        # Scale numeric columns
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        df_processed[numeric_cols] = self.scaler.fit_transform(df_processed[numeric_cols])

        self.logger.info("Preprocessing completed")
        return df_processed

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted pipeline."""
        df_processed = self.pipeline.transform(df)
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        df_processed[numeric_cols] = self.scaler.transform(df_processed[numeric_cols])
        return df_processed

    def get_preprocessing_info(self) -> dict:
        """Get information about preprocessing steps."""
        return {
            "has_missing_handler": hasattr(
                self.pipeline.named_steps["missing_values"], "numeric_imputer"
            ),
            "has_outlier_handler": True,
            "scaler_type": "RobustScaler",
        }
