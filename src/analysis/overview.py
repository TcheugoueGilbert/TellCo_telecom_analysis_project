"""
Data overview and exploratory analysis (Task 2 of the 10 Academy brief).
"""

from typing import List

import numpy as np
import pandas as pd

from ..utils.logger import LoggerMixin

APP_COLUMNS = [
    "social_media_data",
    "google_data",
    "email_data",
    "youtube_data",
    "netflix_data",
    "gaming_data",
    "other_data",
]


class OverviewAnalysis(LoggerMixin):
    """Handset overview, per-user aggregation and univariate/bivariate EDA."""

    def get_basic_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``describe()`` for the numeric columns."""
        return df.describe()

    # ---- handsets -----------------------------------------------------
    @staticmethod
    def top_handsets(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
        """Top ``n`` handset models by number of distinct subscribers."""
        out = (
            df.dropna(subset=["handset_type"])
            .groupby("handset_type")["msisdn"]
            .nunique()
            .nlargest(n)
            .rename("users")
            .reset_index()
        )
        return out

    @staticmethod
    def top_manufacturers(df: pd.DataFrame, n: int = 3) -> pd.DataFrame:
        """Top ``n`` handset manufacturers by number of distinct subscribers."""
        return (
            df.dropna(subset=["handset_manufacturer"])
            .groupby("handset_manufacturer")["msisdn"]
            .nunique()
            .nlargest(n)
            .rename("users")
            .reset_index()
        )

    def top_handsets_per_manufacturer(
        self, df: pd.DataFrame, n_manufacturers: int = 3, n_handsets: int = 5
    ) -> pd.DataFrame:
        """Top handsets within each of the top manufacturers."""
        frames = []
        for maker in self.top_manufacturers(df, n_manufacturers)["handset_manufacturer"]:
            sub = df[df["handset_manufacturer"] == maker]
            top = (
                sub.groupby("handset_type")["msisdn"]
                .nunique()
                .nlargest(n_handsets)
                .rename("users")
                .reset_index()
            )
            top.insert(0, "handset_manufacturer", maker)
            frames.append(top)
        return pd.concat(frames, ignore_index=True)

    # ---- per-user aggregation (Task 2.1) -------------------------------
    @staticmethod
    def aggregate_user_behaviour(df: pd.DataFrame) -> pd.DataFrame:
        """Sessions, duration, DL, UL and per-application volume per MSISDN."""
        agg = {
            "sessions": ("bearer_id", "size"),
            "duration_ms": ("dur", "sum"),
            "total_dl": ("total_dl", "sum"),
            "total_ul": ("total_ul", "sum"),
            "total_data": ("total_data", "sum"),
        }
        for col in APP_COLUMNS:
            agg[col] = (col, "sum")
        return df.groupby("msisdn").agg(**agg).reset_index()

    # ---- univariate ------------------------------------------------------
    @staticmethod
    def dispersion(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """Non-graphical univariate analysis: dispersion parameters."""
        rows = []
        for col in columns:
            s = df[col].astype(float)
            q1, q3 = s.quantile([0.25, 0.75])
            rows.append(
                {
                    "variable": col,
                    "mean": s.mean(),
                    "median": s.median(),
                    "std": s.std(),
                    "variance": s.var(),
                    "range": s.max() - s.min(),
                    "iqr": q3 - q1,
                    "cv": s.std() / s.mean() if s.mean() else np.nan,
                    "skewness": s.skew(),
                    "kurtosis": s.kurt(),
                }
            )
        return pd.DataFrame(rows).set_index("variable")

    # ---- bivariate --------------------------------------------------------
    @staticmethod
    def app_vs_total(df: pd.DataFrame) -> pd.DataFrame:
        """Pearson and Spearman correlation of each app with total volume."""
        rows = []
        for col in APP_COLUMNS:
            rows.append(
                {
                    "application": col.replace("_data", ""),
                    "pearson": df[col].corr(df["total_data"]),
                    "spearman": df[col].corr(df["total_data"], method="spearman"),
                }
            )
        return pd.DataFrame(rows).sort_values("pearson", ascending=False)

    # ---- deciles (variable transformation) -----------------------------------
    @staticmethod
    def duration_deciles(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
        """Segment users into duration deciles; return the top ``top_n`` classes.

        Decile 10 is the group with the longest total session duration.
        """
        work = df[["msisdn", "duration_ms", "total_data"]].copy()
        # rank first so that ties (e.g. mean-imputed durations) cannot collapse deciles
        work["decile"] = pd.qcut(work["duration_ms"].rank(method="first"), 10, labels=False) + 1
        top = work[work["decile"] > work["decile"].max() - top_n]
        return (
            top.groupby("decile")
            .agg(
                users=("msisdn", "count"),
                total_duration_ms=("duration_ms", "sum"),
                total_data=("total_data", "sum"),
            )
            .reset_index()
            .sort_values("decile", ascending=False)
        )
