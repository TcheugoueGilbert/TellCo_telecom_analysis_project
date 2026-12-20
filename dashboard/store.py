"""Read-only access to the feature store (SQL tables written by the pipeline)."""

import os
from typing import Dict, Optional

import pandas as pd
from sqlalchemy import create_engine, inspect

REQUIRED_TABLES = [
    "user_behaviour",
    "user_engagement",
    "user_experience",
    "user_scores",
    "rpt_top_handsets",
    "rpt_top_manufacturers",
    "rpt_top_handsets_per_manufacturer",
    "rpt_app_totals",
    "rpt_correlation",
    "rpt_pca_variance",
    "rpt_pca_loadings",
    "rpt_duration_deciles",
    "rpt_dispersion",
    "rpt_app_vs_total",
    "rpt_engagement_cluster_stats",
    "rpt_engagement_elbow",
    "rpt_top10_engagement",
    "rpt_top10_per_app",
    "rpt_experience_cluster_stats",
    "rpt_handset_experience",
    "rpt_experience_top_bottom_freq",
    "rpt_satisfaction_cluster_agg",
    "rpt_top10_satisfied",
    "rpt_regression_metrics",
    "rpt_regression_importance",
    "rpt_regression_curves",
    "rpt_cleaning_report",
]


def default_db_url() -> str:
    return os.getenv("DB_CONNECTION_STRING", "sqlite:///tellco.db")


def missing_tables(db_url: Optional[str] = None) -> list:
    """Names of required tables that are not (yet) in the database."""
    engine = create_engine(db_url or default_db_url())
    present = set(inspect(engine).get_table_names())
    return [t for t in REQUIRED_TABLES if t not in present]


def load_store(db_url: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Load all feature-store tables; keys drop the ``rpt_`` prefix."""
    engine = create_engine(db_url or default_db_url())
    return {t.replace("rpt_", "", 1): pd.read_sql_table(t, engine) for t in REQUIRED_TABLES}
