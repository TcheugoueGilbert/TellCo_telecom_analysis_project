"""
Data loading and extraction utilities.
"""

from typing import Optional

import pandas as pd

from ..utils.logger import LoggerMixin
from ..utils.metrics import track_performance
from .database import DatabaseManager


class DataLoader(LoggerMixin):
    """
    Handle data loading from various sources.
    """

    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        """
        Initialize data loader.

        Args:
            db_manager: Database manager instance
        """
        self.db_manager = db_manager or DatabaseManager()

    @track_performance
    def load_telecom_data(self, table_name: str = "xdr_data") -> pd.DataFrame:
        """
        Load telecom data from database.

        Args:
            table_name: Name of the source table

        Returns:
            DataFrame with telecom data
        """
        self.logger.info(f"Loading data from {table_name}...")

        try:
            df = self.db_manager.load_table(table_name)
            self.logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")
            return df
        except Exception as e:
            self.logger.error(f"Failed to load data: {e}")
            raise

    def load_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            file_path: Path to CSV file

        Returns:
            DataFrame with data
        """
        self.logger.info(f"Loading CSV from {file_path}...")

        df = pd.read_csv(file_path)
        self.logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")
        return df

    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """
        Get summary statistics for loaded data.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with data summary
        """
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "memory_usage": df.memory_usage(deep=True).sum() / 1024 / 1024,  # MB
            "missing_values": df.isnull().sum().sum(),
            "duplicate_rows": df.duplicated().sum(),
            "column_types": df.dtypes.to_dict(),
        }
