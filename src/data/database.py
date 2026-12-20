"""
Database connection and operations.
"""

from contextlib import contextmanager
from typing import Any, Dict, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ..utils.config import config
from ..utils.logger import LoggerMixin


class DatabaseManager(LoggerMixin):
    """
    Database connection manager with context management.
    """

    def __init__(self, connection_string: Optional[str] = None):
        """
        Initialize database manager.

        Args:
            connection_string: Database connection string (uses config if not provided)
        """
        self.connection_string = connection_string or config.database.connection_string
        self._engine: Optional[Engine] = None

    def get_engine(self) -> Engine:
        """Get or create database engine."""
        if self._engine is None:
            self.logger.info("Creating database engine...")
            self._engine = create_engine(
                self.connection_string,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                echo=False,
            )
        return self._engine

    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        engine = self.get_engine()
        connection = engine.connect()
        try:
            yield connection
            connection.commit()
        except Exception as e:
            connection.rollback()
            self.logger.error(f"Database error: {e}")
            raise
        finally:
            connection.close()

    def execute_query(self, query: str, params: Optional[Dict] = None) -> Any:
        """
        Execute a SQL query and return results.

        Args:
            query: SQL query string
            params: Query parameters

        Returns:
            Query results
        """
        with self.get_connection() as conn:
            result = conn.execute(text(query), params or {})
            return result

    def load_table(self, table_name: str) -> pd.DataFrame:
        """
        Load entire table into DataFrame.

        Args:
            table_name: Name of the table

        Returns:
            DataFrame with table data
        """
        query = f"SELECT * FROM {table_name}"
        with self.get_connection() as conn:
            return pd.read_sql_query(query, conn)

    def save_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        if_exists: str = "replace",
        schema: Optional[str] = None,
    ) -> None:
        """
        Save DataFrame to database.

        Args:
            df: DataFrame to save
            table_name: Target table name
            if_exists: How to behave if table exists ('fail', 'replace', 'append')
            schema: Database schema
        """
        with self.get_connection() as conn:
            df.to_sql(
                name=table_name,
                con=conn,
                if_exists=if_exists,
                schema=schema,
                index=False,
                method="multi",
                chunksize=1000,
            )
            self.logger.info(f"Saved {len(df)} rows to {table_name}")


# Singleton instance
db_manager = DatabaseManager()
