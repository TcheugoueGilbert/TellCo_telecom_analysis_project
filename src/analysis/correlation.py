"""
Correlation analysis between different metrics.
"""

import pandas as pd

from ..utils.logger import LoggerMixin


class CorrelationAnalysis(LoggerMixin):
    def get_correlation_matrix(self, df: pd.DataFrame):
        return df.select_dtypes(include=["number"]).corr()
