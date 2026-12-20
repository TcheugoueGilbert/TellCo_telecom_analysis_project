"""
Principal Component Analysis for dimensionality reduction.
"""

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class PCAAnalysis:
    def perform_pca(self, df: pd.DataFrame, n_components: int = 2):
        numeric_df = df.select_dtypes(include=["number"]).fillna(0)
        scaled_data = StandardScaler().fit_transform(numeric_df)
        pca = PCA(n_components=n_components)
        pca_results = pca.fit_transform(scaled_data)
        return pca_results, pca.explained_variance_ratio_

    def loadings(self, df: pd.DataFrame, n_components: int = 3) -> pd.DataFrame:
        """Component loadings (variables x components) on standardized data."""
        numeric_df = df.select_dtypes(include=["number"]).fillna(0)
        scaled = StandardScaler().fit_transform(numeric_df)
        pca = PCA(n_components=n_components).fit(scaled)
        return pd.DataFrame(
            pca.components_.T,
            index=numeric_df.columns,
            columns=[f"PC{i + 1}" for i in range(n_components)],
        )
