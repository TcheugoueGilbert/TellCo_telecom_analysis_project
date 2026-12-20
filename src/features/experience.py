"""
User experience analysis features.
"""

from typing import List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from ..utils.logger import LoggerMixin
from ..utils.metrics import track_performance


def _mode(series: pd.Series):
    """Most frequent value of a series (None when empty)."""
    mode = series.mode(dropna=True)
    return mode.iat[0] if len(mode) else None


class ExperienceAnalyzer(LoggerMixin):
    """
    Analyze user experience metrics.
    """

    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        """
        Initialize experience analyzer.

        Args:
            n_clusters: Number of clusters for segmentation
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = None
        self.cluster_labels = None

    def aggregate_experience_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate experience metrics per user (MSISDN).

        Args:
            df: Raw telecom data

        Returns:
            DataFrame with aggregated experience metrics
        """
        self.logger.info("Aggregating experience metrics per user...")

        # Aggregate per MSISDN
        experience_df = (
            df.groupby("msisdn")
            .agg(
                avg_tcp_retransmission=("tcp_retransmission", "mean"),
                avg_rtt=("rtt", "mean"),
                avg_throughput=("throughput", "mean"),
                handset_type=("handset_type", _mode),
            )
            .reset_index()
        )

        self.logger.info(f"Created experience data for {len(experience_df)} users")
        return experience_df

    @track_performance
    def fit_kmeans(self, experience_df: pd.DataFrame, metrics: List[str]) -> KMeans:
        """
        Fit KMeans clustering on experience metrics.

        Args:
            experience_df: Experience DataFrame
            metrics: List of metrics to use for clustering

        Returns:
            Fitted KMeans model
        """
        self.logger.info(f"Fitting KMeans with {self.n_clusters} clusters...")

        # Extract and scale features
        X = experience_df[metrics].fillna(0)
        X_scaled = self.scaler.fit_transform(X)

        # Fit KMeans
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        self.cluster_labels = self.kmeans.fit_predict(X_scaled)

        # Add cluster labels to dataframe
        experience_df["experience_cluster"] = self.cluster_labels

        self.logger.info(
            f"KMeans fitting completed. Cluster distribution: {pd.Series(self.cluster_labels).value_counts().to_dict()}"
        )

        return self.kmeans

    def get_cluster_stats(self, experience_df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """
        Compute statistics for each cluster.

        Args:
            experience_df: Experience DataFrame with cluster labels
            metrics: List of metrics to compute statistics for

        Returns:
            DataFrame with cluster statistics
        """
        cluster_stats = (
            experience_df.groupby("experience_cluster")[metrics]
            .agg(["min", "max", "mean"])
            .round(2)
        )

        return cluster_stats

    def get_worst_experience_centroid(self) -> np.ndarray:
        """
        Get the centroid of the worst experience cluster.

        Returns:
            Centroid coordinates of the worst experience cluster
        """
        if self.kmeans is None:
            raise ValueError("KMeans not fitted yet. Call fit_kmeans first.")

        # Find cluster with worst experience
        # Worst experience = High TCP, High RTT, Low Throughput
        cluster_centers = self.kmeans.cluster_centers_

        # We can use a heuristic or just find the one with highest TCP + RTT - Throughput (after scaling)
        # Note: throughut is usually positive, so we subtract it.
        # But since they are all scaled, we can just look for the cluster that is "furthest" from ideal.
        # Let's assume the one with highest TCP/RTT and lowest throughput is the worst.

        # Assuming metrics are [TCP, RTT, Throughput]
        # Worst score = TCP + RTT - Throughput
        worst_scores = cluster_centers[:, 0] + cluster_centers[:, 1] - cluster_centers[:, 2]
        worst_idx = np.argmax(worst_scores)

        return cluster_centers[worst_idx]

    def calculate_experience_score(
        self, experience_df: pd.DataFrame, metrics: List[str]
    ) -> pd.DataFrame:
        """
        Calculate experience score as Euclidean distance to worst experience cluster.

        Args:
            experience_df: Experience DataFrame
            metrics: List of metrics used for clustering

        Returns:
            DataFrame with experience scores
        """
        self.logger.info("Calculating experience scores...")

        if self.kmeans is None:
            self.fit_kmeans(experience_df, metrics)

        # Get worst experience cluster centroid
        worst_experience_center = self.get_worst_experience_centroid()

        # Prepare features
        X = experience_df[metrics].fillna(0)
        X_scaled = self.scaler.transform(X)

        # Calculate distances
        distances = pairwise_distances(X_scaled, worst_experience_center.reshape(1, -1))

        experience_df["experience_score"] = distances.flatten()

        return experience_df
