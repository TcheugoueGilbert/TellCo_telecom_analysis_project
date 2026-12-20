"""
User engagement analysis features.
"""

from typing import List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from ..utils.logger import LoggerMixin
from ..utils.metrics import track_performance


class EngagementAnalyzer(LoggerMixin):
    """
    Analyze user engagement metrics.
    """

    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        """
        Initialize engagement analyzer.

        Args:
            n_clusters: Number of clusters for segmentation
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.kmeans = None
        self.cluster_labels = None

    def aggregate_engagement_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate engagement metrics per user (MSISDN).

        Args:
            df: Raw telecom data

        Returns:
            DataFrame with aggregated engagement metrics
        """
        self.logger.info("Aggregating engagement metrics per user...")

        # Aggregate per MSISDN
        engagement_df = (
            df.groupby("msisdn")
            .agg(
                sessions_frequency=("msisdn", "size"),
                session_duration=("dur", "sum"),
                total_traffic=("total_data", "sum"),
                social_media_data=("social_media_data", "sum"),
                google_data=("google_data", "sum"),
                email_data=("email_data", "sum"),
                youtube_data=("youtube_data", "sum"),
                netflix_data=("netflix_data", "sum"),
                gaming_data=("gaming_data", "sum"),
                other_data=("other_data", "sum"),
            )
            .reset_index()
        )

        self.logger.info(f"Created engagement data for {len(engagement_df)} users")
        return engagement_df

    def get_top_customers(self, df: pd.DataFrame, metric: str, n: int = 10) -> pd.DataFrame:
        """
        Get top N customers for a given metric.

        Args:
            df: Engagement DataFrame
            metric: Metric to rank by
            n: Number of top customers to return

        Returns:
            DataFrame with top customers
        """
        return df.nlargest(n, metric)[["msisdn", metric]]

    @track_performance
    def fit_kmeans(self, engagement_df: pd.DataFrame, metrics: List[str]) -> KMeans:
        """
        Fit KMeans clustering on engagement metrics.

        Args:
            engagement_df: Engagement DataFrame
            metrics: List of metrics to use for clustering

        Returns:
            Fitted KMeans model
        """
        self.logger.info(f"Fitting KMeans with {self.n_clusters} clusters...")

        # Extract and scale features
        X = engagement_df[metrics].fillna(0)
        X_scaled = self.scaler.fit_transform(X)

        # Fit KMeans
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        self.cluster_labels = self.kmeans.fit_predict(X_scaled)

        # Add cluster labels to dataframe
        engagement_df["engagement_cluster"] = self.cluster_labels

        self.logger.info(
            f"KMeans fitting completed. Cluster distribution: {pd.Series(self.cluster_labels).value_counts().to_dict()}"
        )

        return self.kmeans

    def get_cluster_stats(self, engagement_df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
        """
        Compute statistics for each cluster.

        Args:
            engagement_df: Engagement DataFrame with cluster labels
            metrics: List of metrics to compute statistics for

        Returns:
            DataFrame with cluster statistics
        """
        cluster_stats = (
            engagement_df.groupby("engagement_cluster")[metrics]
            .agg(["min", "max", "mean", "sum"])
            .round(2)
        )

        return cluster_stats

    def get_least_engaged_centroid(self) -> np.ndarray:
        """
        Get the centroid of the least engaged cluster.

        Returns:
            Centroid coordinates of the least engaged cluster
        """
        if self.kmeans is None:
            raise ValueError("KMeans not fitted yet. Call fit_kmeans first.")

        # Find cluster with lowest average engagement
        cluster_centers = self.kmeans.cluster_centers_

        # Assume cluster with smallest values is least engaged
        # Average across all features to get overall engagement level
        avg_engagement = cluster_centers.mean(axis=1)
        least_engaged_idx = np.argmin(avg_engagement)

        return cluster_centers[least_engaged_idx]

    def calculate_engagement_score(
        self, engagement_df: pd.DataFrame, metrics: List[str]
    ) -> pd.DataFrame:
        """
        Calculate engagement score as Euclidean distance to least engaged cluster.

        Args:
            engagement_df: Engagement DataFrame
            metrics: List of metrics used for clustering

        Returns:
            DataFrame with engagement scores
        """
        self.logger.info("Calculating engagement scores...")

        if self.kmeans is None:
            self.fit_kmeans(engagement_df, metrics)

        # Get least engaged cluster centroid
        least_engaged_center = self.get_least_engaged_centroid()

        # Prepare features
        X = engagement_df[metrics].fillna(0)
        X_scaled = self.scaler.transform(X)

        # Calculate distances
        distances = pairwise_distances(X_scaled, least_engaged_center.reshape(1, -1))

        engagement_df["engagement_score"] = distances.flatten()

        return engagement_df
