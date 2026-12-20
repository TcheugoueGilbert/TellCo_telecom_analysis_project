"""
User satisfaction analysis combining engagement and experience.
"""

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from ..utils.logger import LoggerMixin
from ..utils.metrics import track_performance


class SatisfactionAnalyzer(LoggerMixin):
    """
    Analyze user satisfaction by combining engagement and experience scores.
    """

    def __init__(self, n_clusters: int = 2, random_state: int = 42):
        """
        Initialize satisfaction analyzer.

        Args:
            n_clusters: Number of clusters for satisfaction segmentation
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.satisfaction_df = None
        self.model = None
        self.kmeans = None

    def calculate_satisfaction_scores(
        self, engagement_df: pd.DataFrame, experience_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate satisfaction scores as average of engagement and experience.

        Args:
            engagement_df: DataFrame with engagement scores
            experience_df: DataFrame with experience scores

        Returns:
            DataFrame with satisfaction scores
        """
        self.logger.info("Calculating satisfaction scores...")

        # Merge engagement and experience data
        satisfaction_df = engagement_df[["msisdn", "engagement_score"]].merge(
            experience_df[["msisdn", "experience_score"]], on="msisdn", how="inner"
        )

        # Calculate satisfaction score (average of engagement and experience)
        satisfaction_df["satisfaction_score"] = (
            satisfaction_df["engagement_score"] + satisfaction_df["experience_score"]
        ) / 2

        self.satisfaction_df = satisfaction_df
        self.logger.info(f"Calculated satisfaction scores for {len(satisfaction_df)} users")

        return satisfaction_df

    def get_top_satisfied_customers(self, n: int = 10) -> pd.DataFrame:
        """
        Get top N satisfied customers.

        Args:
            n: Number of top customers to return

        Returns:
            DataFrame with top satisfied customers
        """
        if self.satisfaction_df is None:
            raise ValueError(
                "Satisfaction scores not calculated. Call calculate_satisfaction_scores first."
            )

        return self.satisfaction_df.nlargest(n, "satisfaction_score")[
            ["msisdn", "engagement_score", "experience_score", "satisfaction_score"]
        ]

    @track_performance
    def build_regression_model(
        self,
        features_df: pd.DataFrame,
        target: str = "satisfaction_score",
        test_size: float = 0.2,
        model_type: str = "random_forest",
    ) -> Dict:
        """
        Build regression model to predict satisfaction scores.

        Args:
            features_df: DataFrame with features
            target: Target column name
            test_size: Proportion of test data
            model_type: Type of model ('linear_regression' or 'random_forest')

        Returns:
            Dictionary with model, predictions, and metrics
        """
        self.logger.info(f"Building {model_type} regression model...")

        # Prepare data
        X = features_df.drop(columns=[target], errors="ignore")
        y = features_df[target]

        # Identify numeric columns only
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X = X[numeric_cols]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        # Select and train model
        if model_type == "linear_regression":
            self.model = LinearRegression()
        else:  # random_forest
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1,
            )

        self.model.fit(X_train, y_train)

        # Predictions
        y_pred = self.model.predict(X_test)

        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)

        self.logger.info(f"Model performance - RMSE: {rmse:.4f}, R²: {r2:.4f}")

        return {
            "model": self.model,
            "predictions": y_pred,
            "metrics": {"mse": mse, "rmse": rmse, "r2": r2},
            "feature_importance": self._get_feature_importance(X.columns),
        }

    def _get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """
        Get feature importance from model.

        Args:
            feature_names: List of feature names

        Returns:
            DataFrame with feature importance
        """
        if isinstance(self.model, RandomForestRegressor):
            importance = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": self.model.feature_importances_,
                }
            ).sort_values("importance", ascending=False)
            return importance
        elif isinstance(self.model, LinearRegression):
            importance = pd.DataFrame(
                {"feature": feature_names, "coefficient": self.model.coef_}
            ).sort_values("coefficient", ascending=False)
            return importance
        return None

    def cluster_users_by_scores(self, scores_df: pd.DataFrame) -> pd.DataFrame:
        """
        Cluster users based on engagement and experience scores.

        Args:
            scores_df: DataFrame with engagement and experience scores

        Returns:
            DataFrame with cluster assignments
        """
        self.logger.info(f"Clustering users with k={self.n_clusters}...")

        # Prepare data
        X = scores_df[["engagement_score", "experience_score"]].values

        # Fit KMeans
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        scores_df["satisfaction_cluster"] = self.kmeans.fit_predict(X)

        self.logger.info(
            f"Cluster distribution: {scores_df['satisfaction_cluster'].value_counts().to_dict()}"
        )

        return scores_df

    def get_cluster_aggregates(self, scores_df: pd.DataFrame) -> pd.DataFrame:
        """
        Get average satisfaction and experience scores per cluster.

        Args:
            scores_df: DataFrame with cluster assignments

        Returns:
            DataFrame with cluster aggregates
        """
        cluster_agg = (
            scores_df.groupby("satisfaction_cluster")
            .agg(
                {
                    "engagement_score": "mean",
                    "experience_score": "mean",
                    "satisfaction_score": "mean",
                }
            )
            .round(4)
        )

        # Add cluster descriptions
        cluster_agg["description"] = cluster_agg.apply(
            lambda row: self._describe_cluster(
                row["engagement_score"],
                row["experience_score"],
                scores_df["engagement_score"].mean(),
                scores_df["experience_score"].mean(),
            ),
            axis=1,
        )

        return cluster_agg

    def _describe_cluster(
        self,
        engagement: float,
        experience: float,
        mean_engagement: float = 0.5,
        mean_experience: float = 0.5,
    ) -> str:
        """Describe a cluster relative to the overall mean engagement/experience score."""
        high_eng, high_exp = engagement > mean_engagement, experience > mean_experience
        if high_eng and high_exp:
            return "Above-average engagement and experience (Power Users)"
        elif high_eng:
            return "Above-average engagement, below-average experience (At-risk Users)"
        elif high_exp:
            return "Below-average engagement, above-average experience (Potential Users)"
        return "Below-average engagement and experience (Inactive Users)"
