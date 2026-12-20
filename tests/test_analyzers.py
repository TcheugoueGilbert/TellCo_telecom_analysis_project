import pandas as pd
import pytest

from src.features.engagement import EngagementAnalyzer
from src.features.experience import ExperienceAnalyzer


@pytest.fixture
def mock_telecom_data():
    return pd.DataFrame(
        {
            "msisdn": ["user1", "user1", "user2", "user3"],
            "bearer_id": [1, 2, 3, 4],
            "dur": [100, 200, 300, 400],
            "total_data": [1000, 2000, 3000, 4000],
            "tcp_retransmission": [0.1, 0.2, 0.3, 0.4],
            "rtt": [10, 20, 30, 40],
            "throughput": [100, 200, 300, 400],
            "handset_type": ["iPhone", "iPhone", "Samsung", "Huawei"],
            "social_media_data": [10, 20, 30, 40],
            "google_data": [10, 20, 30, 40],
            "email_data": [10, 20, 30, 40],
            "youtube_data": [10, 20, 30, 40],
            "netflix_data": [10, 20, 30, 40],
            "gaming_data": [10, 20, 30, 40],
            "other_data": [10, 20, 30, 40],
        }
    )


def test_engagement_aggregation(mock_telecom_data):
    analyzer = EngagementAnalyzer()
    agg_df = analyzer.aggregate_engagement_metrics(mock_telecom_data)
    assert len(agg_df) == 3  # 3 unique users
    assert "sessions_frequency" in agg_df.columns
    assert agg_df.loc[agg_df["msisdn"] == "user1", "sessions_frequency"].values[0] == 2


def test_experience_aggregation(mock_telecom_data):
    analyzer = ExperienceAnalyzer()
    agg_df = analyzer.aggregate_experience_metrics(mock_telecom_data)
    assert len(agg_df) == 3
    assert "avg_throughput" in agg_df.columns
    assert agg_df.loc[agg_df["msisdn"] == "user1", "avg_throughput"].values[0] == 150.0
