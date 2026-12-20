# Architecture

```text
data/telecom.sql
   |  XDRIngestor (parse COPY block, normalize 55 -> 21 columns)
   v
xdr_data (SQL) --> MeanModeCleaner (sklearn Pipeline) --> TellCoPipeline
                                                           |-- OverviewAnalysis      (Task 2)
                                                           |-- EngagementAnalyzer    (Task 3)
                                                           |-- ExperienceAnalyzer    (Task 4)
                                                           |-- SatisfactionAnalyzer  (Task 5)
                                                           `-- RunTracker -> MLflow  (Task 5.7)
feature store (SQL): user_behaviour, user_engagement, user_experience, user_scores, rpt_*
   |
   v
Streamlit dashboard (read-only) - dashboard/store.py checks for the required tables
```

## Design rules

- The batch pipeline writes; the dashboard only reads the feature store.
- One database URL (`DB_CONNECTION_STRING`) drives both: SQLite locally, PostgreSQL in Docker, MySQL optional.
- Tables are replaced on each run (`if_exists="replace"`): the feature store is derived, not a system of record.
- Engagement score = Euclidean distance (standardized metrics) to the least engaged k-means centroid; experience score =
  distance to the worst-experience centroid; satisfaction = their mean.
- Regression features exclude the scores to avoid target leakage.

## Feature-store tables

| Table | Content |
|---|---|
| `xdr_data` | normalized sessions |
| `user_behaviour` | per-user sessions, duration, DL, UL, per-application volume |
| `user_engagement` | engagement metrics, cluster, segment, score |
| `user_experience` | TCP, RTT, throughput, handset, cluster, segment, score |
| `user_scores` | final export: engagement, experience, satisfaction scores, clusters |
| `rpt_*` | report tables read by the dashboard (top lists, cluster statistics, PCA, metrics, ...) |
