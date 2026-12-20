-- Initialization script (runs once on a new PostgreSQL volume).
-- The pipeline (`tellco-pipeline`) re-creates these tables with `replace`, so this file is the
-- authoritative documentation of the normalized layer and of the final export table.

-- Normalized session-level table (one row per xDR session) - produced by XDRIngestor
CREATE TABLE IF NOT EXISTS xdr_data (
    bearer_id            DOUBLE PRECISION,
    start_time           TIMESTAMP,
    end_time             TIMESTAMP,
    msisdn               DOUBLE PRECISION,   -- subscriber id (MSISDN/Number)
    imei                 DOUBLE PRECISION,
    dur                  DOUBLE PRECISION,   -- session duration, ms
    handset_manufacturer TEXT,
    handset_type         TEXT,
    tcp_retransmission   DOUBLE PRECISION,   -- TCP DL + UL retransmission volume, bytes
    rtt                  DOUBLE PRECISION,   -- avg RTT DL + UL, ms
    throughput           DOUBLE PRECISION,   -- avg bearer throughput DL + UL, kbps
    total_dl             DOUBLE PRECISION,
    total_ul             DOUBLE PRECISION,
    total_data           DOUBLE PRECISION,   -- DL + UL, bytes
    social_media_data    DOUBLE PRECISION,
    google_data          DOUBLE PRECISION,
    email_data           DOUBLE PRECISION,
    youtube_data         DOUBLE PRECISION,
    netflix_data         DOUBLE PRECISION,
    gaming_data          DOUBLE PRECISION,
    other_data           DOUBLE PRECISION
);

-- Final export (Task 5.6): one row per subscriber
CREATE TABLE IF NOT EXISTS user_scores (
    msisdn               DOUBLE PRECISION PRIMARY KEY,
    engagement_score     DOUBLE PRECISION,
    experience_score     DOUBLE PRECISION,
    satisfaction_score   DOUBLE PRECISION,
    satisfaction_cluster INTEGER,
    engagement_segment   TEXT,
    experience_segment   TEXT
);
