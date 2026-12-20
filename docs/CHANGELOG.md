# Changelog

## 1.0.0 - 2026-10-21

- Added `XDRIngestor`: pg_dump `COPY` block -> normalized `xdr_data` (the previous code could not read the real dump).
- Added `MeanModeCleaner` + `build_cleaning_pipeline` (mean/mode replacement, IQR outliers, optional 'Unknown' category).
- Added `TellCoPipeline` and the `tellco-pipeline` CLI covering Tasks 2-5, with SQL feature store and CSV/PNG outputs.
- Added MLflow `RunTracker` (code version, source, params, metrics, loss curves); default backend SQLite.
- Rewrote the dashboard: reads the feature store, five pages, executive summary.
- Fixed: session frequency ignored rows without Bearer Id; duration deciles collapsed on ties; satisfaction cluster labels used
  fixed thresholds that mislabelled every cluster; experience handset used the first value instead of the mode;
  `ModelTrainer` hard-coded `http://localhost:5000`.
- Dockerfile (multi-target, non-root), compose with Postgres healthcheck, MLflow and one-shot pipeline; CI and image-publishing workflows.
- Requirements split into runtime and dev; unused heavy pins removed.
- Removed: `.env` with local settings, stale `architecture.txt`, caches and temp files; markdown reports replaced by Word documents.
- Tests: 3 -> 16.
