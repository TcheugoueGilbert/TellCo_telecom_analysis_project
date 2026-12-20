# TellCo Telecom Analytics

End-to-end user analytics for a mobile operator, built for the **10 Academy Cohort B - Week 1** challenge
(*User Analytics in the Telecommunication Industry*). It turns one month of xDR data-session records into
four analyses - **user overview, engagement, experience, satisfaction** - stores the results in a SQL
feature store, tracks the models with MLflow and presents everything in a Streamlit dashboard.

> **Business question:** an investor is considering buying TellCo, a mobile operator in the Republic of
> Pefkakia. Where is the growth, and is the business worth buying?

![Architecture](docs/figures/architecture.png)

## Highlights

| | |
|---|---|
| Data analysed | 35,836 xDR sessions, 29,775 subscribers, 17.5 TB (single month) |
| Top handset makers | Apple (12,807 subscribers), Samsung (7,644), Huawei (5,542) |
| Most common device | Huawei B528S router (2,506 subscribers) - a fixed-wireless signal |
| Traffic mix | Gaming 47.0 %, other 46.7 %, YouTube 2.5 %, Netflix 2.5 % |
| Engagement (k-means, k=3) | 83 % low, 16 % medium, 0.9 % high |
| Experience (k-means, k=3) | 5.9 % of subscribers in a poor-experience cluster (very high TCP retransmission) |
| Satisfaction model | Gradient boosting R² = 0.995 (linear regression 0.833) |

The satisfaction score is a distance-based index defined by the brief, not a survey result, and the supplied
dump is a ~36k-session subset of the usual challenge dataset: read the findings as directional.

![Dashboard preview](docs/figures/dashboard_preview.png)

## Quick start (SQLite, no external service)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e . --no-deps

python scripts/run_pipeline.py        # or: tellco-pipeline   (~35 s)
streamlit run dashboard/app.py        # http://localhost:8501
```

`run_pipeline.py` ingests `data/telecom.sql` into `tellco.db`, runs the full analysis, writes the feature
store tables, CSV tables and figures to `outputs/`, and logs five MLflow runs to `mlflow.db`
(browse with `mlflow ui --backend-store-uri sqlite:///mlflow.db`).

| Flag | Effect |
|---|---|
| `--db-url URL` | Any SQLAlchemy URL: `sqlite:///...`, `postgresql://...`, `mysql+pymysql://...` |
| `--skip-ingest` | Reuse the `xdr_data` table already in the database |
| `--no-tracking` / `--no-figures` | Skip MLflow logging / PNG figures |
| `--output-dir DIR` | Output folder (default `outputs`) |

## Docker

```bash
cp .env.example .env            # change DB_PASSWORD
docker compose up --build       # postgres + mlflow + pipeline (one-shot) + dashboard
```

Dashboard on http://localhost:8501, MLflow on http://localhost:5000.
**Status:** the Dockerfile, compose file and CI workflows are written and syntax-checked but have not been run
(no Docker daemon was available while building this project).

## How it works

```text
data/telecom.sql --XDRIngestor--> xdr_data --MeanModeCleaner pipeline--> TellCoPipeline
   Task 2 overview -> Task 3 engagement -> Task 4 experience -> Task 5 satisfaction
                                  |
               SQL feature store (user_*, rpt_*) + MLflow runs + outputs/
                                  |
                       Streamlit dashboard (5 pages)
```

| Step | Module | Output |
|---|---|---|
| Ingestion | `src/data/ingestion.py` | normalized `xdr_data` table |
| Cleaning | `src/data/preprocessor.py` | missing values / IQR outliers replaced by mean (mode or 'Unknown' for categories) |
| Overview | `src/analysis/overview.py` | top handsets, per-user aggregates, dispersion, deciles, correlation, PCA |
| Engagement | `src/features/engagement.py` | top 10s, k-means (k=3), elbow, engagement score |
| Experience | `src/features/experience.py` | TCP / RTT / throughput per user and handset, k-means (k=3), experience score |
| Satisfaction | `src/features/satisfaction.py` | satisfaction score, regression, k-means (k=2), SQL export |
| Orchestration | `src/pipeline.py` | `TellCoPipeline.run()`, `save_feature_store()`, `save_outputs()` |
| Tracking | `src/models/tracking.py` | MLflow runs with code version, source, params, metrics, loss curves |

Use it from Python:

```python
from sqlalchemy import create_engine
from src.pipeline import TellCoPipeline

pipe = TellCoPipeline(engine=create_engine("sqlite:///tellco.db"), track=False)
results = pipe.run()
results["top10_satisfied"]
```

## Repository layout

```text
src/            data/ analysis/ features/ models/ reporting/ utils/ + pipeline.py, cli.py
dashboard/      app.py, store.py, pages/ (0_Summary ... 4_Satisfaction), components/
sql/            schema.sql, 00-mlflow-database.sql
scripts/        run_pipeline.py, generate_sample_data.py
tests/          pytest suite (16 tests)
data/           telecom.sql (raw dump), schema.sql, Field Descriptions.xlsx, ER-diagram.png
docs/           Word technical report and user guide, figures, architecture / test notes
.github/        ci.yml, deploy.yml
```

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `DB_CONNECTION_STRING` | SQLAlchemy URL for pipeline and dashboard | `sqlite:///tellco.db` |
| `DB_HOST` `DB_PORT` `DB_NAME` `DB_USER` `DB_PASSWORD` | Used when no URL is set, and by compose | localhost / 5432 / tellco_db / postgres / postgres |
| `MLFLOW_TRACKING_URI` | MLflow backend or server | `sqlite:///mlflow.db` |
| `LOG_LEVEL` | Logger level | `INFO` |

Copy `.env.example` to `.env`; never commit real credentials. To export the final `user_scores` table to MySQL
(Task 5.6) use `DB_CONNECTION_STRING=mysql+pymysql://user:password@host:3306/tellco` (not run in this build).

## Development

```bash
pip install -r requirements-dev.txt && pip install -e . --no-deps
make test      # pytest with coverage  (16 passed, 82 % line coverage of src/)
make lint      # flake8 + black (line length 100) + isort
```

Tested with Python 3.12, pandas 3.0, scikit-learn 1.8, Streamlit 1.66. `requirements.txt` states minimum
versions; older pins (pandas 2.0, scikit-learn 1.3, Streamlit 1.25) were not re-tested.

## Limitations

- No authentication on the dashboard; MSISDNs are personal data - restrict access.
- Mean imputation of 48 %-missing TCP retransmission understates its variance; outlier replacement by the mean
  flattens the heaviest users (both required by the brief).
- Regression R² is near-perfect because the satisfaction score is a function of the model inputs.
- No revenue, churn or cost data: the recommendation is conditional, not a final valuation.
- No license file is included; choose one before publishing.

## Documentation

- [Technical report (Word)](docs/TellCo_Technical_Report.docx) - aims, design, deployment, testing, decisions
- [User guide (Word)](docs/TellCo_User_Guide.docx) - how to read and use the dashboard
- [Architecture notes](docs/ARCHITECTURE.md) · [Test report](docs/TEST_REPORT.md) · [Changelog](docs/CHANGELOG.md)
- [Streamlit source overview (Task 1)](docs/STREAMLIT_SOURCE_OVERVIEW.md)
