# Test report

Environment: Linux, Python 3.12.3, pandas 3.0.2, scikit-learn 1.8.0, Streamlit 1.66.0, pytest + pytest-cov.

| Check | Command | Result |
|---|---|---|
| Unit / integration tests | `pytest` | 16 passed |
| Coverage of `src/` | `pytest --cov=src` | 82 % (pipeline 99 %, ingestion 93 %; `trainer.py`, `clustering.py`, `regression.py` untested) |
| Lint | `flake8 src dashboard tests scripts` | clean (max line length 120 in `setup.cfg`) |
| Formatting | `black -l 100`, `isort --profile black` | applied |
| Full pipeline on `data/telecom.sql` | `python scripts/run_pipeline.py` | OK, ~35 s, 5 MLflow runs, 13 figures |
| Dashboard pages | Streamlit `AppTest`, all 5 pages | no exceptions on real data |
| YAML syntax | compose and both workflows parsed | OK |

## Not verified

- `docker build` / `docker compose up` (no Docker daemon available).
- PostgreSQL and MySQL execution (only SQLite was run end to end).
- GitHub Actions workflows (never executed on GitHub).
- The old pinned versions (pandas 2.0.3, scikit-learn 1.3.0, Streamlit 1.25.0, MLflow 2.4.1) and Python 3.9.

## What the tests cover

COPY-block parsing, column normalization, mean/mode/outlier cleaning, overview helpers, elbow rule, a full pipeline run on
synthetic sessions, feature-store persistence, figure generation, CLI, loader/database layer, MLflow logging, dashboard table check.
