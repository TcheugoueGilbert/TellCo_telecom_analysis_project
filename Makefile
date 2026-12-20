.PHONY: help install ingest pipeline dashboard test lint format clean docker-up docker-down docker-logs

help:
	@echo "install    install dependencies and the package (editable)"
	@echo "pipeline   ingest data/telecom.sql, run the analysis, fill the feature store (SQLite by default)"
	@echo "dashboard  start the Streamlit dashboard on :8501"
	@echo "test       run unit tests with coverage"
	@echo "lint       flake8 + black + isort checks"
	@echo "format     apply black + isort"
	@echo "docker-up  build and start PostgreSQL, MLflow, pipeline and dashboard"

install:
	pip install -r requirements-dev.txt
	pip install -e . --no-deps

pipeline:
	python scripts/run_pipeline.py

dashboard:
	streamlit run dashboard/app.py

test:
	pytest --cov=src --cov-report=term-missing

lint:
	flake8 src dashboard tests scripts
	black --check -l 100 src dashboard tests scripts
	isort --check-only --profile black src dashboard tests scripts

format:
	black -l 100 src dashboard tests scripts
	isort --profile black src dashboard tests scripts

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov coverage.xml

docker-up:
	docker compose up --build

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f
