"""Command line entry point: ``tellco-pipeline`` (or ``python scripts/run_pipeline.py``)."""

import argparse
import os
from pathlib import Path

from sqlalchemy import create_engine

from .data.ingestion import XDRIngestor
from .pipeline import TellCoPipeline
from .reporting.figures import make_all_figures


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tellco-pipeline",
        description="Ingest the raw xDR dump, run the full analysis and fill the feature store.",
    )
    p.add_argument(
        "--db-url",
        default=os.getenv("DB_CONNECTION_STRING", "sqlite:///tellco.db"),
        help="SQLAlchemy URL (sqlite, postgresql, mysql+pymysql ...)",
    )
    p.add_argument("--dump", default="data/telecom.sql", help="raw pg_dump file")
    p.add_argument("--skip-ingest", action="store_true", help="xdr_data is already loaded")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--no-tracking", action="store_true", help="disable MLflow tracking")
    p.add_argument("--no-figures", action="store_true", help="skip static PNG figures")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    engine = create_engine(args.db_url)
    if not args.skip_ingest:
        XDRIngestor().ingest(args.dump, engine)
    pipe = TellCoPipeline(engine=engine, output_dir=args.output_dir, track=not args.no_tracking)
    pipe.run()
    pipe.save_feature_store()
    pipe.save_outputs()
    if not args.no_figures:
        make_all_figures(pipe, Path(args.output_dir) / "figures")
    print(f"Done in {pipe.summary['runtime_seconds']}s -> {args.output_dir}")


if __name__ == "__main__":
    main()
