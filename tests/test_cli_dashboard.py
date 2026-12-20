"""CLI and dashboard store tests."""

from sqlalchemy import create_engine

from dashboard.store import REQUIRED_TABLES, missing_tables
from src.cli import build_parser


def test_cli_defaults():
    args = build_parser().parse_args([])
    assert args.dump == "data/telecom.sql" and not args.skip_ingest


def test_missing_tables_on_empty_db(tmp_path):
    url = f"sqlite:///{tmp_path / 'empty.db'}"
    create_engine(url).connect().close()
    assert set(missing_tables(url)) == set(REQUIRED_TABLES)
