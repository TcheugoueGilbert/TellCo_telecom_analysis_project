"""Tests for ingestion, cleaning, analysis helpers and the end-to-end pipeline."""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, inspect

from src.analysis.overview import APP_COLUMNS, OverviewAnalysis
from src.data.ingestion import NORMALIZED_COLUMNS, XDRIngestor
from src.data.preprocessor import MeanModeCleaner, build_cleaning_pipeline
from src.pipeline import TellCoPipeline, elbow_k


def make_sessions(n_users=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    makers = {"Apple": "iPhone", "Samsung": "Galaxy", "Huawei": "P20"}
    for u in range(n_users):
        maker = list(makers)[u % 3]
        for _ in range(rng.integers(1, 5)):
            row = {
                "bearer_id": float(rng.integers(1, 1e6)),
                "msisdn": 33600000000 + u,
                "dur": float(rng.integers(1e4, 5e5)),
                "handset_manufacturer": maker,
                "handset_type": f"{maker} {makers[maker]} {u % 4}",
                "tcp_retransmission": rng.uniform(0, 1e6) if rng.random() > 0.3 else np.nan,
                "rtt": rng.uniform(5, 150),
                "throughput": rng.uniform(100, 20000),
                "total_dl": float(rng.integers(1e7, 5e8)),
                "total_ul": float(rng.integers(1e6, 5e7)),
            }
            row["total_data"] = row["total_dl"] + row["total_ul"]
            for c in APP_COLUMNS:
                row[c] = float(rng.integers(1e5, 5e7))
            rows.append(row)
    return pd.DataFrame(rows)


def test_ingest_normalizes_columns(tmp_path):
    cols = ['"Bearer Id"', '"MSISDN/Number"', '"Dur. (ms)"']
    raw = pd.DataFrame(
        {
            "Bearer Id": [1.0],
            "Start": ["4/4/2019 12:01"],
            "End": ["4/5/2019 12:01"],
            "MSISDN/Number": [33600000001.0],
            "IMEI": [1.0],
            "Dur. (ms)": [1000.0],
            "Handset Manufacturer": ["undefined"],
            "Handset Type": ["X"],
            "TCP DL Retrans. Vol (Bytes)": [np.nan],
            "TCP UL Retrans. Vol (Bytes)": [np.nan],
            "Avg RTT DL (ms)": [10.0],
            "Avg RTT UL (ms)": [5.0],
            "Avg Bearer TP DL (kbps)": [100.0],
            "Avg Bearer TP UL (kbps)": [20.0],
            "Total DL (Bytes)": [1000.0],
            "Total UL (Bytes)": [200.0],
        }
    )
    for app in ["Social Media", "Google", "Email", "Youtube", "Netflix", "Gaming", "Other"]:
        raw[f"{app} DL (Bytes)"], raw[f"{app} UL (Bytes)"] = 1.0, 2.0
    out = XDRIngestor().normalize(raw)
    assert list(out.columns) == NORMALIZED_COLUMNS and len(cols) == 3
    assert out.loc[0, "rtt"] == 15.0 and out.loc[0, "total_data"] == 1200.0
    assert np.isnan(out.loc[0, "tcp_retransmission"])  # all parts missing -> NaN
    assert pd.isna(out.loc[0, "handset_manufacturer"])  # 'undefined' -> missing
    assert out.loc[0, "gaming_data"] == 3.0


def test_ingest_reads_copy_block(tmp_path):
    dump = tmp_path / "d.sql"
    dump.write_text(
        'CREATE TABLE x();\nCOPY public.xdr_data ("A", "B") FROM stdin;\n1\t\\N\n2\tfoo\n\\.\n'
    )
    df = XDRIngestor().read_raw_dump(str(dump))
    assert df.shape == (2, 2) and df["B"].isna().sum() == 1
    with pytest.raises(ValueError):
        (tmp_path / "e.sql").write_text("nothing here")
        XDRIngestor().read_raw_dump(str(tmp_path / "e.sql"))


def test_cleaner_replaces_missing_and_outliers():
    df = pd.DataFrame(
        {"v": [1.0, 2.0, 3.0, 2.0, np.nan, 1000.0], "c": ["a", "a", None, "b", "a", "a"]}
    )
    cleaner = MeanModeCleaner(["v"], ["c"]).fit(df)
    out = cleaner.transform(df)
    assert out["v"].isna().sum() == 0 and out["v"].max() < 10  # outlier replaced by inlier mean
    assert cleaner.report_["v"] == {"missing": 1, "outliers": 1}
    assert out["c"].tolist()[2] == "a"  # mode
    unknown = build_cleaning_pipeline(["v"], ["c"], categorical_fill="Unknown").fit_transform(df)
    assert unknown["c"].tolist()[2] == "Unknown"


def test_overview_helpers():
    s = make_sessions()
    ov = OverviewAnalysis()
    assert len(ov.top_handsets(s, 10)) <= 10
    assert set(ov.top_manufacturers(s, 3)["handset_manufacturer"]) == {"Apple", "Samsung", "Huawei"}
    per = ov.top_handsets_per_manufacturer(s, 3, 2)
    assert per.groupby("handset_manufacturer").size().max() <= 2
    beh = ov.aggregate_user_behaviour(s)
    assert beh["sessions"].sum() == len(s) and len(beh) == s["msisdn"].nunique()
    dec = ov.duration_deciles(beh, 5)
    assert len(dec) == 5 and dec["decile"].max() == 10
    assert ov.app_vs_total(beh).shape[0] == 7


def test_elbow_k_detects_bend():
    assert elbow_k({1: 100, 2: 40, 3: 15, 4: 12, 5: 10, 6: 9}) == 3


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    engine = create_engine(f"sqlite:///{tmp / 't.db'}")
    make_sessions(300).to_sql("xdr_data", engine, index=False)
    pipe = TellCoPipeline(engine=engine, output_dir=str(tmp / "out"), track=False)
    pipe.run()
    return pipe


def test_pipeline_outputs(pipeline):
    r = pipeline.results
    scores = r["user_scores"]
    assert len(scores) == 300
    assert {
        "engagement_score",
        "experience_score",
        "satisfaction_score",
        "satisfaction_cluster",
    } <= set(scores.columns)
    assert np.allclose(
        scores["satisfaction_score"], (scores["engagement_score"] + scores["experience_score"]) / 2
    )
    assert set(scores["satisfaction_cluster"]) == {0, 1}
    assert len(r["top10_satisfied"]) == 10
    assert set(r["engagement_cluster_stats"]["engagement_segment"]) == {
        "Low engagement",
        "Medium engagement",
        "High engagement",
    }
    assert (r["regression_metrics"]["r2"] > 0.5).all()


def test_pipeline_persists_feature_store(pipeline, tmp_path):
    pipeline.save_feature_store()
    out = pipeline.save_outputs()
    tables = set(inspect(pipeline.engine).get_table_names())
    assert {"user_scores", "user_engagement", "user_experience", "rpt_top_handsets"} <= tables
    assert (out / "summary.json").exists() and (out / "tables" / "user_scores.csv").exists()


def test_loader_and_database_roundtrip(tmp_path):
    from src.data.database import DatabaseManager
    from src.data.loader import DataLoader

    db = DatabaseManager(f"sqlite:///{tmp_path / 'x.db'}")
    df = make_sessions(10)
    db.save_dataframe(df, "xdr_data")
    loader = DataLoader(db)
    loaded = loader.load_telecom_data()
    assert len(loaded) == len(df)
    csv = tmp_path / "x.csv"
    df.to_csv(csv, index=False)
    assert len(loader.load_from_csv(str(csv))) == len(df)
    summary = loader.get_data_summary(loaded)
    assert summary["rows"] == len(df) and "column_types" in summary


def test_tracker_logs_run(tmp_path):
    from src.models.tracking import RunTracker, code_version

    assert code_version()
    tracker = RunTracker("t", f"sqlite:///{tmp_path / 'ml.db'}")
    run_id = tracker.log_run(
        "demo",
        {"k": "3"},
        {"inertia": 1.0},
        curves={"loss": [3, 2, 1]},
        artifacts=[tmp_path / "ml.db"],
    )
    assert run_id


def test_figures_are_written(pipeline, tmp_path):
    from src.reporting.figures import make_all_figures

    pipeline.save_feature_store()
    paths = make_all_figures(pipeline, tmp_path)
    assert len(paths) == 13 and all(p.stat().st_size > 5000 for p in paths.values())


def test_cli_end_to_end(tmp_path):
    from src.cli import main

    dump = tmp_path / "d.sql"
    sess = make_sessions(5)
    assert len(sess) > 0
    # tiny dump with the real column list is covered by test_ingest_reads_copy_block;
    # here we run the CLI on an already-ingested database.
    url = f"sqlite:///{tmp_path / 'c.db'}"
    make_sessions(200).to_sql("xdr_data", create_engine(url), index=False)
    main(
        [
            "--db-url",
            url,
            "--skip-ingest",
            "--no-tracking",
            "--no-figures",
            "--output-dir",
            str(tmp_path / "o"),
        ]
    )
    assert (tmp_path / "o" / "summary.json").exists() and not dump.exists()
