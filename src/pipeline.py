"""
End-to-end analysis pipeline for the TellCo xDR dataset.

    xdr_data (SQL)  ->  cleaning  ->  overview / engagement / experience /
    satisfaction  ->  feature store (SQL tables)  ->  dashboard & reports

Run it from the command line with ``python scripts/run_pipeline.py``.
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from .analysis.correlation import CorrelationAnalysis
from .analysis.overview import APP_COLUMNS, OverviewAnalysis
from .analysis.pca import PCAAnalysis
from .data.preprocessor import build_cleaning_pipeline
from .features.engagement import EngagementAnalyzer
from .features.experience import ExperienceAnalyzer
from .features.satisfaction import SatisfactionAnalyzer
from .models.tracking import RunTracker
from .utils.logger import LoggerMixin

SESSION_NUMERIC = [
    "dur",
    "tcp_retransmission",
    "rtt",
    "throughput",
    "total_dl",
    "total_ul",
    "total_data",
] + APP_COLUMNS
SESSION_CATEGORICAL = ["handset_manufacturer", "handset_type"]
ENGAGEMENT_METRICS = ["sessions_frequency", "session_duration", "total_traffic"]
EXPERIENCE_METRICS = ["avg_tcp_retransmission", "avg_rtt", "avg_throughput"]


def elbow_k(inertias: Dict[int, float]) -> int:
    """Pick k at the 'elbow': the point farthest from the chord of the curve."""
    ks = np.array(sorted(inertias))
    y = np.array([inertias[k] for k in ks], dtype=float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (y - y.min()) / (y.max() - y.min())
    # distance from the line joining the first and last points
    dist = np.abs(y - (y[0] + (y[-1] - y[0]) * x))
    return int(ks[np.argmax(dist)])


class TellCoPipeline(LoggerMixin):
    """Runs Tasks 2-5 of the brief and stores every result as a DataFrame."""

    def __init__(
        self,
        engine: Optional[Engine] = None,
        db_url: str = "sqlite:///tellco.db",
        output_dir: str = "outputs",
        tracking_uri: Optional[str] = None,
        random_state: int = 42,
        track: bool = True,
    ):
        self.engine = engine or create_engine(db_url)
        self.output_dir = Path(output_dir)
        self.random_state = random_state
        self.track = track
        self.tracker = RunTracker(tracking_uri=tracking_uri) if track else None
        self.results: Dict[str, pd.DataFrame] = {}
        self.summary: Dict = {}
        self.run_ids: Dict[str, str] = {}

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, pd.DataFrame]:
        t0 = time.time()
        raw = pd.read_sql_table("xdr_data", self.engine)
        self.logger.info(f"Loaded {len(raw)} xDR sessions")
        self.summary["raw_sessions"] = int(len(raw))
        self.summary["raw_users"] = int(raw["msisdn"].nunique())

        # --- data preparation (cleaning pipeline) --------------------------
        sessions = raw.dropna(subset=["msisdn"]).copy()
        self.summary["dropped_without_msisdn"] = int(len(raw) - len(sessions))
        # Missing handsets are labelled "Unknown" rather than mode-imputed: the mode would
        # silently re-assign ~5% of sessions to a single router model.
        cleaner = build_cleaning_pipeline(
            SESSION_NUMERIC, SESSION_CATEGORICAL, categorical_fill="Unknown"
        )
        clean = cleaner.fit_transform(sessions)
        report = cleaner.named_steps["clean"].report_
        self.results["cleaning_report"] = pd.DataFrame(report).T.rename_axis("column").reset_index()
        self.raw_sessions, self.clean_sessions = sessions, clean

        self._overview(sessions, clean)
        self._engagement(clean)
        self._experience(sessions, clean)
        self._satisfaction(clean)
        self.summary["runtime_seconds"] = round(time.time() - t0, 1)
        return self.results

    # ------------------------------------------------------------------ Task 2
    def _overview(self, sessions: pd.DataFrame, clean: pd.DataFrame) -> None:
        ov = OverviewAnalysis()
        # Handset ranking uses *observed* handsets only: mode-imputed values
        # would otherwise inflate the most frequent handset.
        known = sessions.dropna(subset=["handset_type", "handset_manufacturer"])
        self.results["top_handsets"] = ov.top_handsets(known, 10)
        self.results["top_manufacturers"] = ov.top_manufacturers(known, 3)
        self.results["top_handsets_per_manufacturer"] = ov.top_handsets_per_manufacturer(known)

        behaviour = ov.aggregate_user_behaviour(clean)
        self.results["user_behaviour"] = behaviour
        self.results["dispersion"] = ov.dispersion(
            behaviour,
            ["sessions", "duration_ms", "total_dl", "total_ul", "total_data"] + APP_COLUMNS,
        ).reset_index()
        self.results["app_vs_total"] = ov.app_vs_total(behaviour)
        self.results["duration_deciles"] = ov.duration_deciles(behaviour, 5)
        corr = CorrelationAnalysis().get_correlation_matrix(behaviour[APP_COLUMNS])
        self.results["correlation"] = corr.rename_axis("variable").reset_index()
        pca = PCAAnalysis()
        _, ratio = pca.perform_pca(behaviour[APP_COLUMNS], n_components=len(APP_COLUMNS))
        self.results["pca_variance"] = pd.DataFrame(
            {
                "component": [f"PC{i + 1}" for i in range(len(ratio))],
                "explained_variance": ratio,
                "cumulative": np.cumsum(ratio),
            }
        )
        self.results["pca_loadings"] = (
            pca.loadings(behaviour[APP_COLUMNS], 3).rename_axis("variable").reset_index()
        )
        self.summary["unique_users"] = int(len(behaviour))
        self.summary["total_volume_tb"] = float(behaviour["total_data"].sum() / 1e12)

    # ------------------------------------------------------------------ Task 3
    def _engagement(self, clean: pd.DataFrame) -> None:
        an = EngagementAnalyzer(n_clusters=3, random_state=self.random_state)
        eng = an.aggregate_engagement_metrics(clean)
        self.results["top10_engagement"] = pd.concat(
            [
                an.get_top_customers(eng, m, 10).assign(metric=m).rename(columns={m: "value"})
                for m in ENGAGEMENT_METRICS
            ],
            ignore_index=True,
        )
        # elbow (on standardized metrics) for the optimal k
        from sklearn.preprocessing import StandardScaler

        X = StandardScaler().fit_transform(eng[ENGAGEMENT_METRICS])
        inertias = {
            k: KMeans(k, n_init=10, random_state=self.random_state).fit(X).inertia_
            for k in range(1, 11)
        }
        k_opt = elbow_k(inertias)
        sil = silhouette_score(
            X,
            KMeans(k_opt, n_init=10, random_state=self.random_state).fit_predict(X),
            sample_size=min(10000, len(X)),
            random_state=self.random_state,
        )
        self.results["engagement_elbow"] = pd.DataFrame(
            {"k": list(inertias), "inertia": list(inertias.values())}
        )
        self.summary["engagement_optimal_k"] = k_opt
        self.summary["engagement_silhouette_at_k"] = float(sil)

        an.fit_kmeans(eng, ENGAGEMENT_METRICS)  # k = 3 as required by the brief
        # rank clusters so that 0 = least engaged ... 2 = most engaged
        order = eng.groupby("engagement_cluster")["total_traffic"].mean().sort_values().index
        names = {
            c: n for c, n in zip(order, ["Low engagement", "Medium engagement", "High engagement"])
        }
        eng = an.calculate_engagement_score(eng, ENGAGEMENT_METRICS)
        eng["engagement_segment"] = eng["engagement_cluster"].map(names)
        stats = (
            eng.groupby("engagement_segment")[ENGAGEMENT_METRICS]
            .agg(["min", "max", "mean", "sum"])
            .round(2)
        )
        stats.columns = [f"{a}_{b}" for a, b in stats.columns]
        stats["users"] = eng.groupby("engagement_segment").size()
        self.results["engagement_cluster_stats"] = stats.reset_index()
        self.results["user_engagement"] = eng
        self.eng_analyzer = an

        per_app = []
        for col in APP_COLUMNS:
            top = eng.nlargest(10, col)[["msisdn", col]].rename(columns={col: "traffic_bytes"})
            top.insert(0, "application", col.replace("_data", ""))
            per_app.append(top)
        self.results["top10_per_app"] = pd.concat(per_app, ignore_index=True)
        apps = eng[APP_COLUMNS].sum().sort_values(ascending=False)
        self.results["app_totals"] = pd.DataFrame(
            {
                "application": [c.replace("_data", "") for c in apps.index],
                "total_bytes": apps.values,
                "share": apps.values / apps.sum(),
            }
        )
        self._log(
            "engagement_kmeans",
            an.kmeans,
            {"metrics": ENGAGEMENT_METRICS, "k": 3},
            {"inertia": float(an.kmeans.inertia_), "elbow_k": float(k_opt)},
            curves={"elbow_inertia": list(inertias.values())},
        )

    # ------------------------------------------------------------------ Task 4
    def _experience(self, sessions: pd.DataFrame, clean: pd.DataFrame) -> None:
        an = ExperienceAnalyzer(n_clusters=3, random_state=self.random_state)
        exp = an.aggregate_experience_metrics(clean)
        # 4.2 top / bottom / most frequent on *observed* session values
        rows = []
        for label, col in [
            ("TCP retransmission (bytes)", "tcp_retransmission"),
            ("RTT (ms)", "rtt"),
            ("Throughput (kbps)", "throughput"),
        ]:
            s = sessions[col].dropna()
            for kind, values in [
                ("top", s.nlargest(10).tolist()),
                ("bottom", s.nsmallest(10).tolist()),
                ("most_frequent", s.value_counts().head(10).index.tolist()),
            ]:
                for rank, v in enumerate(values, 1):
                    rows.append({"metric": label, "kind": kind, "rank": rank, "value": v})
        self.results["experience_top_bottom_freq"] = pd.DataFrame(rows)

        by_handset = exp.groupby("handset_type").agg(
            users=("msisdn", "count"),
            avg_throughput=("avg_throughput", "mean"),
            avg_tcp=("avg_tcp_retransmission", "mean"),
            avg_rtt=("avg_rtt", "mean"),
        )
        by_handset = by_handset[
            (by_handset["users"] >= 100) & (by_handset.index != "Unknown")
        ].sort_values("users", ascending=False)
        self.results["handset_experience"] = by_handset.head(15).reset_index()

        an.fit_kmeans(exp, EXPERIENCE_METRICS)
        exp = an.calculate_experience_score(exp, EXPERIENCE_METRICS)
        badness = (
            an.kmeans.cluster_centers_[:, 0]
            + an.kmeans.cluster_centers_[:, 1]
            - an.kmeans.cluster_centers_[:, 2]
        )
        rank = badness.argsort()  # best ... worst
        names = {
            rank[0]: "Good experience",
            rank[1]: "Basic experience",
            rank[2]: "Poor experience",
        }
        exp["experience_segment"] = exp["experience_cluster"].map(names)
        stats = (
            exp.groupby("experience_segment")[EXPERIENCE_METRICS]
            .agg(["min", "max", "mean"])
            .round(2)
        )
        stats.columns = [f"{a}_{b}" for a, b in stats.columns]
        stats["users"] = exp.groupby("experience_segment").size()
        self.results["experience_cluster_stats"] = stats.reset_index()
        self.results["user_experience"] = exp
        self.exp_analyzer = an
        self._log(
            "experience_kmeans",
            an.kmeans,
            {"metrics": EXPERIENCE_METRICS, "k": 3},
            {"inertia": float(an.kmeans.inertia_)},
        )

    # ------------------------------------------------------------------ Task 5
    def _satisfaction(self, clean: pd.DataFrame) -> None:
        eng, exp = self.results["user_engagement"], self.results["user_experience"]
        sat = SatisfactionAnalyzer(n_clusters=2, random_state=self.random_state)
        scores = sat.calculate_satisfaction_scores(eng, exp)
        self.results["top10_satisfied"] = sat.get_top_satisfied_customers(10)

        # 5.3 regression -- features are the *raw* behaviour/network features, not the
        # scores themselves (otherwise the target would leak into the inputs).
        feats = eng[["msisdn"] + ENGAGEMENT_METRICS].merge(
            exp[["msisdn"] + EXPERIENCE_METRICS], on="msisdn"
        )
        data = feats.merge(scores[["msisdn", "satisfaction_score"]], on="msisdn")
        from sklearn.model_selection import train_test_split

        X, y = data[ENGAGEMENT_METRICS + EXPERIENCE_METRICS], data["satisfaction_score"]
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=self.random_state)
        models = {
            "linear_regression": LinearRegression(),
            "gradient_boosting": GradientBoostingRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.1, random_state=self.random_state
            ),
        }
        rows = []
        for name, model in models.items():
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)
            m = {
                "model": name,
                "r2": r2_score(yte, pred),
                "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
                "mae": mean_absolute_error(yte, pred),
            }
            rows.append(m)
            curves = None
            if name == "gradient_boosting":
                curves = {
                    "train_loss": list(model.train_score_),
                    "test_loss": [mean_squared_error(yte, p) for p in model.staged_predict(Xte)],
                }
            self._log(
                f"satisfaction_{name}",
                model,
                {
                    "model": name,
                    "features": ENGAGEMENT_METRICS + EXPERIENCE_METRICS,
                    "test_size": 0.2,
                },
                {k: float(v) for k, v in m.items() if k != "model"},
                curves=curves,
            )
        self.results["regression_metrics"] = pd.DataFrame(rows)
        gb = models["gradient_boosting"]
        self.results["regression_curves"] = pd.DataFrame(
            {
                "iteration": np.arange(1, len(gb.train_score_) + 1),
                "train_loss": gb.train_score_,
                "test_loss": [mean_squared_error(yte, p) for p in gb.staged_predict(Xte)],
            }
        )
        best = models["gradient_boosting"]
        self.results["regression_importance"] = pd.DataFrame(
            {"feature": X.columns, "importance": best.feature_importances_}
        ).sort_values("importance", ascending=False)
        pred_df = pd.DataFrame({"actual": yte.values, "predicted": best.predict(Xte)})
        self.results["regression_pred_sample"] = pred_df.sample(
            min(2000, len(pred_df)), random_state=1
        )

        # 5.4 k-means (k = 2) on engagement & experience scores
        scores = sat.cluster_users_by_scores(scores)
        agg = sat.get_cluster_aggregates(scores)  # 5.5
        agg.insert(0, "users", scores.groupby("satisfaction_cluster").size())
        self.results["satisfaction_cluster_agg"] = agg.reset_index()
        self._log(
            "satisfaction_kmeans", sat.kmeans, {"k": 2}, {"inertia": float(sat.kmeans.inertia_)}
        )

        final = scores.merge(eng[["msisdn", "engagement_segment"]], on="msisdn").merge(
            exp[["msisdn", "experience_segment"]], on="msisdn"
        )
        self.results["user_scores"] = final
        self.summary["regression_best_r2"] = float(max(r["r2"] for r in rows))
        self.summary["users_scored"] = int(len(final))

    # ------------------------------------------------------------------ helpers
    def _log(self, name, model, params, metrics, curves=None) -> None:
        if self.tracker is None:
            return
        self.run_ids[name] = self.tracker.log_run(
            name,
            params={k: str(v) for k, v in params.items()},
            metrics=metrics,
            curves=curves,
            model=model,
        )

    # ------------------------------------------------------------------ persistence
    def save_feature_store(self) -> None:
        """Write the user-level feature tables and report tables to the SQL database."""
        feature_tables = {
            "user_behaviour": "user_behaviour",
            "user_engagement": "user_engagement",
            "user_experience": "user_experience",
            "user_scores": "user_scores",
        }
        for key, table in feature_tables.items():
            self.results[key].to_sql(
                table, self.engine, if_exists="replace", index=False, chunksize=2000
            )
        for key, df in self.results.items():
            if key not in feature_tables:
                df.to_sql(f"rpt_{key}", self.engine, if_exists="replace", index=False)
        self.logger.info("Feature store written to database")

    def save_outputs(self) -> Path:
        """Persist CSV exports and the JSON summary under ``output_dir``."""
        tables = self.output_dir / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        for key, df in self.results.items():
            if not key.startswith("user_"):
                df.to_csv(tables / f"{key}.csv", index=False)
        self.results["user_scores"].to_csv(tables / "user_scores.csv", index=False)
        (self.output_dir / "summary.json").write_text(json.dumps(self.summary, indent=2))
        return self.output_dir
