"""Static matplotlib figures used by the README and the Word reports."""

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAVY, TEAL, ORANGE, GREY, RED, GREEN = (
    "#1F3A5F",
    "#1B998B",
    "#F28F3B",
    "#8D99AE",
    "#D1495B",
    "#4C9F70",
)
SEG_COLORS = {
    "Low engagement": GREY,
    "Medium engagement": TEAL,
    "High engagement": NAVY,
    "Good experience": GREEN,
    "Basic experience": ORANGE,
    "Poor experience": RED,
}

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
    }
)


def _save(fig, out: Path, name: str) -> Path:
    path = out / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _short(label: str, n: int = 26) -> str:
    return label if len(label) <= n else label[: n - 1] + "…"


def architecture(out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    boxes = [
        (0.1, "Raw dump\ntelecom.sql\n(pg_dump)", GREY),
        (2.1, "Ingestion\nXDRIngestor\n→ xdr_data", TEAL),
        (4.1, "Cleaning pipeline\nmean / mode\nreplacement", TEAL),
        (6.1, "Analytics\nOverview · Engagement\nExperience · Satisfaction", NAVY),
        (8.1, "Feature store\nSQL tables\n+ MLflow runs", ORANGE),
    ]
    for x, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, 1.7), 1.8, 1.4, color=color, alpha=0.95, zorder=2))
        ax.text(
            x + 0.9,
            2.4,
            text,
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            weight="bold",
            zorder=3,
        )
    for x in (1.9, 3.9, 5.9, 7.9):
        ax.annotate(
            "", xy=(x + 0.2, 2.4), xytext=(x, 2.4), arrowprops=dict(arrowstyle="-|>", color="#333")
        )
    for x, text in [
        (5.1, "Streamlit dashboard\n(5 pages)"),
        (7.1, "Reports\nREADME · Word · figures"),
    ]:
        ax.add_patch(plt.Rectangle((x, 0.2), 1.9, 0.9, color="#E9EEF5", ec=NAVY, zorder=2))
        ax.text(
            x + 0.95,
            0.65,
            text,
            ha="center",
            va="center",
            color=NAVY,
            fontsize=8.5,
            weight="bold",
            zorder=3,
        )
    ax.annotate(
        "",
        xy=(6.1, 1.1),
        xytext=(8.9, 1.7),
        arrowprops=dict(arrowstyle="-|>", color="#333", connectionstyle="arc3,rad=0.2"),
    )
    ax.annotate(
        "", xy=(8.0, 1.1), xytext=(8.9, 1.7), arrowprops=dict(arrowstyle="-|>", color="#333")
    )
    ax.text(
        5,
        3.4,
        "TellCo analytics - end-to-end architecture",
        ha="center",
        fontsize=11,
        weight="bold",
        color=NAVY,
    )
    return _save(fig, out, "architecture")


def handsets(r: Dict[str, pd.DataFrame], out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 0.8, 1.4]})
    t = r["top_handsets"].iloc[::-1]
    axes[0].barh([_short(x) for x in t["handset_type"]], t["users"], color=NAVY)
    axes[0].set_title("Top 10 handsets (users)")
    m = r["top_manufacturers"]
    axes[1].bar(m["handset_manufacturer"], m["users"], color=[NAVY, TEAL, ORANGE])
    axes[1].set_title("Top 3 manufacturers")
    p = r["top_handsets_per_manufacturer"].copy()
    p["lbl"] = p["handset_type"].map(lambda x: _short(x.split("(")[0].strip(), 30))
    p = p.iloc[::-1]
    cmap = {"Apple": NAVY, "Samsung": TEAL, "Huawei": ORANGE}
    axes[2].barh(p["lbl"], p["users"], color=[cmap.get(x, GREY) for x in p["handset_manufacturer"]])
    axes[2].set_title("Top 5 handsets per manufacturer")
    axes[2].tick_params(axis="y", labelsize=7)
    return _save(fig, out, "handsets")


def apps(r, out: Path) -> Path:
    a = r["app_totals"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].barh(a["application"][::-1], a["total_bytes"][::-1] / 1e12, color=TEAL)
    axes[0].set_title("Total traffic by application (TB)")
    top = a.head(3)
    axes[1].pie(
        top["total_bytes"],
        labels=top["application"].str.title(),
        autopct="%1.1f%%",
        colors=[NAVY, TEAL, ORANGE],
        startangle=90,
        wedgeprops=dict(width=0.45, edgecolor="white"),
    )
    axes[1].set_title("Top 3 applications - share of total")
    axes[1].grid(False)
    return _save(fig, out, "applications")


def correlation(r, out: Path) -> Path:
    c = r["correlation"].set_index("variable")
    c.index = [i.replace("_data", "") for i in c.index]
    c.columns = c.index
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)))
    ax.set_xticklabels(c.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels(c.index)
    ax.grid(False)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(
                j,
                i,
                f"{c.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if abs(c.values[i, j]) > 0.55 else "#222",
            )
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation between application volumes")
    return _save(fig, out, "correlation")


def pca(r, out: Path) -> Path:
    v = r["pca_variance"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(v["component"], v["explained_variance"] * 100, color=NAVY, label="Explained variance")
    ax.plot(v["component"], v["cumulative"] * 100, color=ORANGE, marker="o", label="Cumulative")
    ax.set_ylabel("%")
    ax.set_title("PCA - explained variance")
    ax.legend(frameon=False)
    return _save(fig, out, "pca")


def deciles(r, out: Path) -> Path:
    d = r["duration_deciles"].sort_values("decile")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(d["decile"].astype(str), d["total_data"] / 1e12, color=TEAL)
    ax.set_xlabel("Duration decile (10 = longest)")
    ax.set_ylabel("Total DL+UL (TB)")
    ax.set_title("Total data per top-5 duration decile")
    return _save(fig, out, "deciles")


def engagement(r, out: Path) -> Path:
    e, s = r["user_engagement"], r["engagement_cluster_stats"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    el = r["engagement_elbow"]
    axes[0].plot(el["k"], el["inertia"], marker="o", color=NAVY)
    axes[0].set_title("Elbow method (engagement)")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    for seg, color in SEG_COLORS.items():
        sub = e[e["engagement_segment"] == seg]
        if len(sub):
            axes[1].scatter(
                sub["session_duration"] / 6e4,
                sub["total_traffic"] / 1e9,
                s=6,
                alpha=0.5,
                color=color,
                label=seg,
            )
    axes[1].set_xlabel("Total duration (minutes)")
    axes[1].set_ylabel("Total traffic (GB)")
    axes[1].set_title("Engagement clusters (k=3)")
    axes[1].legend(frameon=False, markerscale=3, fontsize=7)
    order = ["Low engagement", "Medium engagement", "High engagement"]
    c = s.set_index("engagement_segment").loc[order]
    axes[2].bar(range(3), c["users"], color=[SEG_COLORS[o] for o in order])
    axes[2].set_xticks(range(3))
    axes[2].set_xticklabels(["Low", "Medium", "High"])
    axes[2].set_title("Users per cluster")
    for i, v in enumerate(c["users"]):
        axes[2].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    return _save(fig, out, "engagement")


def experience(r, out: Path) -> Path:
    h = r["handset_experience"].head(10).copy()
    h["lbl"] = h["handset_type"].map(lambda x: _short(x, 28))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    h1 = h.sort_values("avg_throughput")
    axes[0].barh(h1["lbl"], h1["avg_throughput"] / 1e3, color=TEAL)
    axes[0].set_title("Avg throughput per handset (Mbps, DL+UL)")
    h2 = h.sort_values("avg_tcp")
    axes[1].barh(h2["lbl"], h2["avg_tcp"] / 1e3, color=ORANGE)
    axes[1].set_title("Avg TCP retransmission per handset (KB)")
    for a in axes:
        a.tick_params(axis="y", labelsize=7.5)
    return _save(fig, out, "handset_experience")


def experience_clusters(r, out: Path) -> Path:
    e = r["user_experience"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for seg in ["Good experience", "Basic experience", "Poor experience"]:
        sub = e[e["experience_segment"] == seg]
        axes[0].scatter(
            sub["avg_tcp_retransmission"] / 1e6,
            sub["avg_throughput"] / 1e3,
            s=5,
            alpha=0.4,
            color=SEG_COLORS[seg],
            label=f"{seg} ({len(sub):,})",
        )
    axes[0].set_xlabel("Avg TCP retransmission (MB)")
    axes[0].set_ylabel("Avg throughput (Mbps)")
    axes[0].set_title("Experience clusters (k=3)")
    axes[0].legend(frameon=False, markerscale=3, fontsize=7)
    s = (
        r["experience_cluster_stats"]
        .set_index("experience_segment")
        .loc[["Good experience", "Basic experience", "Poor experience"]]
    )
    x = np.arange(3)
    axes[1].bar(x - 0.2, s["avg_rtt_mean"], 0.4, color=NAVY, label="Avg RTT (ms)")
    ax2 = axes[1].twinx()
    ax2.bar(x + 0.2, s["avg_throughput_mean"] / 1e3, 0.4, color=TEAL, label="Avg throughput (Mbps)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Good", "Basic", "Poor"])
    axes[1].set_title("Cluster profile")
    axes[1].set_ylabel("RTT (ms)")
    ax2.set_ylabel("Throughput (Mbps)")
    ax2.grid(False)
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=7)
    return _save(fig, out, "experience_clusters")


def satisfaction(r, out: Path) -> Path:
    s = r["user_scores"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    cols = {0: TEAL, 1: ORANGE}
    for c, sub in s.groupby("satisfaction_cluster"):
        axes[0].scatter(
            sub["engagement_score"],
            sub["experience_score"],
            s=5,
            alpha=0.4,
            color=cols[c],
            label=f"Cluster {c} ({len(sub):,})",
        )
    axes[0].set_xlabel("Engagement score")
    axes[0].set_ylabel("Experience score")
    axes[0].set_title("Satisfaction clusters (k=2)")
    axes[0].legend(frameon=False, markerscale=3, fontsize=8)
    axes[1].hist(s["satisfaction_score"], bins=60, color=NAVY)
    axes[1].set_title("Distribution of satisfaction score")
    axes[1].set_xlabel("Satisfaction score")
    return _save(fig, out, "satisfaction")


def regression(r, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    p = r["regression_pred_sample"]
    axes[0].scatter(p["actual"], p["predicted"], s=5, alpha=0.4, color=NAVY)
    lim = [0, max(p["actual"].max(), p["predicted"].max())]
    axes[0].plot(lim, lim, color=ORANGE, lw=1.2)
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].set_title("Gradient boosting - test set")
    c = r["regression_curves"]
    axes[1].plot(c["iteration"], c["train_loss"], color=NAVY, label="Train loss")
    axes[1].plot(c["iteration"], c["test_loss"], color=ORANGE, label="Test MSE")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Boosting iteration")
    axes[1].set_title("Loss convergence")
    axes[1].legend(frameon=False)
    i = r["regression_importance"].sort_values("importance")
    axes[2].barh(i["feature"], i["importance"], color=TEAL)
    axes[2].set_title("Feature importance")
    return _save(fig, out, "regression")


def make_all_figures(pipe, out_dir) -> Dict[str, Path]:
    """Create every static figure from a completed :class:`TellCoPipeline`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    r = pipe.results
    funcs = [
        handsets,
        apps,
        correlation,
        pca,
        deciles,
        engagement,
        experience,
        experience_clusters,
        satisfaction,
        regression,
    ]
    paths = {f.__name__: f(r, out) for f in funcs}
    paths["architecture"] = architecture(out)
    paths["dashboard_preview"] = dashboard_preview(r, pipe.summary, out)
    paths["select_preview"] = select_preview(pipe.engine, out)
    return paths


def select_preview(engine, out: Path, limit: int = 8) -> Path:
    """Render the output of a SELECT on the exported ``user_scores`` table (Task 5.6)."""
    query = (
        "SELECT msisdn, engagement_score, experience_score, satisfaction_score, satisfaction_cluster "
        f"FROM user_scores ORDER BY satisfaction_score DESC LIMIT {limit}"
    )
    df = pd.read_sql_query(query, engine)
    df["msisdn"] = df["msisdn"].astype("int64").astype(str)
    for c in ["engagement_score", "experience_score", "satisfaction_score"]:
        df[c] = df[c].round(4)
    fig, ax = plt.subplots(figsize=(10, 0.5 + 0.34 * (len(df) + 2)))
    ax.axis("off")
    ax.text(0, 1.02, query, family="monospace", fontsize=7.5, transform=ax.transAxes, color=NAVY)
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.3)
    for (row, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d0d7e2")
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", weight="bold")
    return _save(fig, out, "select_user_scores")


def dashboard_preview(r: Dict[str, pd.DataFrame], summary: Dict, out: Path) -> Path:
    """Layout preview of the dashboard's executive-summary page, drawn from the same tables."""
    users, eng, exp = r["user_behaviour"], r["user_engagement"], r["user_experience"]
    fig = plt.figure(figsize=(12, 6.6), facecolor="#F5F7FA")
    fig.text(0.03, 0.94, "TellCo Telecom Analytics", fontsize=18, weight="bold", color=NAVY)
    fig.text(
        0.03,
        0.905,
        "Executive summary  ·  preview rendered from the feature-store tables",
        fontsize=9,
        color="#5b6575",
    )
    kpis = [
        ("Subscribers", f"{len(users):,}"),
        ("Total volume", f"{users['total_data'].sum() / 1e12:.1f} TB"),
        ("Medium/high engaged", f"{(eng['engagement_segment'] != 'Low engagement').mean():.0%}"),
        ("Poor-experience users", f"{(exp['experience_segment'] == 'Poor experience').mean():.1%}"),
    ]
    for i, (label, value) in enumerate(kpis):
        ax = fig.add_axes([0.03 + i * 0.24, 0.74, 0.22, 0.13])
        ax.axis("off")
        ax.add_patch(
            plt.Rectangle((0, 0), 1, 1, color="white", ec="#d0d7e2", transform=ax.transAxes)
        )
        ax.text(0.06, 0.68, label, fontsize=8.5, color="#5b6575", transform=ax.transAxes)
        ax.text(0.06, 0.2, value, fontsize=17, weight="bold", color=NAVY, transform=ax.transAxes)
    a1 = fig.add_axes([0.05, 0.08, 0.38, 0.55])
    seg = eng["engagement_segment"].value_counts()
    a1.pie(
        seg.values,
        labels=seg.index,
        autopct="%1.0f%%",
        colors=[SEG_COLORS[s] for s in seg.index],
        wedgeprops=dict(width=0.45, edgecolor="white"),
        textprops=dict(fontsize=8),
    )
    a1.set_title("Engagement segments")
    a2 = fig.add_axes([0.57, 0.1, 0.38, 0.5])
    apps_ = r["app_totals"].iloc[::-1]
    a2.barh(apps_["application"], apps_["share"] * 100, color=TEAL)
    a2.set_title("Share of traffic by application (%)")
    a2.set_facecolor("#F5F7FA")
    return _save(fig, out, "dashboard_preview")
