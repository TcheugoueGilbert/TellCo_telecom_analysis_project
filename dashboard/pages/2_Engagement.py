"""User engagement page (Task 3)."""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent.parent.parent))

from dashboard.components.charts import (  # noqa: E402
    SEGMENT_COLORS,
    plot_bar,
    plot_line,
    plot_pie,
    plot_scatter,
)

METRICS = {
    "sessions_frequency": "Sessions",
    "session_duration": "Duration (ms)",
    "total_traffic": "Traffic (bytes)",
}


def render_engagement(store):
    st.header("📊 User Engagement")
    eng = store["user_engagement"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users", f"{len(eng):,}")
    c2.metric("Avg sessions / user", f"{eng['sessions_frequency'].mean():.2f}")
    c3.metric("Avg duration / user", f"{eng['session_duration'].mean() / 6e4:.1f} min")
    c4.metric("Avg traffic / user", f"{eng['total_traffic'].mean() / 1e6:.0f} MB")

    st.subheader("Top 10 customers per metric")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)
    top = store["top10_engagement"]
    st.dataframe(
        top[top["metric"] == metric][["msisdn", "value"]].astype({"msisdn": "int64"}),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Engagement clusters (k-means, k = 3)")
    left, right = st.columns([2, 1])
    sample = eng.sample(min(6000, len(eng)), random_state=1)
    left.plotly_chart(
        plot_scatter(
            sample,
            "session_duration",
            "total_traffic",
            "engagement_segment",
            "Duration vs traffic by cluster",
            color_map=SEGMENT_COLORS,
        ),
        use_container_width=True,
    )
    counts = eng["engagement_segment"].value_counts()
    right.plotly_chart(
        plot_pie(counts.values, counts.index, "Users per cluster", color_map=SEGMENT_COLORS),
        use_container_width=True,
    )
    st.dataframe(store["engagement_cluster_stats"], hide_index=True, use_container_width=True)

    st.subheader("Optimal k (elbow method)")
    st.plotly_chart(
        plot_line(store["engagement_elbow"], "k", "inertia", "Inertia vs k"),
        use_container_width=True,
    )

    st.subheader("Applications")
    apps = store["app_totals"].head(3)
    left, right = st.columns(2)
    left.plotly_chart(
        plot_bar(apps, "total_bytes", "application", "Top 3 applications (bytes)"),
        use_container_width=True,
    )
    app = right.selectbox(  # noqa: F841 (used in query via @app)
        "Top 10 users for application", store["top10_per_app"]["application"].unique()
    )
    right.dataframe(
        store["top10_per_app"]
        .query("application == @app")[["msisdn", "traffic_bytes"]]
        .astype({"msisdn": "int64"}),
        hide_index=True,
        use_container_width=True,
    )
