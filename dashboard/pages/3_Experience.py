"""User experience page (Task 4)."""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent.parent.parent))

from dashboard.components.charts import (  # noqa: E402
    SEGMENT_COLORS,
    plot_bar,
    plot_pie,
    plot_scatter,
)


def render_experience(store):
    st.header("📶 User Experience")
    exp = store["user_experience"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg RTT", f"{exp['avg_rtt'].mean():.0f} ms")
    c2.metric("Avg throughput", f"{exp['avg_throughput'].mean() / 1e3:.1f} Mbps")
    c3.metric("Avg TCP retransmission", f"{exp['avg_tcp_retransmission'].mean() / 1e6:.2f} MB")

    st.subheader("Top, bottom and most frequent values")
    tbf = store["experience_top_bottom_freq"]
    metric = st.selectbox("Metric", tbf["metric"].unique())  # noqa: F841 (used via @metric)
    cols = st.columns(3)
    for col, (kind, title) in zip(
        cols, [("top", "Top 10"), ("bottom", "Bottom 10"), ("most_frequent", "Most frequent 10")]
    ):
        col.markdown(f"**{title}**")
        col.dataframe(
            tbf.query("metric == @metric and kind == @kind")[["rank", "value"]],
            hide_index=True,
            use_container_width=True,
        )

    st.subheader("Per handset type")
    h = store["handset_experience"]
    left, right = st.columns(2)
    left.plotly_chart(
        plot_bar(
            h.sort_values("avg_throughput", ascending=False).head(10),
            "avg_throughput",
            "handset_type",
            "Average throughput (kbps)",
        ),
        use_container_width=True,
    )
    right.plotly_chart(
        plot_bar(
            h.sort_values("avg_tcp", ascending=False).head(10),
            "avg_tcp",
            "handset_type",
            "Average TCP retransmission (bytes)",
        ),
        use_container_width=True,
    )

    st.subheader("Experience clusters (k-means, k = 3)")
    left, right = st.columns([2, 1])
    sample = exp.sample(min(6000, len(exp)), random_state=1)
    left.plotly_chart(
        plot_scatter(
            sample,
            "avg_tcp_retransmission",
            "avg_throughput",
            "experience_segment",
            "TCP retransmission vs throughput",
            color_map=SEGMENT_COLORS,
        ),
        use_container_width=True,
    )
    counts = exp["experience_segment"].value_counts()
    right.plotly_chart(
        plot_pie(counts.values, counts.index, "Users per cluster", color_map=SEGMENT_COLORS),
        use_container_width=True,
    )
    st.dataframe(store["experience_cluster_stats"], hide_index=True, use_container_width=True)
