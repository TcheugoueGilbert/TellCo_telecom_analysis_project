"""User satisfaction page (Task 5)."""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent.parent.parent))

from dashboard.components.charts import plot_bar, plot_line, plot_scatter  # noqa: E402


def render_satisfaction(store):
    st.header("😊 User Satisfaction")
    scores = store["user_scores"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg engagement score", f"{scores['engagement_score'].mean():.2f}")
    c2.metric("Avg experience score", f"{scores['experience_score'].mean():.2f}")
    c3.metric("Avg satisfaction score", f"{scores['satisfaction_score'].mean():.2f}")

    st.subheader("Top 10 satisfied customers")
    st.dataframe(
        store["top10_satisfied"].astype({"msisdn": "int64"}).round(3),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Satisfaction clusters (k-means, k = 2)")
    sample = scores.sample(min(6000, len(scores)), random_state=1).assign(
        cluster=lambda d: "Cluster " + d["satisfaction_cluster"].astype(str)
    )
    st.plotly_chart(
        plot_scatter(
            sample,
            "engagement_score",
            "experience_score",
            "cluster",
            "Engagement vs experience score",
        ),
        use_container_width=True,
    )
    st.dataframe(
        store["satisfaction_cluster_agg"].round(3), hide_index=True, use_container_width=True
    )

    st.subheader("Satisfaction model")
    st.dataframe(store["regression_metrics"].round(4), hide_index=True, use_container_width=True)
    left, right = st.columns(2)
    curves = store["regression_curves"].melt("iteration", var_name="series", value_name="loss")
    fig = plot_line(
        curves,
        "iteration",
        "loss",
        "Loss convergence (gradient boosting)",
        log_y=True,
        color="series",
    )
    fig.update_traces(mode="lines")
    left.plotly_chart(fig, use_container_width=True)
    right.plotly_chart(
        plot_bar(store["regression_importance"], "importance", "feature", "Feature importance"),
        use_container_width=True,
    )

    st.subheader("Look up a subscriber")
    msisdn = st.text_input("MSISDN", placeholder="e.g. 33614892860")
    if msisdn.strip().isdigit():
        row = scores[scores["msisdn"].astype("int64") == int(msisdn)]
        if len(row):
            st.dataframe(row.round(3), hide_index=True, use_container_width=True)
        else:
            st.warning("MSISDN not found")
