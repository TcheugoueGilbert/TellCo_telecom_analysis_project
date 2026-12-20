"""User overview page (Task 2)."""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent.parent.parent))

from dashboard.components.charts import (  # noqa: E402
    plot_bar,
    plot_heatmap,
    plot_line,
    plot_pie,
)


def render_overview(store):
    st.header("📱 User Overview")
    st.caption("Handsets, application usage and exploratory analysis of 1 month of xDR data.")

    c1, c2, c3 = st.columns(3)
    users = store["user_behaviour"]
    c1.metric("Subscribers", f"{len(users):,}")
    c2.metric("xDR sessions", f"{int(users['sessions'].sum()):,}")
    c3.metric("Total volume", f"{users['total_data'].sum() / 1e12:.1f} TB")

    st.subheader("Handsets")
    left, right = st.columns(2)
    left.plotly_chart(
        plot_bar(
            store["top_handsets"],
            "users",
            "handset_type",
            "Top 10 handsets",
            {"users": "Subscribers", "handset_type": ""},
        ),
        use_container_width=True,
    )
    right.plotly_chart(
        plot_bar(
            store["top_manufacturers"],
            "users",
            "handset_manufacturer",
            "Top 3 manufacturers",
            {"users": "Subscribers", "handset_manufacturer": ""},
        ),
        use_container_width=True,
    )
    per = store["top_handsets_per_manufacturer"]
    maker = st.selectbox("Manufacturer", per["handset_manufacturer"].unique())
    st.dataframe(
        per[per["handset_manufacturer"] == maker].drop(columns="handset_manufacturer"),
        hide_index=True,
        use_container_width=True,
    )
    st.info(
        "Marketing: Apple dominates the subscriber base, but the single most common model is a "
        "Huawei B528S router - evidence of fixed-wireless (home internet) usage worth a dedicated offer."
    )

    st.subheader("Application usage")
    apps = store["app_totals"]
    left, right = st.columns(2)
    left.plotly_chart(
        plot_bar(apps, "total_bytes", "application", "Total traffic by application (bytes)"),
        use_container_width=True,
    )
    right.plotly_chart(
        plot_pie(apps["total_bytes"], apps["application"].str.title(), "Share of traffic"),
        use_container_width=True,
    )

    st.subheader("Exploratory analysis")
    tab1, tab2, tab3, tab4 = st.tabs(["Dispersion", "Correlation", "PCA", "Duration deciles"])
    with tab1:
        st.dataframe(store["dispersion"].round(2), hide_index=True, use_container_width=True)
        st.dataframe(store["app_vs_total"].round(3), hide_index=True, use_container_width=True)
    with tab2:
        corr = store["correlation"].set_index("variable")
        st.plotly_chart(
            plot_heatmap(corr, "Correlation between application volumes"), use_container_width=True
        )
    with tab3:
        st.plotly_chart(
            plot_line(
                store["pca_variance"],
                "component",
                ["explained_variance", "cumulative"],
                "PCA explained variance",
            ),
            use_container_width=True,
        )
        st.dataframe(store["pca_loadings"].round(3), hide_index=True, use_container_width=True)
    with tab4:
        d = store["duration_deciles"].sort_values("decile")
        d["decile"] = d["decile"].astype(str)
        st.plotly_chart(
            plot_bar(d, "decile", "total_data", "Total DL+UL per duration decile", orientation="v"),
            use_container_width=True,
        )
        st.dataframe(d, hide_index=True, use_container_width=True)
    with st.expander("Data cleaning report (missing values and outliers replaced)"):
        st.dataframe(store["cleaning_report"], hide_index=True, use_container_width=True)
