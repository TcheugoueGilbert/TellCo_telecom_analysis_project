"""Executive summary page: key numbers and the investment recommendation."""

import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent.parent.parent))

from dashboard.components.charts import SEGMENT_COLORS, plot_bar, plot_pie  # noqa: E402


def render_summary(store):
    st.header("🧭 Executive summary")
    users, eng, exp = store["user_behaviour"], store["user_engagement"], store["user_experience"]
    apps = store["app_totals"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Subscribers", f"{len(users):,}")
    c2.metric("Total volume", f"{users['total_data'].sum() / 1e12:.1f} TB")
    c3.metric(
        "Highly / medium engaged", f"{(eng['engagement_segment'] != 'Low engagement').mean():.0%}"
    )
    c4.metric(
        "Poor-experience users", f"{(exp['experience_segment'] == 'Poor experience').mean():.1%}"
    )

    left, right = st.columns(2)
    left.plotly_chart(
        plot_pie(
            *[eng["engagement_segment"].value_counts().pipe(lambda s: (s.values, s.index))][0],
            "Engagement segments",
            color_map=SEGMENT_COLORS,
        ),
        use_container_width=True,
    )
    right.plotly_chart(
        plot_bar(apps, "share", "application", "Share of traffic by application"),
        use_container_width=True,
    )

    gaming = float(apps.loc[apps["application"] == "gaming", "share"].iloc[0])
    low = (eng["engagement_segment"] == "Low engagement").mean()
    st.subheader("What the data says")
    st.markdown(
        f"- **Gaming and 'other' traffic dominate** the network ({gaming:.0%} of volume is gaming): "
        "capacity planning and pricing should be built around them.\n"
        f"- **{low:.0%} of subscribers are low-engagement** (about one short session in the month): the main "
        "growth lever is activation, not acquisition.\n"
        "- **A small group of subscribers suffers very high TCP retransmission**; fixing the cells serving "
        "them is the cheapest satisfaction win.\n"
        "- **Handset mix**: Apple leads, and the most frequent model is a Huawei home router, so "
        "fixed-wireless is a real revenue line."
    )
    st.info(
        "Caveat: the packaged dump holds ~36k sessions (about one quarter of the original ~150k-session "
        "challenge dataset) over a single month, so conclusions are directional."
    )
