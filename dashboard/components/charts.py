"""Reusable Plotly chart helpers shared by the dashboard pages."""

import plotly.express as px

PALETTE = ["#1F3A5F", "#1B998B", "#F28F3B", "#8D99AE", "#D1495B", "#4C9F70", "#6C5B7B"]
SEGMENT_COLORS = {
    "Low engagement": "#8D99AE",
    "Medium engagement": "#1B998B",
    "High engagement": "#1F3A5F",
    "Good experience": "#4C9F70",
    "Basic experience": "#F28F3B",
    "Poor experience": "#D1495B",
}


def _style(fig, height=380):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        template="plotly_white",
        title_font_size=15,
    )
    return fig


def plot_bar(df, x, y, title, labels=None, orientation="h", color=None, height=380):
    fig = px.bar(
        df,
        x=x,
        y=y,
        orientation=orientation,
        title=title,
        labels=labels or {},
        color=color,
        color_discrete_sequence=PALETTE,
    )
    if orientation == "h":
        fig.update_yaxes(autorange="reversed")
    return _style(fig, height)


def plot_pie(values, names, title, hole=0.45, color_map=None):
    fig = px.pie(
        values=values,
        names=names,
        title=title,
        hole=hole,
        color=names,
        color_discrete_map=color_map or {},
        color_discrete_sequence=PALETTE,
    )
    return _style(fig)


def plot_scatter(df, x, y, color, title, labels=None, color_map=None, opacity=0.55, height=420):
    fig = px.scatter(
        df,
        x=x,
        y=y,
        color=color,
        title=title,
        labels=labels or {},
        opacity=opacity,
        color_discrete_map=color_map or {},
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(marker=dict(size=4))
    return _style(fig, height)


def plot_line(df, x, y, title, labels=None, log_y=False, color=None):
    fig = px.line(
        df,
        x=x,
        y=y,
        title=title,
        labels=labels or {},
        markers=True,
        log_y=log_y,
        color=color,
        color_discrete_sequence=PALETTE,
    )
    return _style(fig)


def plot_heatmap(matrix, title):
    fig = px.imshow(
        matrix, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=title
    )
    return _style(fig, 460)
