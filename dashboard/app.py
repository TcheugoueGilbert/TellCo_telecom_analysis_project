"""
TellCo Telecom Analytics - Streamlit dashboard.

Reads the feature store written by ``scripts/run_pipeline.py``.
Launch with:  streamlit run dashboard/app.py
"""

import importlib.util
import sys
from pathlib import Path

import streamlit as st

sys.path.append(str(Path(__file__).parent.parent))

from dashboard.store import default_db_url, load_store, missing_tables  # noqa: E402

st.set_page_config(
    page_title="TellCo Telecom Analytics",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>
 .main-header {font-size: 2.2rem; font-weight: 700; color: #1F3A5F; margin-bottom: .2rem;}
 .sub-header {color: #5b6575; margin-bottom: 1.2rem;}
</style>
""",
    unsafe_allow_html=True,
)

PAGES_DIR = Path(__file__).parent / "pages"
PAGES = {
    "Executive summary": ("0_Summary.py", "render_summary"),
    "User overview": ("1_Overview.py", "render_overview"),
    "Engagement": ("2_Engagement.py", "render_engagement"),
    "Experience": ("3_Experience.py", "render_experience"),
    "Satisfaction": ("4_Satisfaction.py", "render_satisfaction"),
}


def load_page_module(file_name: str):
    """Import a numbered page file (names starting with a digit are not importable)."""
    path = PAGES_DIR / file_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_data(show_spinner="Loading feature store...")
def cached_store(db_url: str):
    return load_store(db_url)


def main() -> None:
    st.markdown('<div class="main-header">TellCo Telecom Analytics</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">User overview · engagement · experience · satisfaction</div>',
        unsafe_allow_html=True,
    )
    db_url = default_db_url()
    with st.sidebar:
        st.title("Navigation")
        page = st.radio("Page", list(PAGES))
        st.markdown("---")
        st.caption("Source: " + db_url.split("@")[-1])
        if st.button("🔄 Reload data"):
            st.cache_data.clear()
            st.rerun()

    try:
        missing = missing_tables(db_url)
    except Exception as exc:  # unreachable database, bad URL...
        st.error(f"Cannot reach the database: {exc}")
        return
    if missing:
        st.warning("The feature store is empty. Build it first:")
        st.code("python scripts/run_pipeline.py", language="bash")
        st.caption(f"Missing tables: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
        return

    file_name, func = PAGES[page]
    getattr(load_page_module(file_name), func)(cached_store(db_url))


if __name__ == "__main__":
    main()
