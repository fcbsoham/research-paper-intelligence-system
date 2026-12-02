"""Entry point: ``streamlit run app/streamlit_app.py``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from rpis.config import ConfigError, Settings  # noqa: E402
from rpis.embeddings import ModelLoadError  # noqa: E402
from rpis.logging_setup import configure_logging  # noqa: E402
from rpis.services import build_services, reset_index  # noqa: E402
from rpis.ui import render  # noqa: E402
from rpis.vector_store import IndexCorruptError, ModelMismatchError  # noqa: E402

st.set_page_config(page_title="Research Paper Intelligence", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading models and index...")
def get_settings() -> Settings:
    settings = Settings.from_env()
    configure_logging(settings.log_level, settings.log_dir / "rpis.log")
    return settings


@st.cache_resource(show_spinner="Loading models and index...")
def get_services():
    return build_services(get_settings())


def main() -> None:
    try:
        settings = get_settings()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()
    try:
        services = get_services()
    except (ModelMismatchError, IndexCorruptError) as exc:
        st.error(f"The saved index cannot be used: {exc}")
        st.warning("You can delete the saved index and re-upload your papers (the PDFs you uploaded are not stored).")
        if st.checkbox("I understand this deletes the index and embedding cache") and st.button("Reset index"):
            reset_index(settings)
            get_services.clear()
            st.rerun()
        st.stop()
    except ModelLoadError as exc:
        st.error(str(exc))
        st.stop()
    render(services)


main()
