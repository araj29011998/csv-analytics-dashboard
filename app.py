"""
app.py

Main entry point for the CSV Analytics Dashboard built with Streamlit.

How to run (from project root):
    streamlit run app.py
"""

import streamlit as st
from src.dashboard import run_dashboard


def main() -> None:
    """
    Configure the Streamlit page and delegate the UI rendering
    to the dashboard module.
    """
    st.set_page_config(
        page_title="CSV Analytics Dashboard",
        page_icon="📊",
        layout="wide",                 # use full browser width
        initial_sidebar_state="expanded",
    )

    # Hand over control to the dashboard
    run_dashboard()


if __name__ == "__main__":
    main()
