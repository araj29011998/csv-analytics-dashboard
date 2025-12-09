"""
src/dashboard.py

Core logic for the CSV Analytics Dashboard built with Streamlit.

Features:
- Upload a CSV file via the UI.
- Choose a data cleaning strategy:
    * Original data
    * Drop rows with missing values
    * Fill missing numeric values with column means
- Automatic detection of numeric and categorical columns.
- Sidebar filters:
    * Categorical column filter (multi-select values)
    * Numeric column range filter (slider)
- Beautiful dashboard:
    * Summary metrics (rows, columns, missing values)
    * Data preview
    * Descriptive statistics
    * Interactive charts (bar/column, pie, line)
- Optional custom CSS from assets/style.css (if present).
"""

from __future__ import annotations

import io
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# =========================
# Utility functions
# =========================
def _load_local_css(path: str) -> None:
    """
    Load a local CSS file and inject styles into the Streamlit app.
    This is optional; if the file does not exist, nothing happens.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        # Silently ignore if CSS file is missing
        return


@st.cache_data(show_spinner=False)
def _load_csv_from_bytes(file_bytes: bytes) -> pd.DataFrame:
    """
    Load a CSV file from its raw bytes into a pandas DataFrame.
    Using cache_data to avoid re-reading on every interaction.
    """
    buffer = io.BytesIO(file_bytes)
    df = pd.read_csv(buffer)
    return df


def _get_cleaned_variants(df_raw: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Given the raw DataFrame, return a dictionary of different cleaned variants:
    - 'Original': the original data (unchanged).
    - 'Drop rows with missing values': drop any rows that contain NaNs.
    - 'Fill numeric NaNs with mean': fill numeric NaNs with column means.
    """
    variants: Dict[str, pd.DataFrame] = {}

    # Original
    variants["Original"] = df_raw

    # Drop rows with any missing values
    df_dropna = df_raw.dropna(how="any")
    variants["Drop rows with missing values"] = df_dropna

    # Fill numeric NaNs with mean
    df_mean = df_raw.copy()
    numeric_cols = df_mean.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        mean_value = df_mean[col].mean()
        # Only fill if there are missing values
        if df_mean[col].isna().any():
            df_mean[col] = df_mean[col].fillna(mean_value)

    variants["Fill numeric NaNs with mean"] = df_mean

    return variants


def _apply_filters(
    df: pd.DataFrame,
    cat_col: str | None,
    cat_selected_values: List[str] | None,
    num_col: str | None,
    num_min: float | None,
    num_max: float | None,
) -> pd.DataFrame:
    """
    Apply categorical and numeric filters to the DataFrame.
    """
    filtered_df = df.copy()

    # Categorical filter
    if cat_col is not None and cat_selected_values:
        filtered_df = filtered_df[filtered_df[cat_col].isin(cat_selected_values)]

    # Numeric range filter
    if num_col is not None and num_min is not None and num_max is not None:
        filtered_df = filtered_df[
            (filtered_df[num_col] >= num_min) & (filtered_df[num_col] <= num_max)
        ]

    return filtered_df


def _get_basic_stats(df: pd.DataFrame) -> Tuple[int, int, int]:
    """
    Return basic statistics: number of rows, number of columns, total missing values.
    """
    num_rows, num_cols = df.shape
    total_missing = int(df.isna().sum().sum())
    return num_rows, num_cols, total_missing


# =========================
# Main dashboard function
# =========================
def run_dashboard() -> None:
    """
    Orchestrates the entire dashboard UI.
    This function is called from app.py.
    """
    # Optional: load custom CSS (if you create assets/style.css)
    _load_local_css("assets/style.css")

    st.title("📊 CSV Analytics Dashboard")
    st.write(
        "Upload any CSV file and explore it with filters, statistics, and interactive charts."
    )

    # ================
    # Sidebar: Upload
    # ================
    st.sidebar.header("Upload & Settings")

    uploaded_file = st.sidebar.file_uploader(
        "Upload your CSV file",
        type=["csv"],
        help="Upload a CSV file to generate the dashboard.",
    )

    if uploaded_file is None:
        st.info("👈 Please upload a CSV file from the sidebar to get started.")
        return

    # Load data
    file_bytes = uploaded_file.getvalue()
    df_raw = _load_csv_from_bytes(file_bytes)

    if df_raw.empty:
        st.error("The uploaded CSV appears to be empty. Please check the file.")
        return

    # ================
    # Cleaning options
    # ================
    cleaning_variants = _get_cleaned_variants(df_raw)

    cleaning_option_label_map: Dict[str, str] = {
        "Original": "Use original data (no cleaning)",
        "Drop rows with missing values": "Drop rows with missing values",
        "Fill numeric NaNs with mean": "Fill numeric NaNs with column means",
    }

    # Show radio options in sidebar with user-friendly labels
    selected_label = st.sidebar.radio(
        "Data cleaning strategy",
        options=list(cleaning_option_label_map.values()),
        index=0,
    )

    # Map back from label to variant key
    inverse_map = {v: k for k, v in cleaning_option_label_map.items()}
    selected_variant_key = inverse_map[selected_label]
    df_selected = cleaning_variants[selected_variant_key]

    # ================
    # Detect column types
    # ================
    numeric_cols = df_selected.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_selected.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # ==================
    # Sidebar: Filters
    # ==================
    st.sidebar.header("Filters")

    # Categorical filter
    cat_col: str | None = None
    cat_selected_values: List[str] | None = None

    if categorical_cols:
        cat_col = st.sidebar.selectbox(
            "Categorical column to filter (optional)",
            options=["(None)"] + categorical_cols,
            index=0,
        )
        if cat_col == "(None)":
            cat_col = None
        else:
            unique_values = df_selected[cat_col].dropna().unique().tolist()
            unique_values_sorted = sorted(map(str, unique_values))

            cat_selected_values = st.sidebar.multiselect(
                f"Select values for '{cat_col}'",
                options=unique_values_sorted,
                default=unique_values_sorted,
                help="Unselect values to filter them out.",
            )

    # Numeric range filter
    num_col: str | None = None
    num_min: float | None = None
    num_max: float | None = None

    if numeric_cols:
        num_col = st.sidebar.selectbox(
            "Numeric column to filter by range (optional)",
            options=["(None)"] + numeric_cols,
            index=0,
        )
        if num_col == "(None)":
            num_col = None
        else:
            col_min = float(df_selected[num_col].min())
            col_max = float(df_selected[num_col].max())
            num_min, num_max = st.sidebar.slider(
                f"Range for '{num_col}'",
                min_value=col_min,
                max_value=col_max,
                value=(col_min, col_max),
            )

    # Apply filters to chosen variant
    df_filtered = _apply_filters(
        df=df_selected,
        cat_col=cat_col,
        cat_selected_values=cat_selected_values,
        num_col=num_col,
        num_min=num_min,
        num_max=num_max,
    )

    # ==================
    # Main Layout: Tabs
    # ==================
    tab_summary, tab_charts, tab_data = st.tabs(
        ["📌 Summary", "📈 Charts", "📄 Data"]
    )

    # -------- Summary Tab --------
    with tab_summary:
        st.subheader("Dataset Overview")

        num_rows, num_cols, total_missing = _get_basic_stats(df_filtered)
        orig_rows, orig_cols, orig_missing = _get_basic_stats(df_raw)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Rows (after cleaning & filters)",
                value=f"{num_rows:,}",
                delta=f"Original: {orig_rows:,}",
            )
        with col2:
            st.metric(
                label="Columns",
                value=f"{num_cols:,}",
                delta=f"Original: {orig_cols:,}",
            )
        with col3:
            st.metric(
                label="Missing values (after cleaning)",
                value=f"{total_missing:,}",
                delta=f"Original: {orig_missing:,}",
            )

        st.markdown("---")
        st.subheader("Missing Values per Column (Current View)")
        missing_per_col = df_filtered.isna().sum()
        if missing_per_col.sum() == 0:
            st.success("No missing values in the current dataset view.")
        else:
            st.dataframe(missing_per_col.to_frame("missing_count"))

        if numeric_cols:
            st.markdown("---")
            st.subheader("Descriptive Statistics (Numeric Columns)")
            st.dataframe(df_filtered[numeric_cols].describe().T)

    # -------- Charts Tab --------
    with tab_charts:
        st.subheader("Interactive Charts")

        if df_filtered.empty:
            st.warning(
                "No data available after applying filters. "
                "Try relaxing the filters or changing the cleaning strategy."
            )
        else:
            # Chart type selection
            chart_type = st.selectbox(
                "Select chart type",
                options=["Bar / Column", "Pie", "Line"],
            )

            if chart_type == "Bar / Column":
                if not numeric_cols and not categorical_cols:
                    st.info(
                        "Bar/Column charts require at least one numeric and one categorical column."
                    )
                else:
                    # Choose x and y
                    x_options = categorical_cols + numeric_cols
                    y_options = numeric_cols

                    if not x_options or not y_options:
                        st.info(
                            "Bar/Column charts require at least one numeric and one categorical column."
                        )
                    else:
                        x_axis = st.selectbox(
                            "X-axis column", options=x_options
                        )
                        y_axis = st.selectbox(
                            "Y-axis column (numeric)", options=y_options
                        )
                        orientation = st.radio(
                            "Orientation",
                            options=["Vertical (Column)", "Horizontal (Bar)"],
                            horizontal=True,
                        )

                        if orientation.startswith("Vertical"):
                            fig = px.bar(
                                df_filtered,
                                x=x_axis,
                                y=y_axis,
                                title=f"{y_axis} by {x_axis}",
                            )
                        else:
                            fig = px.bar(
                                df_filtered,
                                x=y_axis,
                                y=x_axis,
                                title=f"{y_axis} by {x_axis}",
                                orientation="h",
                            )

                        st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Pie":
                if not categorical_cols or not numeric_cols:
                    st.info(
                        "Pie charts require at least one categorical and one numeric column."
                    )
                else:
                    cat_for_pie = st.selectbox(
                        "Categorical column (Pie slices)",
                        options=categorical_cols,
                    )
                    num_for_pie = st.selectbox(
                        "Numeric column (Slice size)",
                        options=numeric_cols,
                    )

                    fig = px.pie(
                        df_filtered,
                        names=cat_for_pie,
                        values=num_for_pie,
                        title=f"{num_for_pie} distribution by {cat_for_pie}",
                    )
                    st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Line":
                if not numeric_cols:
                    st.info("Line charts require at least one numeric column.")
                else:
                    x_axis_line = st.selectbox(
                        "X-axis column (often a time or index column)",
                        options=df_filtered.columns,
                    )
                    y_axis_line = st.selectbox(
                        "Y-axis column (numeric)", options=numeric_cols
                    )

                    fig = px.line(
                        df_filtered,
                        x=x_axis_line,
                        y=y_axis_line,
                        title=f"{y_axis_line} over {x_axis_line}",
                    )
                    st.plotly_chart(fig, use_container_width=True)

    # -------- Data Tab --------
    with tab_data:
        st.subheader("Data (Current View)")

        st.dataframe(df_filtered, use_container_width=True)

        st.markdown("---")
        st.subheader("Download Current View as CSV")

        csv_export = df_filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="💾 Download filtered data as CSV",
            data=csv_export,
            file_name="csv_analytics_dashboard_filtered.csv",
            mime="text/csv",
        )
