"""Adaptive Light/Dark HTML data table component with tabular numeric alignment."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st


def render_data_table(
    df: pd.DataFrame,
    max_height_px: int = 320,
    max_rows: int = 200,
    float_precision: int = 4,
) -> None:
    """Render a theme-adaptive crisp HTML table instead of light-locked canvas grids."""
    if df.empty:
        return

    view = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in view.columns)

    rows_html: list[str] = []
    for row in view.itertuples(index=False, name=None):
        tds: list[str] = []
        for val in row:
            if pd.isna(val):
                cell_txt = "—"
            elif isinstance(val, float):
                cell_txt = f"{val:.{float_precision}f}".rstrip("0").rstrip(".") if "." in f"{val:.{float_precision}f}" else f"{val}"
                if cell_txt == "":
                    cell_txt = "0"
            else:
                cell_txt = str(val)
            tds.append(f"<td>{html.escape(cell_txt)}</td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    st.markdown(
        f'<div class="ember-table-wrap" style="max-height:{int(max_height_px)}px;">'
        f'<table class="ember-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        f"</table></div>",
        unsafe_allow_html=True,
    )
    if len(df) > max_rows:
        st.caption(f"Showing top {max_rows:,} of {len(df):,} rows (download CSV for full dataset).")
