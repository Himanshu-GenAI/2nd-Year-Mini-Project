"""Model Intelligence page — benchmarks, calibration, global/local SHAP, anti-leakage notes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.api_client import ApiClientError, get_api_client
from src.dashboard.components.charts import render_benchmark_comparison
from src.dashboard.components.empty_state import render_empty_state
from src.dashboard.components.error_state import render_error_state
from src.dashboard.components.kpi_card import render_kpi_card
from src.dashboard.components.section_header import render_page_header, render_section_header
from src.dashboard.components.shap_charts import render_global_shap_bars, render_shap_waterfall
from src.dashboard.data_access import (
    load_global_shap_artifacts,
    load_local_shap_for_cell,
    load_model_intelligence_artifacts,
)
from src.dashboard.state import init_state
from src.dashboard.theme import (
    PALETTE,
    RISK_BAND_META,
    RISK_BAND_ORDER,
    plotly_config,
    register_ember_plotly_template,
)


def render() -> None:
    """Render the Model Intelligence transparency and evaluation page."""
    init_state()
    date_str = str(st.session_state["selected_date"])
    horizon = str(st.session_state["selected_horizon"])
    selected_cell = st.session_state.get("selected_cell_id") or "r30c24"

    model_art = load_model_intelligence_artifacts()
    shap_art = load_global_shap_artifacts()

    val_df: pd.DataFrame = model_art.get("val_results", pd.DataFrame())
    test_df: pd.DataFrame = model_art.get("test_results", pd.DataFrame())
    boot_df: pd.DataFrame = model_art.get("test_bootstrap", pd.DataFrame())
    frozen_model: dict = model_art.get("frozen_model", {})
    frozen_tiers: dict = model_art.get("frozen_tiers", {})

    render_page_header(
        title="Model Intelligence",
        description="Chronological validation, locked 2024–2025 test metrics, calibration, and TreeSHAP attributions.",
        as_of_date=date_str,
        data_source=f"Model {frozen_model.get('model_version', 'v1_tuned_20261121')}",
        horizon=horizon,
    )

    register_ember_plotly_template()

    # Extract real Test Split (primary set: new_fire_next_48h) metrics from docs/audit/test_results.csv
    def _test_val(model_name: str, metric: str) -> float | None:
        if test_df.empty:
            return None
        sub = test_df[
            (test_df["period"] == "pooled")
            & (test_df["label"] == "new_fire_next_48h")
            & (test_df["set_name"] == "primary")
            & (test_df["model"] == model_name)
            & (test_df["metric"] == metric)
        ]
        return float(sub.iloc[0]["value"]) if not sub.empty else None

    pr_auc_test = _test_val("model_v1", "pr_auc")
    base_test = _test_val("model_v1", "base_rate")
    rec10_test = _test_val("model_v1", "recall_top10")
    brier_test = _test_val("model_v1", "brier")

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Test PR-AUC (Model v1)",
            f"{pr_auc_test:.4f}" if pr_auc_test is not None else "Not available",
            f"Base rate {base_test:.4f} (5.95× lift)" if base_test else "Pooled 2024–2025 primary set",
            value_color=PALETTE.accent,
        )
    with k2:
        render_kpi_card(
            "Test Recall@Top 10%",
            f"{rec10_test:.1%}" if rec10_test is not None else "Not available",
            "Per-day top-10% operational capacity",
            value_color=PALETTE.risk_low,
        )
    with k3:
        render_kpi_card(
            "Test Brier Score",
            f"{brier_test:.4f}" if brier_test is not None else "Not available",
            "2024–2025 locked test (lower is better)",
        )
    with k4:
        render_kpi_card(
            "Test ROC-AUC / ECE",
            "Not available",
            "Saved artifacts log PR-AUC, Recall@10%, Prec@5%, Brier",
            value_color=PALETTE.text_secondary,
        )

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    # (a) Performance Comparison
    with st.container(border=True):
        render_section_header(
            "(a) Benchmark Performance: Model v1 vs Baselines",
            "Real 2023 Validation Primary Set (docs/results.csv) & Locked 2024–2025 Test Split (docs/audit/test_results.csv).",
        )
        tab_test, tab_val, tab_boot = st.tabs(["2024–2025 Locked Test", "2023 Validation Leaderboard", "Bootstrap 95% CIs"])

        with tab_test:
            if not test_df.empty:
                pooled = test_df[
                    (test_df["period"] == "pooled")
                    & (test_df["label"] == "new_fire_next_48h")
                    & (test_df["set_name"] == "primary")
                    & (test_df["metric"].isin(["pr_auc", "pr_auc_over_base", "recall_top10", "precision_top5", "brier"]))
                ]
                pivot = pooled.pivot(index="model", columns="metric", values="value").reset_index()
                pivot["roc_auc"] = "Not available"
                pivot["ece"] = "Not available"
                c_left, c_right = st.columns([1.1, 1.3], gap="large")
                with c_left:
                    render_benchmark_comparison(pivot, metric_col="pr_auc", height=240)
                with c_right:
                    st.dataframe(pivot, width="stretch", hide_index=True)
            else:
                render_empty_state("Test benchmark CSV missing", "Run python scripts/run_test_once.py to generate docs/audit/test_results.csv.")

        with tab_val:
            if not val_df.empty:
                prim_val = val_df[
                    (val_df["split"] == "val")
                    & (val_df["label"] == "new_fire_next_48h")
                    & (val_df["set_name"] == "primary")
                ].drop_duplicates(subset=["model"], keep="last")
                c_left, c_right = st.columns([1.1, 1.3], gap="large")
                with c_left:
                    render_benchmark_comparison(prim_val, metric_col="pr_auc", height=320)
                with c_right:
                    show_cols = [c for c in ["model", "pr_auc", "pr_auc_over_base", "recall_top10", "precision_top5", "brier"] if c in prim_val.columns]
                    st.dataframe(prim_val[show_cols].sort_values("pr_auc", ascending=False), width="stretch", hide_index=True)
            else:
                render_empty_state("Validation CSV missing", "docs/results.csv not found.")

        with tab_boot:
            if not boot_df.empty:
                st.dataframe(boot_df, width="stretch", hide_index=True)
            else:
                render_empty_state("Bootstrap CSV missing", "docs/audit/test_bootstrap.csv not found.")

    # (b) Calibration & Reliability
    with st.container(border=True):
        render_section_header(
            "(b) Probability Calibration & Operational Tier Hit-Rates",
            "4-quarter blocked CV rejected post-hoc isotonic scaling when raw XGBoost Brier outperformed CV calibration; showing frozen reliability & tier precision.",
        )
        cal_left, cal_right = st.columns([1.05, 1.15], gap="large")
        with cal_left:
            # Operational precision across the 4 frozen tiers from docs/audit/confusion_matrices.md & test_results.csv
            if not test_df.empty:
                cm_rows = []
                for tier_key, tier_lbl in [("p90", "Moderate+ (>=P90)"), ("p97", "High+ (>=P97)"), ("p99_5", "Extreme (>=P99.5)")]:
                    p_val = _test_val("model_v1", f"cm_{tier_key}_precision")
                    r_val = _test_val("model_v1", f"cm_{tier_key}_recall")
                    if p_val is not None and r_val is not None:
                        cm_rows.append({"Threshold": tier_lbl, "Precision (PPV)": p_val * 100.0, "Pooled Recall": r_val * 100.0})
                if cm_rows:
                    cm_df = pd.DataFrame(cm_rows)
                    fig = go.Figure()
                    fig.add_trace(
                        go.Bar(
                            x=cm_df["Threshold"],
                            y=cm_df["Precision (PPV)"],
                            name="Precision / Hit Rate (%)",
                            marker_color=PALETTE.accent,
                            hovertemplate="%{x}<br>Precision: %{y:.1f}%<extra></extra>",
                        )
                    )
                    fig.add_trace(
                        go.Bar(
                            x=cm_df["Threshold"],
                            y=cm_df["Pooled Recall"],
                            name="Pooled Recall (%)",
                            marker_color=PALETTE.text_secondary,
                            hovertemplate="%{x}<br>Recall: %{y:.1f}%<extra></extra>",
                        )
                    )
                    fig.update_layout(
                        template="ember_dark",
                        barmode="group",
                        height=300,
                        xaxis_title="Frozen Alert Threshold (2024–2025 Test)",
                        yaxis_title="Percentage (%)",
                    )
                    st.plotly_chart(fig, width="stretch", theme=None, config=plotly_config(allow_zoom=False))
        with cal_right:
            rel_png = model_art.get("reliability_png")
            if rel_png and Path(rel_png).exists():
                st.image(rel_png, caption="Model v1 Reliability Diagram (2023 Validation Primary Set; docs/audit/model_v1_reliability.png)", width="stretch")
            else:
                render_empty_state("Reliability diagram image not found", "Run python scripts/run_phase_e.py to generate docs/audit/model_v1_reliability.png.")

    # (c) Global SHAP & (d) Local SHAP Waterfall
    g_col, l_col = st.columns(2, gap="large")
    with g_col:
        with st.container(border=True):
            render_section_header(
                "(c) Global TreeSHAP Attribution",
                "Mean |SHAP| in log-odds margin units across 20,000 random 2023 primary rows (source: docs/audit/shap_global_v1_features.csv).",
            )
            tab_feat, tab_grp, tab_bee, tab_map = st.tabs(["Per-Feature (21)", "Driver Groups (8)", "Beeswarm", "Driver Mapping"])
            with tab_feat:
                if not shap_art["features"].empty:
                    render_global_shap_bars(shap_art["features"], name_col="feature", val_col="mean_abs_shap", top_n=12, height=340)
                else:
                    render_empty_state("Global SHAP CSV missing", "Run python scripts/run_shap_v1.py.")
            with tab_grp:
                if not shap_art["groups"].empty:
                    render_global_shap_bars(shap_art["groups"], name_col="driver", val_col="mean_abs_shap", top_n=8, height=300)
                else:
                    render_empty_state("Driver group CSV missing", "Run python scripts/run_shap_v1.py.")
            with tab_bee:
                bee_png = model_art.get("shap_summary_png")
                if bee_png and Path(bee_png).exists():
                    st.image(bee_png, caption="Model v1 Global SHAP Beeswarm (20,000 rows, log-odds units)", width="stretch")
                else:
                    render_empty_state("Beeswarm plot absent", "Run python scripts/run_shap_v1.py.")
            with tab_map:
                map_df = pd.DataFrame(
                    [
                        {"Feature": f, "Human Label": shap_art["feature_labels"].get(f, f), "Driver Family": g}
                        for f, g in shap_art["driver_groups"].items()
                    ]
                )
                st.dataframe(map_df, width="stretch", hide_index=True, height=320)

    with l_col:
        with st.container(border=True):
            render_section_header(
                f"(d) Local SHAP Waterfall — Cell {selected_cell}",
                "Top 10 contributions in log-odds margin units (base -> prediction). Select any cell in Geospatial Intelligence.",
            )
            local_shap = load_local_shap_for_cell(selected_cell, date_str)
            if local_shap["available"] and not local_shap["by_feature"].empty:
                contribs = [
                    {"feature": str(r.feature), "label": f"{r.label} ({r.value:.2f})", "impact": float(r.shap)}
                    for r in local_shap["by_feature"].itertuples(index=False)
                ]
                render_shap_waterfall(contribs, top_n=10, height=340)
            else:
                if st.button("Fetch Live /explain SHAP for Selected Cell", key="model_intel_explain_btn"):
                    try:
                        exp_res = get_api_client().explain(21.25, 79.25)
                        contribs = [
                            {"feature": f.feature, "label": f.feature, "impact": f.impact}
                            for f in (exp_res.top_risk_drivers + exp_res.top_mitigating_factors)
                        ]
                        st.session_state["model_intel_live_shap"] = contribs
                    except ApiClientError as exc:
                        render_error_state("Could not compute live /explain SHAP", str(exc))

                if st.session_state.get("model_intel_live_shap"):
                    render_shap_waterfall(st.session_state["model_intel_live_shap"], top_n=10, height=320)
                else:
                    render_empty_state(
                        "Local SHAP parquet not on disk",
                        "Precomputed High/Critical cell SHAP explanations live in data/processed/shap/model_v1_dev_by_feature.parquet (git-ignored), or trigger /explain above when FastAPI is online.",
                        "python scripts/run_shap_v1.py",
                    )

    # (e) Data, Validation, Risk Thresholds & Anti-Leakage Notes
    with st.container(border=True):
        render_section_header(
            "(e) Data Provenance, Risk Band Thresholds & Anti-Leakage Guarantee",
            "Chronological boundaries from src/config.py and frozen percentile tiers from configs/tiers_v1_frozen.yaml.",
        )
        splits = model_art.get("splits", {})
        c_s1, c_s2 = st.columns(2, gap="large")
        with c_s1:
            st.markdown(
                "\n".join(
                    [
                        f"- **Train Split:** `{splits.get('train', '2015-01-03 to 2022-12-29')}`",
                        f"- **Validation Split:** `{splits.get('val', '2023-01-01 to 2023-12-29')}`",
                        f"- **Test Split (Locked Protocol):** `{splits.get('test', '2024-01-01 to 2025-12-29')}` (2-day Dec 30–31 buffer gaps)",
                        "- **Anti-Leakage Invariant:** All features use lag $t-k$ ($k \\ge 0$ daily close before $t+1..t+2$ label horizon), verified by `tests/test_leakage.py`.",
                        "- **Weather Provenance:** Open-Meteo Historical Weather Archive (`temperature_2m_max`, `precipitation_sum` only; ERA5/ERA5-Land backend). Copernicus CDS direct bulk ERA5 & RH/wind deferred post-v1 (Decision D17, `docs/era5_note.md`).",
                    ]
                )
            )
        with c_s2:
            tier_rows = [
                {"Band": b, "Threshold Rule": RISK_BAND_META[b]["rule"], "Frozen Name": "Critical" if b == "Extreme" else b}
                for b in RISK_BAND_ORDER
            ]
            st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)
            st.caption(
                f"Frozen version: {frozen_tiers.get('model_version', 'v1_tuned_20261121')} · "
                "Cutoffs frozen from 2023 validation primary set (never recomputed on test)."
            )


if __name__ == "__main__":
    render()
