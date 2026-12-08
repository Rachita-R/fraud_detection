"""Streamlit Security Operations Dashboard for Financial Fraud Detection."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from eda import (
    compute_eda_summary,
    plot_amount_distribution,
    plot_class_distribution,
    plot_class_donut,
    plot_correlation_heatmap,
    plot_fraud_vs_legit_comparison,
    plot_hourly_fraud_rate,
)
from fraud_prediction import (
    MODEL_DISCLAIMER,
    load_prediction_artifacts,
    load_sample_transactions,
    predict_transaction,
)
from model_training import (
    load_saved_metrics,
    models_exist,
    train_and_save_models,
)
from preprocessing import (
    FEATURE_COLUMNS,
    KAGGLE_DATA_PATH,
    PCA_COLUMNS,
    generate_synthetic_dataset,
    load_dataset,
)

st.set_page_config(
    page_title="AegisPay SOC | Fraud Detection Terminal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Threat Telemetry & EDA",
    "Detection Engines",
    "Live Risk Scanner",
    "Data & Pipeline",
]


def inject_custom_css() -> None:
    """Apply dark-navy cyber-financial SOC styling distinct from standard analytics layouts."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(165deg, #030712 0%, #071022 50%, #040914 100%);
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #050b18 0%, #03060f 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.16);
        }
        /* Top SOC Command Header */
        .soc-banner {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            background: rgba(10, 18, 36, 0.9);
            border: 1px solid rgba(59, 130, 246, 0.25);
            border-left: 4px solid #38BDF8;
            border-radius: 10px;
            padding: 12px 18px;
            margin-bottom: 18px;
        }
        .soc-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: 0.02em;
        }
        .soc-sub {
            font-size: 0.82rem;
            color: #94A3B8;
            margin-top: 2px;
        }
        .soc-badges {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .status-chip {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.74rem;
            padding: 4px 10px;
            border-radius: 6px;
            background: rgba(30, 58, 138, 0.35);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #7DD3FC;
        }
        .status-chip-ok {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(16, 185, 129, 0.45);
            color: #6EE7B7;
        }
        /* Telemetry Metric Tiles */
        .tile-card {
            background: rgba(10, 18, 36, 0.88);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-top: 2px solid #2563EB;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
        }
        .tile-card-danger {
            border-top-color: #F43F5E;
        }
        .tile-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
        }
        .tile-val {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            margin-top: 4px;
        }
        .tile-note {
            font-size: 0.78rem;
            color: #60A5FA;
            margin-top: 4px;
        }
        /* Model Engine Scorecards */
        .engine-card {
            background: rgba(10, 18, 36, 0.9);
            border: 1px solid rgba(56, 189, 248, 0.2);
            border-radius: 12px;
            padding: 16px 18px;
        }
        .engine-card-best {
            border-color: rgba(56, 189, 248, 0.65);
            box-shadow: 0 0 24px rgba(37, 99, 235, 0.16);
        }
        .engine-tag {
            display: inline-block;
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            padding: 2px 8px;
            border-radius: 4px;
            background: rgba(56, 189, 248, 0.16);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.4);
        }
        .engine-metrics-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 8px;
            margin-top: 12px;
        }
        .engine-mini {
            background: rgba(15, 23, 42, 0.75);
            border-radius: 8px;
            padding: 8px 10px;
        }
        .engine-mini span {
            display: block;
            font-size: 0.70rem;
            color: #94A3B8;
        }
        .engine-mini strong {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 1.05rem;
            color: #F8FAFC;
        }
        /* Verdict & Standby Panels */
        .verdict-fraud {
            background: linear-gradient(135deg, rgba(244, 63, 94, 0.18), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(244, 63, 94, 0.7);
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }
        .verdict-legit {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(16, 185, 129, 0.65);
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }
        .standby-box {
            background: rgba(10, 18, 36, 0.75);
            border: 1px dashed rgba(56, 189, 248, 0.35);
            border-radius: 12px;
            padding: 28px 20px;
            text-align: center;
        }
        .pipeline-step {
            background: rgba(10, 18, 36, 0.92);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 10px;
            padding: 14px;
            height: 100%;
        }
        .step-num {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 0.74rem;
            color: #38BDF8;
            font-weight: 700;
        }
        .sidebar-telemetry {
            background: rgba(12, 22, 44, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.2);
            border-radius: 8px;
            padding: 10px 12px;
            font-size: 0.80rem;
        }
        .risk-pill {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
            letter-spacing: 0.05em;
        }
        /* Style Sidebar Radio as Navigation Rail */
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(56, 189, 248, 0.12);
            border-radius: 8px;
            padding: 8px 12px;
            margin-bottom: 6px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            border-color: rgba(56, 189, 248, 0.45);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_tile(label: str, value: str, note: str = "", danger: bool = False) -> None:
    cls = "tile-card tile-card-danger" if danger else "tile-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="tile-label">{label}</div>
            <div class="tile-val">{value}</div>
            <div class="tile-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_soc_header(section_title: str, subtitle: str, source: str, best_model: str) -> None:
    st.markdown(
        f"""
        <div class="soc-banner">
            <div>
                <div class="soc-title">{section_title}</div>
                <div class="soc-sub">{subtitle}</div>
            </div>
            <div class="soc-badges">
                <span class="status-chip status-chip-ok">● MODELS CACHED</span>
                <span class="status-chip">ENGINE: {best_model.upper()}</span>
                <span class="status-chip">SOURCE: {source.upper()}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_load_dataset(dataset_choice: str) -> tuple[pd.DataFrame, str, str]:
    df, source, path = load_dataset(dataset_choice=dataset_choice)
    return df, source, str(path)


@st.cache_resource(show_spinner=False)
def cached_load_artifacts() -> dict[str, Any]:
    return load_prediction_artifacts(auto_train_if_missing=True)


def init_session_state() -> None:
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "dataset_choice" not in st.session_state:
        st.session_state["dataset_choice"] = "auto"
    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None


def plot_risk_gauge(prob_pct: float, risk_color: str, classification: str) -> go.Figure:
    """Semi-circular risk meter for the Live Risk Scanner."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 34, "color": "#F8FAFC"}},
            title={"text": f"Estimated Fraud Risk ({classification})", "font": {"size": 14, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B", "tickwidth": 1},
                "bar": {"color": risk_color, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.85)",
                "borderwidth": 1,
                "bordercolor": "rgba(56, 189, 248, 0.25)",
                "steps": [
                    {"range": [0, 25], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [25, 50], "color": "rgba(245, 158, 11, 0.16)"},
                    {"range": [50, 80], "color": "rgba(251, 113, 133, 0.18)"},
                    {"range": [80, 100], "color": "rgba(244, 63, 94, 0.26)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
        height=240,
        margin=dict(l=20, r=20, t=45, b=10),
    )
    return fig


def plot_model_comparison_bar(metrics: dict[str, Any]) -> go.Figure:
    model_names = list(metrics.keys())
    metric_keys = [
        ("precision", "Precision (Fraud)", "#38BDF8"),
        ("recall", "Recall (Fraud)", "#F43F5E"),
        ("f1_score", "F1-Score", "#818CF8"),
        ("roc_auc", "ROC-AUC", "#10B981"),
    ]
    fig = go.Figure()
    for key, label, color in metric_keys:
        fig.add_trace(
            go.Bar(
                name=label,
                x=model_names,
                y=[metrics[m][key] for m in model_names],
                marker_color=color,
                text=[f"{metrics[m][key]:.3f}" for m in model_names],
                textposition="auto",
            )
        )
    fig.update_layout(
        title="Imbalanced Evaluation Metrics Comparison",
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10, 18, 36, 0.78)",
        font=dict(color="#E2E8F0"),
        height=370,
        yaxis=dict(range=[0, 1.08], title="Score", gridcolor="rgba(148, 163, 184, 0.12)"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_roc_curves(metrics: dict[str, Any]) -> go.Figure:
    colors = {
        "Logistic Regression": "#38BDF8",
        "Random Forest": "#10B981",
        "Isolation Forest": "#F59E0B",
    }
    fig = go.Figure()
    for name, data in metrics.items():
        roc = data["roc_curve"]
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (AUC = {data['roc_auc']:.4f})",
                line=dict(color=colors.get(name, "#60A5FA"), width=2.6),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.50)",
            line=dict(color="#64748B", width=1.4, dash="dash"),
        )
    )
    fig.update_layout(
        title="ROC Curves (True Positive vs False Positive Rate)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Fraud Recall)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10, 18, 36, 0.78)",
        font=dict(color="#E2E8F0"),
        height=370,
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)"),
        legend=dict(bgcolor="rgba(10, 18, 36, 0.7)"),
    )
    return fig


def plot_confusion_matrix_fig(cm: list[list[int]], title: str) -> go.Figure:
    labels = ["Legitimate (0)", "Fraud (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, "#0A1224"], [0.5, "#1D4ED8"], [1, "#38BDF8"]],
            showscale=False,
            text=[[f"TN: {cm[0][0]:,}", f"FP: {cm[0][1]:,}"], [f"FN: {cm[1][0]:,}", f"TP: {cm[1][1]:,}"]],
            texttemplate="%{text}",
            textfont=dict(size=13, color="#F8FAFC"),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        yaxis=dict(autorange="reversed"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10, 18, 36, 0.78)",
        font=dict(color="#E2E8F0"),
        height=300,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    return fig


def render_overview_page(df: pd.DataFrame, source: str, best_model: str) -> None:
    render_soc_header(
        "Threat Telemetry & Transaction EDA",
        "Inspect transaction volume, severe class imbalance, ticket sizes, and feature correlations.",
        source,
        best_model,
    )

    summary = compute_eda_summary(df)

    # Asymmetric SOC hero row: Donut Exposure (left) + 2x2 Telemetry Matrix (right)
    hero_left, hero_right = st.columns([1.05, 1.95], gap="medium")
    with hero_left:
        st.plotly_chart(plot_class_donut(df), width="stretch")
    with hero_right:
        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            render_tile(
                "Total Screened Transactions",
                f"{summary['total_transactions']:,}",
                f"Legit share: {summary['legit_percentage']:.2f}%",
            )
        with r1_c2:
            render_tile(
                "Flagged Fraud Cases",
                f"{summary['fraudulent_transactions']:,}",
                f"Fraud rate: {summary['fraud_percentage']:.3f}%",
                danger=True,
            )

        r2_c1, r2_c2 = st.columns(2)
        with r2_c1:
            render_tile(
                "Legitimate Volume & Avg",
                f"{summary['legitimate_transactions']:,}",
                f"Mean: ${summary['avg_amount_legit']:,.2f} | Median: ${summary['median_amount_legit']:,.2f}",
            )
        with r2_c2:
            render_tile(
                "Fraud Ticket Size",
                f"${summary['avg_amount_fraud']:,.2f}",
                f"Median fraud ticket: ${summary['median_amount_fraud']:,.2f}",
                danger=True,
            )

    # Tabbed deep-dive workspace (replaces stacked vertical chart dump)
    tab_dist, tab_time, tab_corr = st.tabs(
        ["Amount & Class Breakdown", "24-Hour Temporal Risk", "Feature Correlation Matrix"]
    )

    with tab_dist:
        log_toggle = st.checkbox("Use log10 scale for transaction amount distribution", value=True)
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(plot_amount_distribution(df, log_scale=log_toggle), width="stretch")
        with c_right:
            st.plotly_chart(plot_fraud_vs_legit_comparison(df), width="stretch")
        st.plotly_chart(plot_class_distribution(df), width="stretch")

    with tab_time:
        st.plotly_chart(plot_hourly_fraud_rate(df), width="stretch")

    with tab_corr:
        top_n = st.slider("Top features correlated with Fraud Class", min_value=6, max_value=20, value=12)
        st.plotly_chart(plot_correlation_heatmap(df, top_n=top_n), width="stretch")


def render_model_comparison_page(metrics_bundle: dict[str, Any]) -> None:
    render_soc_header(
        "Detection Engines & Benchmark Lab",
        f"Evaluated on untouched stratified test split (trained {metrics_bundle['trained_at_utc']}).",
        metrics_bundle["dataset_source"],
        metrics_bundle["best_model"],
    )

    st.info(
        "**Imbalanced Fraud Evaluation Policy:** Accuracy alone is misleading when >98% of transactions are legitimate. "
        "Engines are benchmarked on **Fraud Recall** (catching actual fraud), **Fraud Precision** (limiting false alerts), "
        "**F1-Score**, and **ROC-AUC**."
    )

    metrics = metrics_bundle["metrics"]
    best_name = metrics_bundle["best_model"]

    # 3 Engine Scorecard Cards
    eng_cols = st.columns(len(metrics))
    for col, (name, m) in zip(eng_cols, metrics.items()):
        is_best = name == best_name
        card_cls = "engine-card engine-card-best" if is_best else "engine-card"
        badge_text = "PRIMARY ENGINE" if is_best else m["type"].upper()
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <span class="engine-tag">{badge_text}</span>
                    <h4 style="margin:8px 0 2px 0; color:#F8FAFC;">{name}</h4>
                    <div style="font-size:0.78rem; color:#94A3B8;">{m['type']}</div>
                    <div class="engine-metrics-grid">
                        <div class="engine-mini"><span>Fraud Recall</span><strong>{m['recall']*100:.1f}%</strong></div>
                        <div class="engine-mini"><span>Fraud Precision</span><strong>{m['precision']*100:.1f}%</strong></div>
                        <div class="engine-mini"><span>F1-Score</span><strong>{m['f1_score']:.4f}</strong></div>
                        <div class="engine-mini"><span>ROC-AUC</span><strong>{m['roc_auc']:.4f}</strong></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    tab_roc, tab_cm, tab_tbl = st.tabs(["ROC Curves & Metric Tradeoff", "Confusion Matrices", "Full Metrics Table"])

    with tab_roc:
        c_roc, c_bar = st.columns(2)
        with c_roc:
            st.plotly_chart(plot_roc_curves(metrics), width="stretch")
        with c_bar:
            st.plotly_chart(plot_model_comparison_bar(metrics), width="stretch")

    with tab_cm:
        cm_cols = st.columns(len(metrics))
        for col, (name, m) in zip(cm_cols, metrics.items()):
            with col:
                st.plotly_chart(plot_confusion_matrix_fig(m["confusion_matrix"], name), width="stretch")

    with tab_tbl:
        rows = [
            {
                "Model": name,
                "Architecture": m["type"],
                "Accuracy": m["accuracy"],
                "Precision (Fraud)": m["precision"],
                "Recall (Fraud)": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
            }
            for name, m in metrics.items()
        ]
        st.dataframe(
            pd.DataFrame(rows).style.format(
                {
                    "Accuracy": "{:.4f}",
                    "Precision (Fraud)": "{:.4f}",
                    "Recall (Fraud)": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "ROC-AUC": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )


def render_prediction_page(artifacts: dict[str, Any], metrics_bundle: dict[str, Any]) -> None:
    render_soc_header(
        "Live Transaction Risk Scanner",
        "Submit transaction telemetry to estimate fraud probability and risk tier in real time.",
        metrics_bundle["dataset_source"],
        metrics_bundle["best_model"],
    )

    samples = load_sample_transactions()
    sample_names = ["Manual / Custom Input", *[s["name"] for s in samples]]
    available_models = list(artifacts["models"].keys())
    default_idx = (
        available_models.index(metrics_bundle["best_model"])
        if metrics_bundle["best_model"] in available_models
        else 0
    )

    # Split-Screen Scanner: Left = Payload Input, Right = Live Risk Gauge & Verdict
    left_pane, right_pane = st.columns([1.3, 1.0], gap="large")

    with left_pane:
        st.markdown("#### 1. Transaction Payload & Engine Controls")
        c1, c2 = st.columns(2)
        with c1:
            selected_sample = st.selectbox("Quick Preset", sample_names)
        with c2:
            selected_model = st.selectbox("Detection Model", available_models, index=default_idx)

        threshold = st.slider(
            "Fraud Alert Threshold (Supervised Models)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            disabled=(selected_model == "Isolation Forest"),
        )

        default_features = {col: 0.0 for col in FEATURE_COLUMNS}
        default_features["Time"] = 45000.0
        default_features["Amount"] = 85.00
        if selected_sample != "Manual / Custom Input":
            chosen = next((s for s in samples if s["name"] == selected_sample), None)
            if chosen:
                default_features = chosen["features"]

        key_pca = ["V1", "V2", "V3", "V4", "V7", "V10", "V11", "V12", "V14", "V17"]
        remaining_pca = [c for c in PCA_COLUMNS if c not in key_pca]

        with st.form("fraud_prediction_form"):
            p1, p2 = st.columns(2)
            input_values: dict[str, Any] = {}
            with p1:
                input_values["Amount"] = st.text_input("Transaction Amount ($)", value=str(default_features["Amount"]))
            with p2:
                input_values["Time"] = st.text_input("Time Elapsed (s)", value=str(default_features["Time"]))

            st.caption("Key Discriminative PCA Signals")
            grid_cols = st.columns(5)
            for idx, feat in enumerate(key_pca):
                with grid_cols[idx % 5]:
                    input_values[feat] = st.text_input(feat, value=str(default_features[feat]))

            with st.expander("Remaining PCA Components (V5–V28)", expanded=False):
                rem_cols = st.columns(6)
                for idx, feat in enumerate(remaining_pca):
                    with rem_cols[idx % 6]:
                        input_values[feat] = st.text_input(feat, value=str(default_features[feat]))

            submitted = st.form_submit_button("Run Fraud Scan", type="primary", width="stretch")

    validation_error: str | None = None
    if submitted:
        try:
            result = predict_transaction(
                features=input_values,
                model_name=selected_model,
                threshold=threshold,
                artifacts=artifacts,
            )
            st.session_state["last_prediction"] = result
            st.session_state["prediction_history"].insert(
                0,
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Model": result["model_name"],
                    "Amount ($)": f"${result['amount']:,.2f}",
                    "Verdict": result["classification"],
                    "Fraud Prob": f"{result['fraud_probability_pct']:.2f}%",
                    "Risk Tier": result["risk_level"],
                },
            )
        except ValueError as exc:
            validation_error = str(exc)

    with right_pane:
        st.markdown("#### 2. Risk Assessment Verdict")
        if validation_error:
            st.error(f"Input Validation Error: {validation_error}")

        last_res = st.session_state.get("last_prediction")
        if last_res is None:
            st.markdown(
                f"""
                <div class="standby-box">
                    <div style="font-size:0.8rem; color:#38BDF8; letter-spacing:0.08em;">SCANNER STANDBY</div>
                    <h4 style="margin:8px 0; color:#F8FAFC;">Ready to Score Transaction</h4>
                    <p style="font-size:0.86rem; color:#94A3B8; margin-bottom:0;">
                        Select a test preset or enter custom feature values on the left, then click
                        <strong>Run Fraud Scan</strong> to view probability and risk tier.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if last_res["prediction"] == 1:
                st.markdown(
                    f"""
                    <div class="verdict-fraud">
                        <div style="font-size:0.75rem; font-weight:700; color:#FDA4AF; letter-spacing:0.08em;">HIGH-PRIORITY ALERT</div>
                        <h3 style="margin:4px 0; color:#FFF1F2;">Classified: FRAUDULENT</h3>
                        <div style="font-size:0.86rem; color:#E2E8F0;">
                            Amount: <strong>${last_res['amount']:,.2f}</strong> &bull; Model: <strong>{last_res['model_name']}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="verdict-legit">
                        <div style="font-size:0.75rem; font-weight:700; color:#6EE7B7; letter-spacing:0.08em;">LOW-RISK CLEARANCE</div>
                        <h3 style="margin:4px 0; color:#ECFDF5;">Classified: LEGITIMATE</h3>
                        <div style="font-size:0.86rem; color:#E2E8F0;">
                            Amount: <strong>${last_res['amount']:,.2f}</strong> &bull; Model: <strong>{last_res['model_name']}</strong>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.plotly_chart(
                plot_risk_gauge(
                    last_res["fraud_probability_pct"],
                    last_res["risk_color"],
                    last_res["classification"],
                ),
                width="stretch",
            )

            st.markdown(
                f"""
                <div class="tile-card" style="text-align:center;">
                    <div class="tile-label">Risk Indicator Tier</div>
                    <div style="margin-top:8px;">
                        <span class="risk-pill" style="background:{last_res['risk_color']}22; color:{last_res['risk_color']}; border:1px solid {last_res['risk_color']};">
                            {last_res['risk_level'].upper()} RISK ({last_res['fraud_probability_pct']:.2f}%)
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.warning(MODEL_DISCLAIMER)

    st.markdown("---")
    st.markdown("#### Session Prediction Audit Log")
    history = st.session_state["prediction_history"]
    if history:
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
        if st.button("Clear Session History"):
            st.session_state["prediction_history"] = []
            st.session_state["last_prediction"] = None
            st.rerun()
    else:
        st.caption("No transactions scanned in this session yet.")


def render_pipeline_page(metrics_bundle: dict[str, Any]) -> None:
    render_soc_header(
        "Data Quality & Training Pipeline",
        "Leak-free preprocessing audit, Kaggle dataset setup, and on-demand model retraining.",
        metrics_bundle["dataset_source"],
        metrics_bundle["best_model"],
    )

    q = metrics_bundle["quality_report"]
    c = metrics_bundle["cleaning_summary"]
    s = metrics_bundle["split_summary"]

    # 4-Stage Visual Pipeline Strip
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        st.markdown(
            f"""
            <div class="pipeline-step">
                <div class="step-num">STAGE 01 // AUDIT</div>
                <h5 style="margin:6px 0; color:#F8FAFC;">Cleaning & Deduplication</h5>
                <p style="font-size:0.82rem; color:#94A3B8; margin:0;">
                    Missing values: <strong>{q['total_missing']}</strong><br>
                    Duplicates dropped: <strong>{c['duplicates_removed']:,}</strong><br>
                    Imbalance: <strong>{q['imbalance_ratio']} : 1</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            f"""
            <div class="pipeline-step">
                <div class="step-num">STAGE 02 // SPLIT</div>
                <h5 style="margin:6px 0; color:#F8FAFC;">Stratified 80/20 Split</h5>
                <p style="font-size:0.82rem; color:#94A3B8; margin:0;">
                    Train rows: <strong>{s['train_samples_before_smote']:,}</strong><br>
                    Test rows (locked): <strong>{s['test_samples']:,}</strong><br>
                    Test fraud: <strong>{s['test_fraud']:,}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p3:
        st.markdown(
            f"""
            <div class="pipeline-step">
                <div class="step-num">STAGE 03 // SCALE</div>
                <h5 style="margin:6px 0; color:#F8FAFC;">Train-Only Fitting</h5>
                <p style="font-size:0.82rem; color:#94A3B8; margin:0;">
                    <code>SimpleImputer</code> + <code>StandardScaler</code> fitted strictly on train split to prevent leakage.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p4:
        st.markdown(
            f"""
            <div class="pipeline-step">
                <div class="step-num">STAGE 04 // SMOTE</div>
                <h5 style="margin:6px 0; color:#F8FAFC;">Train-Only Resampling</h5>
                <p style="font-size:0.82rem; color:#94A3B8; margin:0;">
                    Train before: <strong>{s['train_fraud_before_smote']:,}</strong> fraud<br>
                    Train after: <strong>{s['train_fraud_after_smote']:,}</strong> fraud<br>
                    Test SMOTE: <strong>Never applied</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    col_kaggle, col_retrain = st.columns(2, gap="large")
    with col_kaggle:
        st.markdown("#### Kaggle European Dataset Instructions")
        kaggle_status = "Detected (`data/creditcard.csv`)" if KAGGLE_DATA_PATH.exists() else "Not found — using synthetic test data"
        st.info(
            f"**Current Status:** {kaggle_status}\n\n"
            "1. Download `creditcard.csv` from Kaggle's *Credit Card Fraud Detection* dataset.\n"
            "2. Place the file at `data/creditcard.csv`.\n"
            "3. Select **kaggle** on the right and click **Train / Retrain Models**."
        )

    with col_retrain:
        st.markdown("#### On-Demand Model Training")
        options = ["auto", "synthetic"]
        if KAGGLE_DATA_PATH.exists():
            options.append("kaggle")
        chosen_source = st.selectbox("Training Dataset Source", options, index=0)
        use_smote = st.checkbox("Apply SMOTE (Training Set Only)", value=True)
        if st.button("Train / Retrain Models", type="primary", width="stretch"):
            with st.spinner("Training Logistic Regression, Random Forest, and Isolation Forest..."):
                if chosen_source == "synthetic":
                    generate_synthetic_dataset()
                train_and_save_models(dataset_choice=chosen_source, use_smote=use_smote)
                st.session_state["dataset_choice"] = chosen_source
                st.cache_data.clear()
                st.cache_resource.clear()
            st.success("Models trained and saved to `models/`.")
            st.rerun()


def main() -> None:
    inject_custom_css()
    init_session_state()

    with st.spinner(
        "Loading fraud detection models and data. First startup may retrain model artifacts..."
    ):
        artifacts = cached_load_artifacts()
        metrics_bundle = load_saved_metrics()
        if metrics_bundle is None:
            metrics_bundle = train_and_save_models()

        df, source, _ = cached_load_dataset(st.session_state["dataset_choice"])
    best_model = metrics_bundle["best_model"]
    best_metrics = metrics_bundle["metrics"][best_model]

    with st.sidebar:
        st.markdown("## 🛡️ AegisPay SOC")
        st.caption("Financial Fraud Detection Console")
        page = st.radio("Navigation", NAV_PAGES, label_visibility="collapsed")
        st.markdown("---")
        st.markdown(
            f"""
            <div class="sidebar-telemetry">
                <div style="color:#6EE7B7; font-weight:700; margin-bottom:6px;">● PROTECTION ACTIVE</div>
                <div><strong>Dataset:</strong> {source.upper()}</div>
                <div><strong>Primary Engine:</strong> {best_model}</div>
                <div><strong>Fraud Recall:</strong> {best_metrics['recall']*100:.1f}%</div>
                <div><strong>ROC-AUC:</strong> {best_metrics['roc_auc']:.4f}</div>
                <div><strong>Disk Cache:</strong> {'Ready' if models_exist() else 'Missing'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Models load from `models/` and never retrain on reload.")

    if page == "Threat Telemetry & EDA":
        render_overview_page(df, source, best_model)
    elif page == "Detection Engines":
        render_model_comparison_page(metrics_bundle)
    elif page == "Live Risk Scanner":
        render_prediction_page(artifacts, metrics_bundle)
    else:
        render_pipeline_page(metrics_bundle)


if __name__ == "__main__":
    main()
