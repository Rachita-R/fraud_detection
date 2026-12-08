"""Exploratory Data Analysis metrics and visualizations (Plotly + Seaborn/Matplotlib)."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from preprocessing import TARGET_COLUMN

NAVY_PLOT_BG = "rgba(17, 24, 39, 0.45)"
PAPER_BG = "rgba(0, 0, 0, 0)"
GRID_COLOR = "rgba(148, 163, 184, 0.08)"
TEXT_COLOR = "#CBD5E1"
LEGIT_COLOR = "#5B8DEF"
FRAUD_COLOR = "#E06C75"
ACCENT_BLUE = "#3B6FD8"


def _apply_dark_navy_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#E2E8F0")),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=NAVY_PLOT_BG,
        font=dict(color=TEXT_COLOR, size=12),
        height=height,
        margin=dict(l=40, r=20, t=46, b=40),
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.55)",
            bordercolor="rgba(148, 163, 184, 0.14)",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core fraud and transaction KPIs."""
    total = int(len(df))
    fraud = int((df[TARGET_COLUMN] == 1).sum())
    legit = int((df[TARGET_COLUMN] == 0).sum())
    fraud_pct = (fraud / total * 100.0) if total > 0 else 0.0

    legit_amt = df.loc[df[TARGET_COLUMN] == 0, "Amount"]
    fraud_amt = df.loc[df[TARGET_COLUMN] == 1, "Amount"]

    return {
        "total_transactions": total,
        "fraudulent_transactions": fraud,
        "legitimate_transactions": legit,
        "fraud_percentage": round(fraud_pct, 4),
        "legit_percentage": round(100.0 - fraud_pct, 4) if total > 0 else 0.0,
        "avg_amount_all": round(float(df["Amount"].mean()), 2) if total > 0 else 0.0,
        "avg_amount_legit": round(float(legit_amt.mean()), 2) if len(legit_amt) else 0.0,
        "avg_amount_fraud": round(float(fraud_amt.mean()), 2) if len(fraud_amt) else 0.0,
        "median_amount_legit": round(float(legit_amt.median()), 2) if len(legit_amt) else 0.0,
        "median_amount_fraud": round(float(fraud_amt.median()), 2) if len(fraud_amt) else 0.0,
    }


def plot_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Create a class imbalance bar chart showing legitimate vs fraudulent counts."""
    counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    labels = ["Legitimate (0)", "Fraudulent (1)"]
    values = [int(counts[0]), int(counts[1])]
    pcts = [v / max(1, sum(values)) * 100 for v in values]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=[LEGIT_COLOR, FRAUD_COLOR],
                text=[f"{v:,}<br>({p:.2f}%)" for v, p in zip(values, pcts)],
                textposition="auto",
            )
        ]
    )
    fig.update_yaxes(title_text="Transaction Count")
    return _apply_dark_navy_layout(fig, "Class Distribution (Imbalance Overview)")


def plot_class_donut(df: pd.DataFrame) -> go.Figure:
    """Create a ring chart highlighting severe class imbalance."""
    counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    legit_val, fraud_val = int(counts[0]), int(counts[1])
    total = max(1, legit_val + fraud_val)
    fraud_pct = fraud_val / total * 100.0

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Legitimate", "Fraudulent"],
                values=[legit_val, fraud_val],
                hole=0.70,
                marker=dict(colors=["#2D4A8A", FRAUD_COLOR], line=dict(color="#0A0F1A", width=2)),
                textinfo="percent",
                hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        annotations=[
            dict(
                text=f"<b>{fraud_pct:.2f}%</b><br><span style='font-size:11px;color:#94A3B8'>Fraud Share</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color="#F8FAFC"),
                showarrow=False,
            )
        ],
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )
    return _apply_dark_navy_layout(fig, "Class Imbalance Exposure", height=320)


def plot_amount_distribution(df: pd.DataFrame, log_scale: bool = True) -> go.Figure:
    """Plot transaction amount distribution split by class."""
    plot_df = df[["Amount", TARGET_COLUMN]].copy()
    plot_df["Status"] = plot_df[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraudulent"})

    if len(plot_df) > 40000:
        # Preserve all fraud rows and downsample legitimate rows for responsive rendering
        frauds = plot_df[plot_df[TARGET_COLUMN] == 1]
        legits = plot_df[plot_df[TARGET_COLUMN] == 0].sample(n=30000, random_state=42)
        plot_df = pd.concat([legits, frauds], ignore_index=True)

    if log_scale:
        plot_df["PlotAmount"] = np.log10(plot_df["Amount"].clip(lower=0) + 1.0)
        x_col = "PlotAmount"
        x_title = "log10(Amount + 1)"
    else:
        x_col = "Amount"
        x_title = "Transaction Amount ($)"

    fig = px.histogram(
        plot_df,
        x=x_col,
        color="Status",
        nbins=45,
        barmode="overlay",
        histnorm="percent",
        color_discrete_map={"Legitimate": LEGIT_COLOR, "Fraudulent": FRAUD_COLOR},
        opacity=0.68,
    )
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Share Within Class (%)")
    return _apply_dark_navy_layout(fig, "Transaction Amount Distribution (Normalized by Class)")


def plot_fraud_vs_legit_comparison(df: pd.DataFrame) -> go.Figure:
    """Compare transaction amount quartiles between legitimate and fraudulent transactions."""
    plot_df = df[["Amount", TARGET_COLUMN]].copy()
    if len(plot_df) > 40000:
        frauds = plot_df[plot_df[TARGET_COLUMN] == 1]
        legits = plot_df[plot_df[TARGET_COLUMN] == 0].sample(n=30000, random_state=42)
        plot_df = pd.concat([legits, frauds], ignore_index=True)

    plot_df["Status"] = plot_df[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraudulent"})

    fig = px.box(
        plot_df,
        x="Status",
        y="Amount",
        color="Status",
        color_discrete_map={"Legitimate": LEGIT_COLOR, "Fraudulent": FRAUD_COLOR},
        points=False,
    )
    fig.update_yaxes(title_text="Transaction Amount ($)", type="log")
    fig.update_xaxes(title_text="")
    fig.update_layout(showlegend=False)
    return _apply_dark_navy_layout(fig, "Fraud vs Legitimate Amount Comparison (Log Scale)")


def plot_hourly_fraud_rate(df: pd.DataFrame) -> go.Figure:
    """Compare transaction volume and fraud rate across 24-hour cycle."""
    temp = df[["Time", TARGET_COLUMN]].copy()
    temp["Hour"] = ((temp["Time"] / 3600.0) % 24).astype(int)
    grouped = (
        temp.groupby("Hour")[TARGET_COLUMN]
        .agg(total="count", fraud="sum")
        .reindex(range(24), fill_value=0)
        .reset_index()
    )
    grouped["fraud_rate"] = np.where(
        grouped["total"] > 0,
        grouped["fraud"] / grouped["total"] * 100.0,
        0.0,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=grouped["Hour"],
            y=grouped["total"],
            name="Total Transactions",
            marker_color="rgba(56, 189, 248, 0.45)",
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=grouped["Hour"],
            y=grouped["fraud_rate"],
            name="Fraud Rate (%)",
            mode="lines+markers",
            line=dict(color=FRAUD_COLOR, width=2.5),
            yaxis="y2",
        )
    )
    fig.update_layout(
        xaxis=dict(title="Hour of Day (from Time)", dtick=2),
        yaxis=dict(title="Total Transactions", gridcolor=GRID_COLOR),
        yaxis2=dict(
            title="Fraud Rate (%)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
    )
    return _apply_dark_navy_layout(fig, "Hourly Transaction Volume & Fraud Rate")


def plot_correlation_heatmap(df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Plot correlation heatmap focused on features most correlated with Class."""
    corr = df.corr(numeric_only=True)
    target_corr = corr[TARGET_COLUMN].drop(labels=[TARGET_COLUMN]).abs().sort_values(ascending=False)
    selected_cols = [*target_corr.head(top_n).index.tolist(), TARGET_COLUMN]
    sub_corr = corr.loc[selected_cols, selected_cols].round(2)

    fig = go.Figure(
        data=go.Heatmap(
            z=sub_corr.values,
            x=sub_corr.columns.tolist(),
            y=sub_corr.index.tolist(),
            colorscale="RdBu_r",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=sub_corr.values,
            texttemplate="%{text}",
            textfont=dict(size=10),
        )
    )
    return _apply_dark_navy_layout(
        fig,
        f"Correlation Heatmap (Top {top_n} Features vs Fraud Class)",
        height=480,
    )


def create_matplotlib_eda_figure(df: pd.DataFrame) -> plt.Figure:
    """Generate a static Seaborn/Matplotlib summary figure (usable in reports or notebooks)."""
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    labels = ["Legitimate", "Fraud"]
    sns.barplot(
        x=labels,
        y=counts.values,
        hue=labels,
        palette=[LEGIT_COLOR, FRAUD_COLOR],
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Class Distribution")
    axes[0].set_ylabel("Count")

    corr = df.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values()
    top_corr = pd.concat([corr.head(5), corr.tail(5)])
    sns.barplot(
        x=top_corr.values,
        y=top_corr.index,
        hue=top_corr.index,
        palette="coolwarm",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Top Feature Correlations with Class")
    axes[1].set_xlabel("Pearson Correlation")

    fig.tight_layout()
    return fig
