"""
Tire degradation and lap timeline plots.
Renders fuel-corrected pace regression lines and race lap timeline with safety car, pit, and track limit markers.
"""

from typing import Dict, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go


COMPOUND_COLORS = {
    "SOFT": "#FF1801",
    "MEDIUM": "#FFF200",
    "HARD": "#F0F0F0",
    "INTERMEDIATE": "#39B54A",
    "WET": "#00A3E0",
    "UNKNOWN": "#888888",
}


def create_lap_timeline_figure(
    df_laps_a: pd.DataFrame,
    df_laps_b: Optional[pd.DataFrame] = None,
    driver_a_code: str = "VER",
    driver_b_code: str = "HAM",
    color_a: str = "#3671C6",
    color_b: str = "#6CD3BF",
) -> go.Figure:
    """
    Renders lap duration vs lap number timeline with visual markers for:
    - Pit stops (Diamond marker)
    - Safety Car / VSC (Yellow warning triangle / shaded zones)
    - Deleted track limits (Red X marker)
    """
    fig = go.Figure()

    if (df_laps_a is None or df_laps_a.empty) and (df_laps_b is None or df_laps_b.empty):
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#15151e",
            plot_bgcolor="#1b1b24",
            annotations=[
                dict(
                    text="Lap data not available",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=14, color="#E5E7EB"),
                )
            ],
        )
        return fig

    def plot_driver_laps(df: pd.DataFrame, code: str, color: str, dash_style: str = "solid"):
        if df.empty or "lap_number" not in df.columns or "lap_duration" not in df.columns:
            return

        clean = df.dropna(subset=["lap_number", "lap_duration"]).sort_values("lap_number")
        if clean.empty:
            return

        # Continuous pace line
        fig.add_trace(
            go.Scatter(
                x=clean["lap_number"],
                y=clean["lap_duration"],
                mode="lines+markers",
                name=f"{code} Lap Pace",
                line=dict(color=color, width=2, dash=dash_style),
                marker=dict(size=4, color=color),
                hovertemplate=f"<b>{code}</b> Lap %{{x}}: %{{y:.3f}} s<extra></extra>",
            )
        )

        # 1. Pit Laps
        if "is_pit_lap" in clean.columns:
            pit_laps = clean[clean["is_pit_lap"].astype(bool)]
            if not pit_laps.empty:
                fig.add_trace(
                    go.Scatter(
                        x=pit_laps["lap_number"],
                        y=pit_laps["lap_duration"],
                        mode="markers",
                        name=f"{code} Pit In/Out",
                        marker=dict(size=10, color="#FF851B", symbol="diamond", line=dict(color="#FFFFFF", width=1)),
                        hovertemplate=f"<b>{code} PIT</b> Lap %{{x}}: %{{y:.3f}} s<extra></extra>",
                    )
                )

        # 2. SC / VSC Laps
        if "is_vsc_sc" in clean.columns:
            sc_laps = clean[clean["is_vsc_sc"].astype(bool)]
            if not sc_laps.empty:
                fig.add_trace(
                    go.Scatter(
                        x=sc_laps["lap_number"],
                        y=sc_laps["lap_duration"],
                        mode="markers",
                        name=f"{code} SC/VSC",
                        marker=dict(size=11, color="#FFDC00", symbol="triangle-up", line=dict(color="#111111", width=1)),
                        hovertemplate=f"<b>{code} SC/VSC</b> Lap %{{x}}: %{{y:.3f}} s<extra></extra>",
                    )
                )

        # 3. Track Limits Deleted
        if "is_deleted_track_limits" in clean.columns:
            del_laps = clean[clean["is_deleted_track_limits"].astype(bool)]
            if not del_laps.empty:
                fig.add_trace(
                    go.Scatter(
                        x=del_laps["lap_number"],
                        y=del_laps["lap_duration"],
                        mode="markers",
                        name=f"{code} Deleted Track Limits",
                        marker=dict(size=11, color="#FF4136", symbol="x-thin", line=dict(color="#FF4136", width=2.5)),
                        hovertemplate=f"<b>{code} DELETED</b> Lap %{{x}}: %{{y:.3f}} s<extra></extra>",
                    )
                )

    if df_laps_a is not None and not df_laps_a.empty:
        plot_driver_laps(df_laps_a, driver_a_code, color_a, "solid")
    if df_laps_b is not None and not df_laps_b.empty:
        plot_driver_laps(df_laps_b, driver_b_code, color_b, "dot")

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#15151e",
        plot_bgcolor="#1b1b24",
        font=dict(family="Titillium Web, Roboto, Arial, sans-serif", color="#F1F5F9", size=11),
        title=dict(
            text="Lap Timeline & Race Strategy (Pit Laps, SC/VSC, Deletions)",
            font=dict(size=13, color="#E5E7EB"),
            x=0.03,
            y=0.98,
        ),
        margin=dict(l=55, r=20, t=35, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(21, 21, 30, 0.7)",
        ),
        xaxis=dict(title_text="Lap Number", gridcolor="#282836", dtick=5),
        yaxis=dict(title_text="Lap Time (s)", gridcolor="#282836"),
        height=320,
    )

    return fig


def create_degradation_figure(
    df_processed: pd.DataFrame,
    fits: Dict[str, Dict],
    driver_code: str = "VER",
) -> go.Figure:
    """
    Renders fuel-corrected lap times against tire age with linear regression trendlines per stint.
    """
    fig = go.Figure()

    if df_processed.empty or "tyre_age" not in df_processed.columns:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#15151e",
            plot_bgcolor="#1b1b24",
            annotations=[
                dict(
                    text="Insufficient clean laps for tire degradation regression",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=14, color="#E5E7EB"),
                )
            ],
        )
        return fig

    group_col = "stint_label" if "stint_label" in df_processed.columns else "compound"
    if group_col in df_processed.columns:
        if "stint_number" in df_processed.columns:
            groups = df_processed.sort_values("stint_number")[group_col].unique()
        else:
            groups = df_processed[group_col].unique()
    else:
        groups = ["UNKNOWN"]

    dash_styles = ["solid", "dash", "dot", "dashdot"]
    marker_symbols = ["circle", "square", "diamond", "triangle-up"]

    for idx, label in enumerate(groups):
        label_str = str(label)
        sub = df_processed[df_processed[group_col] == label].sort_values("tyre_age") if group_col in df_processed.columns else df_processed.sort_values("tyre_age")
        comp_str = str(sub["compound"].iloc[0]).upper() if "compound" in sub.columns and not sub.empty else label_str.upper()
        comp_color = COMPOUND_COLORS.get(comp_str, "#888888")
        marker_symbol = marker_symbols[idx % len(marker_symbols)]
        dash_style = dash_styles[idx % len(dash_styles)]

        # Scatter points
        fig.add_trace(
            go.Scatter(
                x=sub["tyre_age"],
                y=sub["lap_duration_fuel_corrected"],
                mode="markers",
                name=f"{driver_code} {label_str}",
                marker=dict(size=7, color=comp_color, symbol=marker_symbol, line=dict(color="#111111", width=1)),
                hovertemplate=f"<b>{label_str}</b> Age: %{{x}} laps<br>Fuel-Corrected: %{{y:.3f}} s<extra></extra>",
            )
        )

        # Regression line if available
        fit_info = fits.get(label_str)
        if fit_info:
            slope = fit_info["slope_sec_lap"]
            intercept = fit_info["intercept"]
            r2 = fit_info["r_squared"]

            x_line = np.linspace(sub["tyre_age"].min(), sub["tyre_age"].max(), 20)
            y_line = slope * x_line + intercept

            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    name=f"{label_str} (Δ {slope:+.3f} s/lap, R²={r2:.2f})",
                    line=dict(color=comp_color, width=2.5, dash=dash_style),
                    hoverinfo="name",
                )
            )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#15151e",
        plot_bgcolor="#1b1b24",
        font=dict(family="Titillium Web, Roboto, Arial, sans-serif", color="#F1F5F9", size=11),
        title=dict(
            text=f"Tire Degradation Model ({driver_code}): Fuel-Corrected Pace vs. Tire Age",
            font=dict(size=13, color="#E5E7EB"),
            x=0.03,
            y=0.98,
        ),
        margin=dict(l=55, r=20, t=35, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(21, 21, 30, 0.7)",
        ),
        xaxis=dict(title_text="Tire Age (Laps)", gridcolor="#282836"),
        yaxis=dict(title_text="Fuel-Corrected Lap Time (s)", gridcolor="#282836"),
        height=320,
    )

    return fig
