"""
Stacked multi-trace telemetry charts on a shared spatial distance X-axis.
Plots Speed, Throttle/Brake, Gear, and Time Delta with embedded X,Y customdata for synced cursor tracking.
"""

from typing import Optional, Tuple
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_telemetry_figure(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    driver_a_code: str = "VER",
    driver_b_code: str = "HAM",
    color_a: str = "#3671C6",  # e.g. Red Bull blue
    color_b: str = "#6CD3BF",  # e.g. Mercedes turquoise
    corner_summary_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """
    Constructs a 4-row synchronized telemetry figure with shared X-axis (Track Distance in meters).

    Subplot 1: Speed (km/h)
    Subplot 2: Throttle (%) & Brake (%)
    Subplot 3: Gear (1-8)
    Subplot 4: Time Delta Δt (s) [Driver A vs Driver B]
    """
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(
            "Speed (km/h)",
            "Pedal Telemetry (Throttle % / Brake %)",
            "Gear",
            f"Time Delta: {driver_a_code} vs {driver_b_code} (Positive = {driver_a_code} Ahead)",
        ),
        row_heights=[0.38, 0.24, 0.16, 0.22],
    )

    if df_a.empty and df_b.empty:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#15151e",
            plot_bgcolor="#1b1b24",
            annotations=[
                dict(
                    text="Select session, drivers, and laps to display telemetry",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=16, color="#E5E7EB"),
                )
            ],
        )
        return fig

    # Custom data packing: [x, y, distance, speed, time_s] for synchronized hover
    def get_custom_data(df: pd.DataFrame) -> np.ndarray:
        x = df["x"].values if "x" in df.columns else np.zeros(len(df))
        y = df["y"].values if "y" in df.columns else np.zeros(len(df))
        dist = df["distance"].values if "distance" in df.columns else np.zeros(len(df))
        spd = df["speed"].values if "speed" in df.columns else np.zeros(len(df))
        t = df["time_s"].values if "time_s" in df.columns else np.zeros(len(df))
        return np.column_stack([x, y, dist, spd, t])

    custom_a = get_custom_data(df_a) if not df_a.empty else None
    custom_b = get_custom_data(df_b) if not df_b.empty else None

    # 1. SPEED SUBPLOT
    if not df_a.empty:
        fig.add_trace(
            go.Scatter(
                x=df_a["distance"],
                y=df_a["speed"],
                mode="lines",
                name=f"{driver_a_code} Speed",
                line=dict(color=color_a, width=2.2),
                customdata=custom_a,
                hovertemplate=f"<b>{driver_a_code}</b>: %{{y:.1f}} km/h<br>Dist: %{{x:.0f}} m<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if not df_b.empty:
        fig.add_trace(
            go.Scatter(
                x=df_b["distance"],
                y=df_b["speed"],
                mode="lines",
                name=f"{driver_b_code} Speed",
                line=dict(color=color_b, width=2.0, dash="solid"),
                customdata=custom_b,
                hovertemplate=f"<b>{driver_b_code}</b>: %{{y:.1f}} km/h<br>Dist: %{{x:.0f}} m<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # 2. THROTTLE & BRAKE SUBPLOT
    if not df_a.empty and "throttle" in df_a.columns:
        fig.add_trace(
            go.Scatter(
                x=df_a["distance"],
                y=df_a["throttle"],
                mode="lines",
                name=f"{driver_a_code} Throttle",
                line=dict(color=color_a, width=1.8),
                customdata=custom_a,
                hovertemplate=f"<b>{driver_a_code} Throttle</b>: %{{y:.0f}}%<extra></extra>",
            ),
            row=2,
            col=1,
        )
        if "brake" in df_a.columns:
            # Filled area for brake trace
            fig.add_trace(
                go.Scatter(
                    x=df_a["distance"],
                    y=df_a["brake"],
                    mode="lines",
                    name=f"{driver_a_code} Brake",
                    line=dict(color="#FF4136", width=1.5),
                    fill="tozeroy",
                    fillcolor="rgba(255, 65, 54, 0.25)",
                    customdata=custom_a,
                    hovertemplate=f"<b>{driver_a_code} Brake</b>: %{{y:.0f}}%<extra></extra>",
                ),
                row=2,
                col=1,
            )

    if not df_b.empty and "throttle" in df_b.columns:
        fig.add_trace(
            go.Scatter(
                x=df_b["distance"],
                y=df_b["throttle"],
                mode="lines",
                name=f"{driver_b_code} Throttle",
                line=dict(color=color_b, width=1.6, dash="dot"),
                customdata=custom_b,
                hovertemplate=f"<b>{driver_b_code} Throttle</b>: %{{y:.0f}}%<extra></extra>",
            ),
            row=2,
            col=1,
        )
        if "brake" in df_b.columns:
            fig.add_trace(
                go.Scatter(
                    x=df_b["distance"],
                    y=df_b["brake"],
                    mode="lines",
                    name=f"{driver_b_code} Brake",
                    line=dict(color="#FF851B", width=1.4, dash="dot"),
                    fill="tozeroy",
                    fillcolor="rgba(255, 133, 27, 0.20)",
                    customdata=custom_b,
                    hovertemplate=f"<b>{driver_b_code} Brake</b>: %{{y:.0f}}%<extra></extra>",
                ),
                row=2,
                col=1,
            )

    # 3. GEAR SUBPLOT
    if not df_a.empty and "n_gear" in df_a.columns:
        fig.add_trace(
            go.Scatter(
                x=df_a["distance"],
                y=df_a["n_gear"],
                mode="lines",
                name=f"{driver_a_code} Gear",
                line=dict(color=color_a, width=1.8, shape="hv"),
                customdata=custom_a,
                hovertemplate=f"<b>{driver_a_code} Gear</b>: %{{y}}<extra></extra>",
            ),
            row=3,
            col=1,
        )
    if not df_b.empty and "n_gear" in df_b.columns:
        fig.add_trace(
            go.Scatter(
                x=df_b["distance"],
                y=df_b["n_gear"],
                mode="lines",
                name=f"{driver_b_code} Gear",
                line=dict(color=color_b, width=1.6, dash="dot", shape="hv"),
                customdata=custom_b,
                hovertemplate=f"<b>{driver_b_code} Gear</b>: %{{y}}<extra></extra>",
            ),
            row=3,
            col=1,
        )

    # 4. TIME DELTA SUBPLOT (Δt = t_B - t_A)
    # Positive delta means Driver A is faster / gained time
    if not df_a.empty and "time_delta" in df_a.columns:
        delta_vals = df_a["time_delta"].values
        dist_vals = df_a["distance"].values

        # Split into positive (A faster) and negative (B faster) for dual fill coloring
        fig.add_trace(
            go.Scatter(
                x=dist_vals,
                y=delta_vals,
                mode="lines",
                name="Time Delta (s)",
                line=dict(color="#FFFFFF", width=2.0),
                fill="tozeroy",
                fillcolor="rgba(54, 113, 198, 0.35)",  # Filled with driver A advantage
                customdata=custom_a,
                hovertemplate="<b>Δt</b>: %{y:+.3f} s<extra></extra>",
            ),
            row=4,
            col=1,
        )
        # Add zero reference line
        fig.add_hline(y=0.0, line_dash="dash", line_color="#888888", line_width=1, row=4, col=1)

    # Add corner apex indicators / vertical guide lines if summary is available
    if corner_summary_df is not None and not corner_summary_df.empty:
        for _, turn_row in corner_summary_df.iterrows():
            d_apex = turn_row.get("Distance (m)")
            t_name = turn_row.get("Turn")
            if d_apex and not pd.isna(d_apex):
                fig.add_vline(
                    x=float(d_apex),
                    line_width=1,
                    line_dash="dot",
                    line_color="rgba(255, 255, 255, 0.2)",
                    annotation_text=str(t_name),
                    annotation_position="top",
                    annotation_font=dict(size=9, color="#E5E7EB"),
                    row=1,
                    col=1,
                )

    # General styling
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#15151e",
        plot_bgcolor="#1b1b24",
        font=dict(family="Titillium Web, Roboto, Arial, sans-serif", color="#F1F5F9", size=11),
        hovermode="x unified",
        hoversubplots="axis",
        hoverdistance=-1,
        spikedistance=-1,
        clickmode="event",
        margin=dict(l=55, r=25, t=35, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(21, 21, 30, 0.7)",
        ),
        height=720,
    )

    fig.update_xaxes(
        gridcolor="#282836",
        zerolinecolor="#383848",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikedash="solid",
        spikethickness=1,
        spikecolor="#00FFFF",
    )
    fig.update_xaxes(title_text="Track Distance (meters)", row=4, col=1)

    fig.update_yaxes(gridcolor="#282836", zerolinecolor="#383848")
    fig.update_yaxes(title_text="km/h", row=1, col=1)
    fig.update_yaxes(title_text="%", range=[-5, 105], row=2, col=1)
    fig.update_yaxes(title_text="Gear", range=[0.5, 8.5], dtick=1, row=3, col=1)
    fig.update_yaxes(title_text="Δt (s)", row=4, col=1)

    return fig
