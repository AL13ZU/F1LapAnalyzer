"""
2D Circuit track map visualization color-coded by micro-sector dominance.
Includes synchronized high-visibility cursor indicator for linked telemetry hover tracking.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def create_track_map_figure(
    df_tagged: pd.DataFrame,
    driver_a_code: str = "VER",
    driver_b_code: str = "HAM",
    color_a: str = "#3671C6",
    color_b: str = "#6CD3BF",
    corner_summary_df: Optional[pd.DataFrame] = None,
    cursor_x: Optional[float] = None,
    cursor_y: Optional[float] = None,
    cursor_label: Optional[str] = None,
) -> go.Figure:
    """
    Renders 2D circuit map with segments colored by dominant driver in each micro-sector.
    Includes high-visibility cursor indicator dot synchronized with telemetry distance hover.
    """
    fig = go.Figure()

    if df_tagged.empty or "x" not in df_tagged.columns or "y" not in df_tagged.columns:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#15151e",
            plot_bgcolor="#1b1b24",
            annotations=[
                dict(
                    text="Circuit coordinates not loaded",
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=14, color="#E5E7EB"),
                )
            ],
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )
        return fig

    # Check if x, y have actual coordinate variance
    x_span = df_tagged["x"].max() - df_tagged["x"].min()
    y_span = df_tagged["y"].max() - df_tagged["y"].min()

    # If coordinates are trivial or missing, draw a stylized oval / circuit loop
    if x_span < 10 or y_span < 10:
        # Fallback synthetic loop from distance
        d = df_tagged["distance"].values
        d_norm = (d - d.min()) / (d.max() - d.min() + 1e-5) * 2 * np.pi
        df_tagged = df_tagged.copy()
        df_tagged["x"] = 1000 * np.cos(d_norm) + 300 * np.sin(2 * d_norm)
        df_tagged["y"] = 600 * np.sin(d_norm)

    # Base track contour outline (faint dark track ribbon)
    fig.add_trace(
        go.Scatter(
            x=df_tagged["x"],
            y=df_tagged["y"],
            mode="lines",
            name="Track Outline",
            line=dict(color="#333344", width=9),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # Color segments by dominant driver
    # Group contiguous micro-sectors or dominant driver runs
    if "dominant_driver" in df_tagged.columns:
        # Split into micro-sectors for discrete colored segments
        micro_sec_ids = df_tagged["micro_sector"].unique() if "micro_sector" in df_tagged.columns else [0]
        for sec_id in sorted(micro_sec_ids):
            sec_df = df_tagged[df_tagged["micro_sector"] == sec_id]
            if sec_df.empty:
                continue

            winner = sec_df["dominant_driver"].iloc[0]
            if winner == driver_a_code:
                seg_color = color_a
                seg_name = f"{driver_a_code} Dominant"
            elif winner == driver_b_code:
                seg_color = color_b
                seg_name = f"{driver_b_code} Dominant"
            else:
                seg_color = "#AAAAAA"
                seg_name = "Tied / Neutral"

            delta_line = ""
            if "micro_sector_delta_t" in sec_df.columns and pd.notna(sec_df["micro_sector_delta_t"].iloc[0]):
                dt_val = float(sec_df["micro_sector_delta_t"].iloc[0])
                if winner != "TIE":
                    delta_line = f"Δt: <b>{abs(dt_val):.3f} s</b> ({winner} faster)<br>"
                else:
                    delta_line = f"Δt: <b>{dt_val:+.3f} s</b> (Tied)<br>"

            fig.add_trace(
                go.Scatter(
                    x=sec_df["x"],
                    y=sec_df["y"],
                    mode="lines",
                    name=seg_name,
                    line=dict(color=seg_color, width=5),
                    hovertemplate=(
                        f"<b>Micro-Sector {sec_id}</b><br>"
                        f"Dominant: <b>{winner}</b><br>"
                        f"{delta_line}"
                        f"Dist: %{{customdata[0]:.0f}} m<br>"
                        f"Speed: %{{customdata[1]:.1f}} km/h<extra></extra>"
                    ),
                    customdata=np.column_stack([
                        sec_df["distance"].values if "distance" in sec_df.columns else np.zeros(len(sec_df)),
                        sec_df["speed"].values if "speed" in sec_df.columns else np.zeros(len(sec_df)),
                    ]),
                    legendgroup=winner,
                    showlegend=False,
                )
            )
    else:
        # Plain single trace
        fig.add_trace(
            go.Scatter(
                x=df_tagged["x"],
                y=df_tagged["y"],
                mode="lines",
                name="Centerline",
                line=dict(color="#00D2BE", width=4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Legend proxy traces
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"{driver_a_code} Faster",
            line=dict(color=color_a, width=5),
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name=f"{driver_b_code} Faster",
            line=dict(color=color_b, width=5),
            showlegend=True,
        )
    )

    # Start / Finish line marker (first point)
    start_x = float(df_tagged["x"].iloc[0])
    start_y = float(df_tagged["y"].iloc[0])
    fig.add_trace(
        go.Scatter(
            x=[start_x],
            y=[start_y],
            mode="markers+text",
            name="Start / Finish",
            marker=dict(size=10, color="#FFFFFF", symbol="square", line=dict(color="#000000", width=1.5)),
            text=["S/F"],
            textposition="top right",
            textfont=dict(color="#FFFFFF", size=10, family="monospace"),
            hoverinfo="name",
            showlegend=False,
        )
    )

    # Turn apex annotations
    if corner_summary_df is not None and not corner_summary_df.empty:
        for _, turn_row in corner_summary_df.iterrows():
            d_apex = turn_row.get("Distance (m)")
            t_name = turn_row.get("Turn")
            if d_apex and not pd.isna(d_apex) and "distance" in df_tagged.columns:
                # Find closest x,y point on track
                idx = np.argmin(np.abs(df_tagged["distance"].values - float(d_apex)))
                tx = float(df_tagged["x"].iloc[idx])
                ty = float(df_tagged["y"].iloc[idx])
                fig.add_trace(
                    go.Scatter(
                        x=[tx],
                        y=[ty],
                        mode="markers+text",
                        marker=dict(size=6, color="#FFAA00", symbol="circle"),
                        text=[str(t_name)],
                        textposition="top center",
                        textfont=dict(color="#FFAA00", size=9, family="sans-serif"),
                        hovertext=f"{t_name} @ {d_apex:.0f}m",
                        hoverinfo="text",
                        showlegend=False,
                    )
                )

    # High-visibility cursor dot indicator (Live hover tracker)
    init_cx = cursor_x if cursor_x is not None else start_x
    init_cy = cursor_y if cursor_y is not None else start_y
    cursor_text = cursor_label or "Current Position"

    fig.add_trace(
        go.Scatter(
            x=[init_cx],
            y=[init_cy],
            mode="markers",
            name="cursor_dot",
            marker=dict(
                size=14,
                color="#00FFFF",  # Bright cyan neon dot
                symbol="circle",
                line=dict(color="#FFFFFF", width=2.5),
            ),
            hovertext=cursor_text,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#15151e",
        plot_bgcolor="#1b1b24",
        font=dict(family="Titillium Web, Roboto, Arial, sans-serif", color="#F1F5F9", size=11),
        title=dict(
            text="2D Circuit Map: Micro-Sector Dominance & Real-Time Cursor",
            font=dict(size=13, color="#E5E7EB"),
            x=0.03,
            y=0.98,
        ),
        margin=dict(l=15, r=15, t=35, b=15),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(21, 21, 30, 0.7)",
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1),
        uirevision="track-map",
        height=480,
    )

    return fig
