"""
Single-page Dash UI layout and component builder for the F1 telemetry dashboard.
Features dark F1 race-engineering aesthetic, KPI cards, synchronized hover map, and corner breakdown.
"""

from typing import Dict, List, Optional
import dash_bootstrap_components as dbc
from dash import html, dcc, dash_table
import pandas as pd

from visualization.telemetry_plots import create_telemetry_figure
from visualization.track_map import create_track_map_figure


def build_header() -> dbc.Navbar:
    """Creates the top navigation and status bar."""
    return dbc.Navbar(
        dbc.Container(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            html.Div(
                                [
                                    html.Span(
                                        "OPEN",
                                        style={
                                            "color": "#FFFFFF",
                                            "fontWeight": "900",
                                            "fontSize": "22px",
                                            "letterSpacing": "1px",
                                        },
                                    ),
                                    html.Span(
                                        "F1",
                                        style={
                                            "color": "#E10600",
                                            "fontWeight": "900",
                                            "fontSize": "22px",
                                            "letterSpacing": "1px",
                                            "marginRight": "12px",
                                        },
                                    ),
                                    html.Span(
                                        "| RACE ENGINEERING & SPATIAL TELEMETRY",
                                        style={
                                            "color": "#E5E7EB",
                                            "fontSize": "13px",
                                            "fontWeight": "600",
                                            "letterSpacing": "2px",
                                        },
                                    ),
                                ],
                                className="d-flex align-items-center",
                            ),
                            width="auto",
                        ),
                    ],
                    align="center",
                ),
                dbc.Row(
                    [
                        dbc.Col(
                            dbc.Badge(
                                "ZERO DISK PERSISTENCE: ACTIVE (RAM ONLY)",
                                color="success",
                                className="me-2 p-2",
                                style={"fontSize": "10px", "letterSpacing": "1px"},
                            ),
                            width="auto",
                        ),
                        dbc.Col(
                            html.Span(
                                id="ram-usage-badge",
                                children="RAM: -- MB",
                                className="badge bg-secondary p-2",
                                style={"fontSize": "10px", "letterSpacing": "1px"},
                            ),
                            width="auto",
                        ),
                    ],
                    align="center",
                ),
            ],
            fluid=True,
        ),
        color="#15151e",
        dark=True,
        className="border-bottom border-secondary mb-3 shadow-sm",
        style={"padding": "8px 20px"},
    )


def build_controls_card(years: List[int]) -> dbc.Card:
    """Creates the interactive session, driver, and lap selector panel."""
    return dbc.Card(
        dbc.CardBody(
            [
                dbc.Row(
                    [
                        # Year
                        dbc.Col(
                            [
                                html.Label("Season", className="small text-light fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="year-selector",
                                    options=[{"label": str(y), "value": y} for y in years],
                                    value=years[0] if years else 2024,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=2,
                            sm=6,
                            xs=12,
                        ),
                        # Meeting / Circuit
                        dbc.Col(
                            [
                                html.Label("Grand Prix / Circuit", className="small text-light fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="circuit-selector",
                                    placeholder="Loading circuits...",
                                    disabled=True,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=3,
                            sm=6,
                            xs=12,
                        ),
                        # Session
                        dbc.Col(
                            [
                                html.Label("Session", className="small text-light fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="session-selector",
                                    placeholder="Waiting for circuit...",
                                    disabled=True,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=2,
                            sm=6,
                            xs=12,
                        ),
                        # Driver A
                        dbc.Col(
                            [
                                html.Label(
                                    [
                                        html.Span("Driver A ", className="small text-light fw-bold"),
                                        html.Span("●", id="driver-a-dot", style={"color": "#3671C6"}),
                                    ],
                                    className="mb-1",
                                ),
                                dcc.Dropdown(
                                    id="driver-a-selector",
                                    placeholder="Waiting for session...",
                                    disabled=True,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=2,
                            sm=6,
                            xs=12,
                        ),
                        # Driver B
                        dbc.Col(
                            [
                                html.Label(
                                    [
                                        html.Span("Driver B ", className="small text-light fw-bold"),
                                        html.Span("●", id="driver-b-dot", style={"color": "#6CD3BF"}),
                                    ],
                                    className="mb-1",
                                ),
                                dcc.Dropdown(
                                    id="driver-b-selector",
                                    placeholder="Waiting for session...",
                                    disabled=True,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=2,
                            sm=6,
                            xs=12,
                        ),
                        # Refresh / Purge Memory Button
                        dbc.Col(
                            [
                                html.Label("RAM Action", className="small text-light fw-bold mb-1"),
                                dbc.Button(
                                    "Purge RAM",
                                    id="btn-purge-ram",
                                    color="danger",
                                    outline=True,
                                    size="sm",
                                    className="w-100",
                                    title="Forces immediate garbage collection and clears memory caches",
                                ),
                            ],
                            md=1,
                            sm=12,
                            xs=12,
                        ),
                    ],
                    className="g-2",
                ),
                html.Hr(className="my-2 border-secondary"),
                dbc.Row(
                    [
                        # Lap A Selector
                        dbc.Col(
                            [
                                html.Label("Driver A Target Lap", className="small text-light fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="lap-a-selector",
                                    placeholder="Waiting for drivers...",
                                    disabled=True,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=3,
                            sm=6,
                        ),
                        # Lap B Selector
                        dbc.Col(
                            [
                                html.Label("Driver B Target Lap", className="small text-light fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="lap-b-selector",
                                    placeholder="Waiting for drivers...",
                                    disabled=True,
                                    clearable=False,
                                    className="dash-bootstrap",
                                ),
                            ],
                            md=3,
                            sm=6,
                        ),
                        # Telemetry Action Button
                        dbc.Col(
                            [
                                html.Label("Comparison Engine", className="small text-light fw-bold mb-1"),
                                dbc.Button(
                                    "Load & Compare Telemetry",
                                    id="btn-load-telemetry",
                                    color="primary",
                                    disabled=True,
                                    className="w-100 fw-bold",
                                ),
                            ],
                            md=3,
                            sm=6,
                        ),
                        # Loading feedback spinner
                        dbc.Col(
                            [
                                html.Label("Engine Status", className="small text-light fw-bold mb-1"),
                                html.Div(
                                    id="telemetry-status-message",
                                    children="Loading circuits...",
                                    className="small text-info pt-2",
                                ),
                            ],
                            md=3,
                            sm=6,
                        ),
                    ],
                    className="g-2 align-items-center",
                ),
            ]
        ),
        className="bg-dark border-secondary mb-3 shadow-sm",
    )


def build_kpi_cards() -> dbc.Row:
    """Builds the driver performance and lap comparison KPI cards."""
    return dbc.Row(
        [
            # Driver A Card
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.Div(
                                [
                                    html.Span("DRIVER A", className="badge bg-primary me-2"),
                                    html.H5(id="kpi-driver-a-name", children="--", className="d-inline text-white fw-bold"),
                                ],
                                className="mb-2",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Div("Target Lap", className="text-light small"),
                                            html.H6(id="kpi-lap-a-time", children="--", className="text-light"),
                                        ],
                                        width=6,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Div("Theoretical Best", className="text-light small"),
                                            html.H6(id="kpi-ideal-a-time", children="--", className="text-warning"),
                                        ],
                                        width=6,
                                    ),
                                ]
                            ),
                        ]
                    ),
                    className="bg-dark border-secondary shadow-sm",
                ),
                md=4,
                sm=12,
                className="mb-2",
            ),
            # Delta / Head to Head Card
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.Div("LAP DELTA (A - B)", className="text-light small text-center fw-bold"),
                            html.H3(
                                id="kpi-lap-delta",
                                children="--",
                                className="text-center fw-bold my-1 text-info",
                            ),
                            html.Div(
                                id="kpi-delta-subtext",
                                children="Select drivers to compute delta",
                                className="small text-light text-center",
                            ),
                        ]
                    ),
                    className="bg-dark border-secondary shadow-sm",
                ),
                md=4,
                sm=12,
                className="mb-2",
            ),
            # Driver B Card
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.Div(
                                [
                                    html.Span("DRIVER B", className="badge bg-info me-2"),
                                    html.H5(id="kpi-driver-b-name", children="--", className="d-inline text-white fw-bold"),
                                ],
                                className="mb-2",
                            ),
                            dbc.Row(
                                [
                                    dbc.Col(
                                        [
                                            html.Div("Target Lap", className="text-light small"),
                                            html.H6(id="kpi-lap-b-time", children="--", className="text-light"),
                                        ],
                                        width=6,
                                    ),
                                    dbc.Col(
                                        [
                                            html.Div("Theoretical Best", className="text-light small"),
                                            html.H6(id="kpi-ideal-b-time", children="--", className="text-warning"),
                                        ],
                                        width=6,
                                    ),
                                ]
                            ),
                        ]
                    ),
                    className="bg-dark border-secondary shadow-sm",
                ),
                md=4,
                sm=12,
                className="mb-2",
            ),
        ],
        className="mb-2",
    )


def build_telemetry_section() -> dbc.Row:
    """Builds the main side-by-side section with Stacked Telemetry Plots and 2D Track Map."""
    return dbc.Row(
        [
            # Left: Stacked Telemetry Graphs (Speed, Pedal, Gear, Delta)
            dbc.Col(
                dbc.Card(
                    [
                        dbc.CardHeader(
                            html.Div(
                                [
                                    html.Span("SPATIAL TELEMETRY (CUBIC SPLINE 1M GRID)", className="fw-bold small", style={"color": "#000000"}),
                                    html.Span(
                                        " • Hover over graph to inspect live track position",
                                        className="text-light small ms-2",
                                    ),
                                ],
                                className="d-flex align-items-center",
                            ),
                            className="bg-dark border-secondary py-2",
                        ),
                        dbc.CardBody(
                            dcc.Loading(
                                type="circle",
                                color="#E10600",
                                children=dcc.Graph(
                                    id="telemetry-graph",
                                    figure=create_telemetry_figure(pd.DataFrame(), pd.DataFrame()),
                                    config={
                                        "responsive": True,
                                        "displaylogo": False,
                                        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                                    },
                                    style={"height": "720px"},
                                ),
                            ),
                            className="p-1",
                        ),
                    ],
                    className="bg-dark border-secondary shadow-sm",
                ),
                lg=8,
                md=12,
                className="mb-3",
            ),
            # Right: 2D Track Map with Micro-Sector Dominance and Live Hover Dot
            dbc.Col(
                dbc.Card(
                    [
                        dbc.CardHeader(
                            html.Div(
                                [
                                    html.Span("CIRCUIT MAP & MICRO-SECTORS", className="fw-bold small", style={"color": "#000000"}),
                                    html.Span(" • Synchronized Hover Dot", className="text-info small ms-2"),
                                ],
                                className="d-flex align-items-center justify-content-between",
                            ),
                            className="bg-dark border-secondary py-2",
                        ),
                        dbc.CardBody(
                            [
                                dcc.Loading(
                                    type="circle",
                                    color="#E10600",
                                    children=dcc.Graph(
                                        id="track-map-graph",
                                        figure=create_track_map_figure(pd.DataFrame()),
                                        config={"responsive": True, "displaylogo": False},
                                        style={"height": "480px"},
                                    ),
                                ),
                                html.Hr(className="my-2 border-secondary"),
                                html.Div(
                                    [
                                        html.Div("Micro-Sector Dominance Breakdown", className="text-light small fw-bold mb-1"),
                                        html.Div(
                                            id="micro-sector-summary-text",
                                            children="Select session, drivers, and laps to analyze",
                                            className="small text-light",
                                        ),
                                    ]
                                ),
                            ],
                            className="p-2",
                        ),
                    ],
                    className="bg-dark border-secondary shadow-sm",
                ),
                lg=4,
                md=12,
                className="mb-3",
            ),
        ]
    )


def build_corner_table_section() -> dbc.Row:
    """Builds the automated turn-by-turn corner breakdown comparison table."""
    return dbc.Row(
        [
            dbc.Col(
                dbc.Card(
                    [
                        dbc.CardHeader(
                            html.Div(
                                [
                                    html.Span("AUTOMATED CORNER BREAKDOWN", className="fw-bold small", style={"color": "#000000"}),
                                    html.Span(
                                        " • Braking Point, Apex Minimum Speed, Throttle Pick-Up & Trail-Braking",
                                        className="text-light small ms-2",
                                    ),
                                ]
                            ),
                            className="bg-dark border-secondary py-2",
                        ),
                        dbc.CardBody(
                            dash_table.DataTable(
                                id="corner-analysis-table",
                                columns=[
                                    {"name": "Turn", "id": "Turn"},
                                    {"name": "Dist (m)", "id": "Distance (m)"},
                                    {"name": "A Brake (m)", "id": "A Brake (m)"},
                                    {"name": "B Brake (m)", "id": "B Brake (m)"},
                                    {"name": "Brake Δ (m)", "id": "Brake Delta (m)"},
                                    {"name": "A Apex (km/h)", "id": "A Apex (km/h)"},
                                    {"name": "B Apex (km/h)", "id": "B Apex (km/h)"},
                                    {"name": "Apex Δ (km/h)", "id": "Apex Delta (km/h)"},
                                    {"name": "A Throttle (m)", "id": "A Throttle (m)"},
                                    {"name": "B Throttle (m)", "id": "B Throttle (m)"},
                                    {"name": "A Trail (m)", "id": "A Trail (m)"},
                                    {"name": "B Trail (m)", "id": "B Trail (m)"},
                                ],
                                data=[],
                                style_as_list_view=True,
                                style_header={
                                    "backgroundColor": "#15151e",
                                    "color": "#FFFFFF",
                                    "fontWeight": "bold",
                                    "borderBottom": "2px solid #E10600",
                                    "fontSize": "11px",
                                    "textAlign": "center",
                                },
                                style_cell={
                                    "backgroundColor": "#1b1b24",
                                    "color": "#F1F5F9",
                                    "fontSize": "11px",
                                    "textAlign": "center",
                                    "padding": "6px",
                                    "border": "1px solid #282836",
                                },
                                style_data_conditional=[
                                    {
                                        "if": {"row_index": "odd"},
                                        "backgroundColor": "#20202c",
                                    },
                                    {
                                        "if": {
                                            "column_id": "Apex Delta (km/h)",
                                            "filter_query": "{Apex Delta (km/h)} > 0",
                                        },
                                        "color": "#3671C6",
                                        "fontWeight": "bold",
                                    },
                                    {
                                        "if": {
                                            "column_id": "Apex Delta (km/h)",
                                            "filter_query": "{Apex Delta (km/h)} < 0",
                                        },
                                        "color": "#6CD3BF",
                                        "fontWeight": "bold",
                                    },
                                ],
                                page_size=15,
                            ),
                            className="p-2",
                        ),
                    ],
                    className="bg-dark border-secondary shadow-sm",
                ),
                width=12,
                className="mb-3",
            )
        ]
    )


def build_strategy_and_degradation_section() -> dbc.Row:
    """Builds the Lap Timeline and Tire Degradation regression panels."""
    return dbc.Row(
        [
            # Left: Lap Timeline with flags
            dbc.Col(
                dbc.Card(
                    [
                        dbc.CardHeader(
                            html.Span("RACE STRATEGY & LAP TIMELINE", className="fw-bold small", style={"color": "#000000"}),
                            className="bg-dark border-secondary py-2",
                        ),
                        dbc.CardBody(
                            dcc.Graph(
                                id="lap-timeline-graph",
                                config={"responsive": True, "displaylogo": False},
                                style={"height": "320px"},
                            ),
                            className="p-1",
                        ),
                    ],
                    className="bg-dark border-secondary shadow-sm",
                ),
                lg=6,
                md=12,
                className="mb-3",
            ),
            # Right: Tire Degradation Regression
            dbc.Col(
                dbc.Card(
                    [
                        dbc.CardHeader(
                            html.Span("TIRE DEGRADATION MODEL (FUEL-CORRECTED)", className="fw-bold small", style={"color": "#000000"}),
                            className="bg-dark border-secondary py-2",
                        ),
                        dbc.CardBody(
                            dcc.Graph(
                                id="tire-degradation-graph",
                                config={"responsive": True, "displaylogo": False},
                                style={"height": "320px"},
                            ),
                            className="p-1",
                        ),
                    ],
                    className="bg-dark border-secondary shadow-sm",
                ),
                lg=6,
                md=12,
                className="mb-3",
            ),
        ]
    )


def build_dashboard_layout(years: List[int]) -> html.Div:
    """Combines all dashboard components into the single-page application layout."""
    return html.Div(
        [
            # In-memory stores for clientside fast hover and state
            dcc.Store(id="store-session-key"),
            dcc.Store(id="store-driver-a-meta"),
            dcc.Store(id="store-driver-b-meta"),
            # Main UI
            build_header(),
            dbc.Container(
                [
                    build_controls_card(years),
                    build_kpi_cards(),
                    build_telemetry_section(),
                    build_corner_table_section(),
                    build_strategy_and_degradation_section(),
                ],
                fluid=True,
                style={"maxWidth": "1800px"},
            ),
        ],
        style={"backgroundColor": "#0e0e14", "minHeight": "100vh"},
    )
