"""
Ephemeral OpenF1 Telemetry & Race Engineering Dashboard.
Executes 100% in RAM with zero disk persistence.
"""

import sys
import os
import gc
import logging
from typing import Dict, List, Optional, Tuple

import dash
from dash import Input, Output, State, html, dcc, no_update, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np

# Ensure project modules are importable
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
f1_dir = os.path.join(current_dir, "f1_telemetry_dashboard")
if os.path.exists(f1_dir) and f1_dir not in sys.path:
    sys.path.insert(0, f1_dir)

from ingestion.openf1_client import OpenF1Client
from ingestion.metadata_fetcher import MetadataFetcher
from ingestion.telemetry_fetcher import TelemetryFetcher
from calculations.spatial_resampler import SpatialResampler
from calculations.micro_sector_engine import MicroSectorEngine
from calculations.corner_analysis import CornerAnalyzer
from calculations.tire_degradation import TireDegradationModel
from calculations.ideal_lap import IdealLapBuilder
from visualization.dashboard import build_dashboard_layout
from visualization.telemetry_plots import create_telemetry_figure
from visualization.track_map import create_track_map_figure
from visualization.degradation_plots import create_lap_timeline_figure, create_degradation_figure
from security.memory_manager import purge_memory, get_process_memory_mb, purge_session_state
from security.data_downcaster import downcast_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("f1_dashboard")

# In-RAM ephemeral singletons (Strictly memory-resident, zero disk writes)
api_client = OpenF1Client(timeout=15.0)
meta_fetcher = MetadataFetcher(api_client)
telemetry_fetcher = TelemetryFetcher(api_client)
resampler = SpatialResampler(step_meters=1.0)
micro_engine = MicroSectorEngine(num_micro_sectors=25)
corner_engine = CornerAnalyzer()
tire_engine = TireDegradationModel()
ideal_engine = IdealLapBuilder()

# In-RAM cache for currently loaded session data (Max 2 drivers at any time)
SESSION_RAM_STORAGE: Dict[str, pd.DataFrame] = {}

# Initialize Dash application with Cyborg dark bootstrap theme
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;900&display=swap",
    ],
    title="OpenF1 Telemetry Dashboard",
    suppress_callback_exceptions=True,
)
server = app.server

# Set initial application layout
initial_years = meta_fetcher.get_years()
app.layout = build_dashboard_layout(initial_years)


def _build_corner_columns(df: pd.DataFrame) -> List[Dict[str, str]]:
    """Builds Dash DataTable column specs matching corner_analysis output columns."""
    if df.empty:
        return [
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
        ]
    cols: List[Dict] = []
    for col in df.columns:
        spec: Dict = {"name": col.replace("Delta", "Δ"), "id": col}
        if "Apex" in col:
            spec["type"] = "numeric"
            spec["format"] = {"specifier": ".2f"}
        cols.append(spec)
    return cols


# =====================================================================
# CLIENTSIDE CALLBACK 0: Instant Cascading Disable & Clear on Selection Change
# Prevents selecting stale downstream options while upstream data is loading.
# =====================================================================
app.clientside_callback(
    """
    function(yearVal, circuitVal, sessionVal, purgeClicks, driverAVal, driverBVal) {
        var nu = window.dash_clientside.no_update;
        var out = new Array(38).fill(nu);
        var ctx = window.dash_clientside.callback_context;
        if (!ctx || !ctx.triggered || ctx.triggered.length === 0) {
            return out;
        }
        var trig = ctx.triggered[0].prop_id.split(".")[0];

        function clearDropdown(baseIdx, placeholder) {
            out[baseIdx] = [];
            out[baseIdx + 1] = null;
            out[baseIdx + 2] = true;
            out[baseIdx + 3] = placeholder;
        }

        function makeEmptyFig(msg) {
            return {
                data: [],
                layout: {
                    template: "plotly_dark",
                    paper_bgcolor: "#15151e",
                    plot_bgcolor: "#1b1b24",
                    annotations: [{
                        text: msg,
                        xref: "paper",
                        yref: "paper",
                        x: 0.5,
                        y: 0.5,
                        showarrow: false,
                        font: { size: 14, color: "#E5E7EB" }
                    }],
                    xaxis: { visible: false },
                    yaxis: { visible: false }
                }
            };
        }

        function clearResults(msg) {
            out[24] = true;
            out[25] = msg;
            out[26] = makeEmptyFig(msg);
            out[27] = makeEmptyFig(msg);
            out[28] = [];
            out[29] = msg;
            out[30] = "--";
            out[31] = "--";
            out[32] = "--";
            out[33] = msg;
            out[34] = makeEmptyFig(msg);
            out[35] = makeEmptyFig(msg);
            out[36] = "--";
            out[37] = "--";
        }

        if (trig === "year-selector") {
            clearDropdown(0, "Loading circuits...");
            clearDropdown(4, "Waiting for circuit...");
            clearDropdown(8, "Waiting for session...");
            clearDropdown(12, "Waiting for session...");
            clearDropdown(16, "Waiting for drivers...");
            clearDropdown(20, "Waiting for drivers...");
            clearResults("Loading circuits...");
        } else if (trig === "circuit-selector") {
            if (!circuitVal) { return out; }
            clearDropdown(4, "Loading sessions...");
            clearDropdown(8, "Waiting for session...");
            clearDropdown(12, "Waiting for session...");
            clearDropdown(16, "Waiting for drivers...");
            clearDropdown(20, "Waiting for drivers...");
            clearResults("Loading sessions...");
        } else if (trig === "session-selector" || trig === "btn-purge-ram") {
            if (trig === "btn-purge-ram" && !sessionVal) {
                out[25] = "RAM purged. Select a session.";
                return out;
            }
            if (trig === "session-selector" && !sessionVal) { return out; }
            clearDropdown(8, "Loading drivers...");
            clearDropdown(12, "Loading drivers...");
            clearDropdown(16, "Waiting for drivers...");
            clearDropdown(20, "Waiting for drivers...");
            clearResults(trig === "btn-purge-ram" ? "Purging RAM and reloading drivers..." : "Loading drivers...");
        } else if (trig === "driver-a-selector" || trig === "driver-b-selector") {
            if (!driverAVal) { return out; }
            clearDropdown(16, "Loading laps...");
            clearDropdown(20, "Loading laps...");
            clearResults("Loading laps for selected drivers...");
        }

        return out;
    }
    """,
    Output("circuit-selector", "options", allow_duplicate=True),
    Output("circuit-selector", "value", allow_duplicate=True),
    Output("circuit-selector", "disabled", allow_duplicate=True),
    Output("circuit-selector", "placeholder", allow_duplicate=True),
    Output("session-selector", "options", allow_duplicate=True),
    Output("session-selector", "value", allow_duplicate=True),
    Output("session-selector", "disabled", allow_duplicate=True),
    Output("session-selector", "placeholder", allow_duplicate=True),
    Output("driver-a-selector", "options", allow_duplicate=True),
    Output("driver-a-selector", "value", allow_duplicate=True),
    Output("driver-a-selector", "disabled", allow_duplicate=True),
    Output("driver-a-selector", "placeholder", allow_duplicate=True),
    Output("driver-b-selector", "options", allow_duplicate=True),
    Output("driver-b-selector", "value", allow_duplicate=True),
    Output("driver-b-selector", "disabled", allow_duplicate=True),
    Output("driver-b-selector", "placeholder", allow_duplicate=True),
    Output("lap-a-selector", "options", allow_duplicate=True),
    Output("lap-a-selector", "value", allow_duplicate=True),
    Output("lap-a-selector", "disabled", allow_duplicate=True),
    Output("lap-a-selector", "placeholder", allow_duplicate=True),
    Output("lap-b-selector", "options", allow_duplicate=True),
    Output("lap-b-selector", "value", allow_duplicate=True),
    Output("lap-b-selector", "disabled", allow_duplicate=True),
    Output("lap-b-selector", "placeholder", allow_duplicate=True),
    Output("btn-load-telemetry", "disabled", allow_duplicate=True),
    Output("telemetry-status-message", "children", allow_duplicate=True),
    Output("telemetry-graph", "figure", allow_duplicate=True),
    Output("track-map-graph", "figure", allow_duplicate=True),
    Output("corner-analysis-table", "data", allow_duplicate=True),
    Output("micro-sector-summary-text", "children", allow_duplicate=True),
    Output("kpi-lap-a-time", "children", allow_duplicate=True),
    Output("kpi-lap-b-time", "children", allow_duplicate=True),
    Output("kpi-lap-delta", "children", allow_duplicate=True),
    Output("kpi-delta-subtext", "children", allow_duplicate=True),
    Output("lap-timeline-graph", "figure", allow_duplicate=True),
    Output("tire-degradation-graph", "figure", allow_duplicate=True),
    Output("kpi-ideal-a-time", "children", allow_duplicate=True),
    Output("kpi-ideal-b-time", "children", allow_duplicate=True),
    Input("year-selector", "value"),
    Input("circuit-selector", "value"),
    Input("session-selector", "value"),
    Input("btn-purge-ram", "n_clicks"),
    Input("driver-a-selector", "value"),
    Input("driver-b-selector", "value"),
    prevent_initial_call=True,
)


# =====================================================================
# CALLBACK 1: Year selection -> Load Circuits
# =====================================================================
@app.callback(
    Output("circuit-selector", "options", allow_duplicate=True),
    Output("circuit-selector", "value", allow_duplicate=True),
    Output("circuit-selector", "disabled", allow_duplicate=True),
    Output("circuit-selector", "placeholder", allow_duplicate=True),
    Output("telemetry-status-message", "children", allow_duplicate=True),
    Input("year-selector", "value"),
    prevent_initial_call="initial_duplicate",
)
def update_circuits(selected_year: int):
    if not selected_year:
        return [], None, True, "Select season first...", "Select a season to load circuits."

    df_sessions = meta_fetcher.get_sessions(selected_year)
    if df_sessions.empty:
        return [], None, True, "No circuits found", "No circuits returned by OpenF1 for this season."

    # Group by meeting/circuit
    circuits = df_sessions.drop_duplicates(subset=["circuit_short_name"]).sort_values("date_start")
    options = []
    for _, row in circuits.iterrows():
        c_name = str(row.get("circuit_short_name", "Unknown"))
        country = str(row.get("country_name", "")) if pd.notna(row.get("country_name")) else ""
        label = f"{country} ({c_name})" if country else c_name
        options.append({"label": label, "value": c_name})

    default_val = options[0]["value"] if options else None
    return options, default_val, not bool(options), "Select Circuit...", "Loading sessions..."


# =====================================================================
# CALLBACK 2: Circuit selection -> Load Sessions
# =====================================================================
@app.callback(
    Output("session-selector", "options", allow_duplicate=True),
    Output("session-selector", "value", allow_duplicate=True),
    Output("session-selector", "disabled", allow_duplicate=True),
    Output("session-selector", "placeholder", allow_duplicate=True),
    Output("telemetry-status-message", "children", allow_duplicate=True),
    Input("circuit-selector", "value"),
    State("year-selector", "value"),
    prevent_initial_call="initial_duplicate",
)
def update_sessions(selected_circuit: str, selected_year: int):
    if not selected_circuit or not selected_year:
        return [], None, True, "Waiting for circuit...", no_update

    df_sessions = meta_fetcher.get_sessions(selected_year)
    if df_sessions.empty:
        return [], None, True, "No sessions found", "No sessions available for this circuit."

    circuit_sessions = df_sessions[df_sessions["circuit_short_name"] == selected_circuit].sort_values("date_start")
    options = []
    default_session_key = None

    for _, row in circuit_sessions.iterrows():
        s_key = int(row.get("session_key"))
        s_name = str(row.get("session_name", "Session"))
        options.append({"label": s_name, "value": s_key})
        if s_name.lower() == "race":
            default_session_key = s_key

    if not default_session_key and options:
        default_session_key = options[-1]["value"]

    if not options:
        return [], None, True, "No sessions found", "No sessions available for this circuit."

    return options, default_session_key, False, "Select Session...", "Loading drivers..."


# =====================================================================
# CALLBACK 3: Session selection -> Purge old data, Load Drivers
# =====================================================================
@app.callback(
    Output("driver-a-selector", "options", allow_duplicate=True),
    Output("driver-a-selector", "value", allow_duplicate=True),
    Output("driver-a-selector", "disabled", allow_duplicate=True),
    Output("driver-a-selector", "placeholder", allow_duplicate=True),
    Output("driver-b-selector", "options", allow_duplicate=True),
    Output("driver-b-selector", "value", allow_duplicate=True),
    Output("driver-b-selector", "disabled", allow_duplicate=True),
    Output("driver-b-selector", "placeholder", allow_duplicate=True),
    Output("store-session-key", "data"),
    Output("ram-usage-badge", "children"),
    Output("telemetry-status-message", "children", allow_duplicate=True),
    Input("session-selector", "value"),
    Input("btn-purge-ram", "n_clicks"),
    prevent_initial_call="initial_duplicate",
)
def handle_session_change(selected_session_key: Optional[int], n_purge: Optional[int]):
    # Explicit RAM purge when changing session or clicking Purge
    purge_session_state(SESSION_RAM_STORAGE)
    collected = purge_memory(clear_caches=True)
    ram_mb = get_process_memory_mb()
    ram_text = f"RAM: {ram_mb:.1f} MB (Purged {collected} refs)"

    if not selected_session_key:
        return (
            [], None, True, "Waiting for session...",
            [], None, True, "Waiting for session...",
            None, ram_text, no_update,
        )

    df_drivers = meta_fetcher.get_drivers(selected_session_key)
    if df_drivers.empty:
        return (
            [], None, True, "No drivers found",
            [], None, True, "No drivers found",
            selected_session_key, ram_text, "No drivers returned by OpenF1 for this session.",
        )

    # Cache drivers in RAM storage
    SESSION_RAM_STORAGE["drivers"] = df_drivers

    driver_options = []
    for _, d in df_drivers.iterrows():
        num = int(d.get("driver_number", 0))
        code = str(d.get("name_acronym", f"#{num}"))
        team = str(d.get("team_name", ""))
        label = f"{code} #{num} - {team}" if team else f"{code} #{num}"
        driver_options.append({"label": label, "value": num})

    val_a = driver_options[0]["value"] if len(driver_options) > 0 else None
    val_b = driver_options[1]["value"] if len(driver_options) > 1 else val_a

    return (
        driver_options, val_a, False, "Driver A...",
        driver_options, val_b, False, "Driver B...",
        selected_session_key, f"RAM: {get_process_memory_mb():.1f} MB",
        "Loading laps for selected drivers...",
    )


# =====================================================================
# CALLBACK 4: Driver selection -> Load Laps & Populate Lap Selectors
# =====================================================================
@app.callback(
    Output("lap-a-selector", "options", allow_duplicate=True),
    Output("lap-a-selector", "value", allow_duplicate=True),
    Output("lap-a-selector", "disabled", allow_duplicate=True),
    Output("lap-a-selector", "placeholder", allow_duplicate=True),
    Output("lap-b-selector", "options", allow_duplicate=True),
    Output("lap-b-selector", "value", allow_duplicate=True),
    Output("lap-b-selector", "disabled", allow_duplicate=True),
    Output("lap-b-selector", "placeholder", allow_duplicate=True),
    Output("btn-load-telemetry", "disabled", allow_duplicate=True),
    Output("telemetry-status-message", "children", allow_duplicate=True),
    Output("driver-a-dot", "style"),
    Output("driver-b-dot", "style"),
    Output("kpi-driver-a-name", "children"),
    Output("kpi-driver-b-name", "children"),
    Output("store-driver-a-meta", "data"),
    Output("store-driver-b-meta", "data"),
    Output("lap-timeline-graph", "figure", allow_duplicate=True),
    Output("tire-degradation-graph", "figure", allow_duplicate=True),
    Output("kpi-ideal-a-time", "children", allow_duplicate=True),
    Output("kpi-ideal-b-time", "children", allow_duplicate=True),
    Input("driver-a-selector", "value"),
    Input("driver-b-selector", "value"),
    State("store-session-key", "data"),
    prevent_initial_call="initial_duplicate",
)
def handle_driver_change(driver_a_num: Optional[int], driver_b_num: Optional[int], session_key: Optional[int]):
    empty_fig = create_lap_timeline_figure(None)
    empty_deg_fig = create_degradation_figure(pd.DataFrame(), {})

    if not session_key or not driver_a_num:
        return (
            [], None, True, "Waiting for drivers...",
            [], None, True, "Waiting for drivers...",
            True, no_update,
            {"color": "#3671C6"}, {"color": "#6CD3BF"},
            "--", "--", {}, {},
            empty_fig, empty_deg_fig, "--", "--"
        )

    # Clean old telemetry and previous drivers' laps from memory
    stale_keys = [
        k for k in list(SESSION_RAM_STORAGE.keys())
        if k in ("telemetry_a", "telemetry_b", "resampled_a", "resampled_b") or k.startswith("laps_")
    ]
    for k in stale_keys:
        SESSION_RAM_STORAGE.pop(k, None)
    gc.collect()

    df_drivers = SESSION_RAM_STORAGE.get("drivers", meta_fetcher.get_drivers(session_key))

    # Driver A metadata
    d_a_row = df_drivers[df_drivers["driver_number"] == driver_a_num] if not df_drivers.empty else pd.DataFrame()
    code_a = str(d_a_row.iloc[0].get("name_acronym", f"#{driver_a_num}")) if not d_a_row.empty else f"#{driver_a_num}"
    color_a = str(d_a_row.iloc[0].get("team_colour", "#3671C6")) if not d_a_row.empty else "#3671C6"

    # Driver B metadata
    code_b = "B"
    color_b = "#6CD3BF"
    if driver_b_num:
        d_b_row = df_drivers[df_drivers["driver_number"] == driver_b_num] if not df_drivers.empty else pd.DataFrame()
        code_b = str(d_b_row.iloc[0].get("name_acronym", f"#{driver_b_num}")) if not d_b_row.empty else f"#{driver_b_num}"
        color_b = str(d_b_row.iloc[0].get("team_colour", "#6CD3BF")) if not d_b_row.empty else "#6CD3BF"

    # Fetch laps for Driver A
    df_laps_a = meta_fetcher.get_laps(session_key, driver_a_num, enrich_flags=True)
    SESSION_RAM_STORAGE[f"laps_{driver_a_num}"] = df_laps_a

    # Fetch laps for Driver B
    df_laps_b = pd.DataFrame()
    if driver_b_num:
        df_laps_b = meta_fetcher.get_laps(session_key, driver_b_num, enrich_flags=True)
        SESSION_RAM_STORAGE[f"laps_{driver_b_num}"] = df_laps_b

    # Theoretical ideal lap times
    ideal_a = ideal_engine.calculate_ideal_lap_from_sectors(df_laps_a)
    ideal_b = ideal_engine.calculate_ideal_lap_from_sectors(df_laps_b)

    ideal_a_str = f"{ideal_a['theoretical_best']:.3f}s (-{ideal_a['potential_gain']:.3f}s)" if ideal_a['theoretical_best'] else "--"
    ideal_b_str = f"{ideal_b['theoretical_best']:.3f}s (-{ideal_b['potential_gain']:.3f}s)" if ideal_b['theoretical_best'] else "--"

    # Format lap selector options
    def format_lap_options(df_laps: pd.DataFrame):
        options = []
        best_lap_num = None
        best_time = float("inf")

        if df_laps.empty or "lap_number" not in df_laps.columns:
            return options, None

        for _, row in df_laps.iterrows():
            l_num = int(row.get("lap_number", 0))
            l_dur = row.get("lap_duration")
            flags = []
            if row.get("is_pit_lap"):
                flags.append("PIT")
            if row.get("is_vsc_sc"):
                flags.append("SC")
            if row.get("is_deleted_track_limits"):
                flags.append("DEL")

            flag_str = f" [{', '.join(flags)}]" if flags else ""
            if pd.notna(l_dur) and float(l_dur) > 0:
                time_str = f"{float(l_dur):.3f}s"
                if not flags and float(l_dur) < best_time:
                    best_time = float(l_dur)
                    best_lap_num = l_num
            else:
                time_str = "No time"

            options.append({"label": f"Lap {l_num}: {time_str}{flag_str}", "value": l_num})

        if best_lap_num is None and options:
            best_lap_num = options[0]["value"]

        return options, best_lap_num

    opts_a, best_a = format_lap_options(df_laps_a)
    opts_b, best_b = format_lap_options(df_laps_b)

    # Lap Timeline Figure
    timeline_fig = create_lap_timeline_figure(
        df_laps_a, df_laps_b,
        driver_a_code=code_a, driver_b_code=code_b,
        color_a=color_a, color_b=color_b
    )

    # Stints & Tire Degradation Figure (Fit for Driver A)
    df_stints_a = meta_fetcher.get_stints(session_key, driver_a_num)
    deg_df, fits = tire_engine.fit_degradation(df_laps_a, df_stints_a)
    deg_fig = create_degradation_figure(deg_df, fits, driver_code=code_a)

    meta_a = {"code": code_a, "color": color_a, "number": driver_a_num}
    meta_b = {"code": code_b, "color": color_b, "number": driver_b_num}

    lap_a_disabled = not bool(opts_a)
    lap_a_ph = "Select Lap A..." if opts_a else "No laps available"
    lap_b_disabled = not bool(opts_b)
    lap_b_ph = "Select Lap B..." if opts_b else ("No laps available" if driver_b_num else "Select Driver B...")
    btn_disabled = best_a is None
    status_msg = (
        "Laps loaded. Select target laps and click Load & Compare Telemetry."
        if opts_a
        else "No laps returned by OpenF1 for Driver A."
    )

    return (
        opts_a, best_a, lap_a_disabled, lap_a_ph,
        opts_b, best_b, lap_b_disabled, lap_b_ph,
        btn_disabled, status_msg,
        {"color": color_a}, {"color": color_b},
        f"{code_a} #{driver_a_num}", f"{code_b} #{driver_b_num}",
        meta_a, meta_b,
        timeline_fig, deg_fig,
        ideal_a_str, ideal_b_str,
    )


# =====================================================================
# CALLBACK 5: Load & Compare Telemetry
# =====================================================================
@app.callback(
    Output("telemetry-graph", "figure", allow_duplicate=True),
    Output("track-map-graph", "figure", allow_duplicate=True),
    Output("corner-analysis-table", "data", allow_duplicate=True),
    Output("corner-analysis-table", "columns"),
    Output("micro-sector-summary-text", "children", allow_duplicate=True),
    Output("kpi-lap-a-time", "children", allow_duplicate=True),
    Output("kpi-lap-b-time", "children", allow_duplicate=True),
    Output("kpi-lap-delta", "children", allow_duplicate=True),
    Output("kpi-delta-subtext", "children", allow_duplicate=True),
    Output("telemetry-status-message", "children", allow_duplicate=True),
    Input("btn-load-telemetry", "n_clicks"),
    State("lap-a-selector", "value"),
    State("lap-b-selector", "value"),
    State("store-session-key", "data"),
    State("store-driver-a-meta", "data"),
    State("store-driver-b-meta", "data"),
    running=[
        (Output("btn-load-telemetry", "disabled"), True, False),
        (Output("btn-load-telemetry", "children"), "Loading Telemetry...", "Load & Compare Telemetry"),
    ],
    prevent_initial_call=True,
)
def load_and_compare_telemetry(
    n_clicks: Optional[int],
    lap_a_num: Optional[int],
    lap_b_num: Optional[int],
    session_key: Optional[int],
    meta_a: Optional[Dict],
    meta_b: Optional[Dict],
):
    empty_telem = create_telemetry_figure(pd.DataFrame(), pd.DataFrame())
    empty_map = create_track_map_figure(pd.DataFrame())
    default_cols = _build_corner_columns(pd.DataFrame())

    if not session_key or not meta_a or not lap_a_num:
        return (
            empty_telem, empty_map, [], default_cols, "Select session and laps to analyze",
            "--", "--", "--", "No data", "Ready"
        )

    driver_a_num = meta_a.get("number")
    driver_b_num = meta_b.get("number") if meta_b else None
    code_a = meta_a.get("code", "A")
    color_a = meta_a.get("color", "#3671C6")
    code_b = meta_b.get("code", "B") if meta_b else "B"
    color_b = meta_b.get("color", "#6CD3BF") if meta_b else "#6CD3BF"

    # Disambiguate column labels when comparing two laps from the same driver
    label_a = f"{code_a} (A)" if code_a == code_b else code_a
    label_b = f"{code_b} (B)" if code_a == code_b else code_b

    # Retrieve lap metadata dicts
    df_laps_a = SESSION_RAM_STORAGE.get(f"laps_{driver_a_num}", pd.DataFrame())
    df_laps_b = SESSION_RAM_STORAGE.get(f"laps_{driver_b_num}", pd.DataFrame()) if driver_b_num else pd.DataFrame()

    row_lap_a = df_laps_a[df_laps_a["lap_number"] == lap_a_num] if not df_laps_a.empty else pd.DataFrame()
    row_lap_b = df_laps_b[df_laps_b["lap_number"] == lap_b_num] if not df_laps_b.empty else pd.DataFrame()

    if row_lap_a.empty:
        return (
            empty_telem, empty_map, [], default_cols, "Lap data missing for Driver A",
            "--", "--", "--", "Missing lap", "Error"
        )

    lap_dict_a = row_lap_a.iloc[0].to_dict()
    lap_dur_a = float(lap_dict_a.get("lap_duration", 0.0)) if pd.notna(lap_dict_a.get("lap_duration")) else 0.0

    try:
        # Fetch selective telemetry for Driver A
        df_telem_a = telemetry_fetcher.get_lap_telemetry(session_key, driver_a_num, lap_dict_a)

        # Fetch selective telemetry for Driver B
        df_telem_b = pd.DataFrame()
        lap_dur_b = 0.0
        if driver_b_num and not row_lap_b.empty:
            lap_dict_b = row_lap_b.iloc[0].to_dict()
            lap_dur_b = float(lap_dict_b.get("lap_duration", 0.0)) if pd.notna(lap_dict_b.get("lap_duration")) else 0.0
            df_telem_b = telemetry_fetcher.get_lap_telemetry(session_key, driver_b_num, lap_dict_b)

        if df_telem_a.empty:
            return (
                empty_telem, empty_map, [], default_cols, "OpenF1 returned empty telemetry stream for Driver A",
                f"{lap_dur_a:.3f}s" if lap_dur_a > 0 else "--", "--", "--", "No car_data",
                "Failed to load telemetry from OpenF1 (no data or rate limit)"
            )

        # Spatial Resampling onto uniform 1m distance grid
        if not df_telem_b.empty:
            res_a, res_b = resampler.align_pair(df_telem_a, df_telem_b)
        else:
            res_a = resampler.resample_lap(df_telem_a)
            res_b = pd.DataFrame()

        if res_a.empty:
            return (
                empty_telem, empty_map, [], default_cols, "Insufficient telemetry points for spatial resampling",
                f"{lap_dur_a:.3f}s" if lap_dur_a > 0 else "--", "--", "--", "Too few samples",
                "Failed to resample telemetry"
            )

        # Corner Breakdown detection
        corner_comp_df = corner_engine.compare_corners(res_a, res_b, driver_a_code=label_a, driver_b_code=label_b)

        # Micro-Sector Timing and Dominance Engine
        if not res_b.empty:
            micro_summary, tagged_a, tagged_b = micro_engine.compute_micro_sectors(
                res_a, res_b, driver_a_code=label_a, driver_b_code=label_b
            )
            if not micro_summary.empty and "winner" in micro_summary.columns:
                a_wins = len(micro_summary[micro_summary["winner"] == label_a])
                b_wins = len(micro_summary[micro_summary["winner"] == label_b])
                ties = len(micro_summary[micro_summary["winner"] == "TIE"])
                dom_text = f"{label_a}: {a_wins} sectors | {label_b}: {b_wins} sectors | Tied: {ties}"
            else:
                dom_text = "Micro-sector comparison unavailable"
        else:
            tagged_a = res_a
            dom_text = "Single driver comparison"

        # Telemetry Figure
        telem_fig = create_telemetry_figure(
            res_a, res_b,
            driver_a_code=label_a, driver_b_code=label_b,
            color_a=color_a, color_b=color_b,
            corner_summary_df=corner_comp_df
        )

        # Track Map Figure
        map_fig = create_track_map_figure(
            tagged_a,
            driver_a_code=label_a, driver_b_code=label_b,
            color_a=color_a, color_b=color_b,
            corner_summary_df=corner_comp_df
        )
    except Exception as exc:
        logger.exception("Telemetry processing failed for session=%s, lap_a=%s, lap_b=%s", session_key, lap_a_num, lap_b_num)
        return (
            empty_telem, empty_map, [], default_cols, f"Telemetry error: {exc}",
            f"{lap_dur_a:.3f}s" if lap_dur_a > 0 else "--", "--", "--", "Processing error",
            f"Failed to load telemetry: {exc}"
        )

    # Delta KPIs
    lap_a_str = f"{lap_dur_a:.3f} s" if lap_dur_a > 0 else "--"
    lap_b_str = f"{lap_dur_b:.3f} s" if lap_dur_b > 0 else "--"
    if lap_dur_a > 0 and lap_dur_b > 0:
        delta_val = lap_dur_a - lap_dur_b
        delta_str = f"{delta_val:+.3f} s"
        if delta_val < 0:
            subtext = f"{label_a} is {-delta_val:.3f}s faster"
        elif delta_val > 0:
            subtext = f"{label_b} is {delta_val:.3f}s faster"
        else:
            subtext = "Identical lap time"
    else:
        delta_str = "--"
        subtext = "Comparison unavailable"

    corner_cols = _build_corner_columns(corner_comp_df)
    corner_records = corner_comp_df.to_dict(orient="records") if not corner_comp_df.empty else []
    status_msg = f"Telemetry loaded successfully: {len(res_a)} spatial points (1m grid)"

    return (
        telem_fig, map_fig, corner_records, corner_cols, dom_text,
        lap_a_str, lap_b_str, delta_str, subtext, status_msg
    )


# =====================================================================
# CLIENTSIDE CALLBACK: Linked Cursor Hover & Click (Zero latency, ~60 FPS)
# Synchronizes telemetry graph distance hover/click with 2D track map dot
# =====================================================================
app.clientside_callback(
    """
    function(hoverData, clickData, currentMapFig) {
        var ctx = window.dash_clientside.callback_context;
        var eventData = hoverData;
        if (ctx && ctx.triggered && ctx.triggered.length > 0 && ctx.triggered[0].prop_id.endsWith(".clickData")) {
            eventData = clickData;
        }
        if (!eventData || !eventData.points || eventData.points.length === 0) {
            return window.dash_clientside.no_update;
        }
        if (!currentMapFig || !currentMapFig.data) {
            return window.dash_clientside.no_update;
        }

        var xCoord = null;
        var yCoord = null;
        var hoverLabel = "Track Position";

        // Find the first hovered/clicked point carrying [x, y, dist, speed, time_s]
        for (var j = 0; j < eventData.points.length; j++) {
            var pt = eventData.points[j];
            if (pt.customdata && pt.customdata.length >= 2) {
                xCoord = pt.customdata[0];
                yCoord = pt.customdata[1];
                if (pt.customdata.length >= 4) {
                    var d = Math.round(pt.customdata[2]);
                    var s = Math.round(pt.customdata[3]);
                    hoverLabel = "Dist: " + d + "m | Speed: " + s + " km/h";
                }
                break;
            }
        }

        if (xCoord === null || yCoord === null) {
            return window.dash_clientside.no_update;
        }

        // Clone figure structure to trigger react update
        var updatedFig = Object.assign({}, currentMapFig);
        var traces = currentMapFig.data.slice();

        var found = false;
        for (var i = 0; i < traces.length; i++) {
            if (traces[i].name === "cursor_dot") {
                var dotTrace = Object.assign({}, traces[i]);
                dotTrace.x = [xCoord];
                dotTrace.y = [yCoord];
                dotTrace.hovertext = hoverLabel;
                traces[i] = dotTrace;
                found = true;
                break;
            }
        }

        if (!found) {
            return window.dash_clientside.no_update;
        }

        updatedFig.data = traces;
        return updatedFig;
    }
    """,
    Output("track-map-graph", "figure", allow_duplicate=True),
    Input("telemetry-graph", "hoverData"),
    Input("telemetry-graph", "clickData"),
    State("track-map-graph", "figure"),
    prevent_initial_call=True,
)


if __name__ == "__main__":
    logger.info("Starting Ephemeral OpenF1 Telemetry Dashboard...")
    logger.info("Operational Mode: ZERO DISK PERSISTENCE (RAM ONLY)")
    # Default local dev port
    app.run(debug=False, host="127.0.0.1", port=8050)
