# Ephemeral OpenF1 Telemetry & Race Engineering Dashboard

A high-performance, single-page web dashboard built in Python that ingests Formula 1 telemetry via the OpenF1 REST API, processes spatial telemetry onto uniform distance grids, and renders synchronized race engineering charts.

> **CRITICAL OPERATIONAL CONSTRAINT: ZERO DISK PERSISTENCE**  
> This application executes **entirely in RAM**. No JSON, Parquet, SQLite, CSV, or cache files are written to the local disk. Memory references are explicitly tracked and garbage-collected (`gc.collect()`) upon switching sessions or drivers.

---

## Architecture & Codebase Structure

```
f1_telemetry_dashboard/
│
├── ingestion/                 # API connection & data fetchers
│   ├── __init__.py
│   ├── openf1_client.py       # Base HTTP client with in-RAM caching & retry logic
│   ├── metadata_fetcher.py    # Fetch sessions, drivers, laps, stints, pit stops & flags
│   └── telemetry_fetcher.py   # Selective on-demand car_data & location merging
│
├── calculations/              # Processing, math, & domain logic
│   ├── __init__.py
│   ├── spatial_resampler.py   # Cubic spline fitting & uniform 1m distance grid interpolation
│   ├── micro_sector_engine.py # Mini-sector timing deltas, speed deficits & dominance mapping
│   ├── tire_degradation.py    # Fuel-corrected pace filtering & compound regression slopes
│   ├── corner_analysis.py     # Automated braking, apex min speed, throttle pick-up detection
│   └── ideal_lap.py           # Theoretical ideal lap builder from sector best splits
│
├── visualization/             # UI components & interactive plotting
│   ├── __init__.py
│   ├── dashboard.py           # Dark F1-themed layout with KPI cards & control bars
│   ├── telemetry_plots.py     # Synced multi-trace charts (Speed, Pedal, Gear, Time Delta)
│   ├── track_map.py           # 2D circuit map with micro-sectors & synchronized hover dot
│   └── degradation_plots.py   # Stint wear vs. tire age charts & race lap timeline
│
├── security/                  # Memory safety, typing & resource guards
│   ├── __init__.py
│   ├── memory_manager.py      # Explicit RAM purging & gc.collect() lifecycle
│   └── data_downcaster.py     # Pandas dtype optimization (float64 -> float32, etc.)
│
├── app.py                     # Entry point application script
├── requirements.txt           # Dependency requirements
└── README.md                  # Execution instructions
```

---

## Key Features & Race Engineering Logic

### 1. Zero Disk Persistence & Memory Safeguards (`security/`)
- **Pandas Memory Downcasting (`data_downcaster.py`):** Automatically casts `float64` to `float32`, integers to `int16`/`int32`, and low-cardinality string columns (compounds, driver numbers) to `category`, reducing memory usage by 50-70%.
- **RAM Purging (`memory_manager.py`):** Clears registered in-RAM function caches and triggers explicit `gc.collect(0)`, `gc.collect(1)`, and `gc.collect(2)` cycles on session/driver transitions.
- **Process Memory Monitoring:** Live RSS memory usage badge in the header bar.

### 2. Selective Lazy Ingestion (`ingestion/`)
- **Metadata First:** Fetches only lightweight session metadata (`sessions`, `drivers`, `laps`, `stints`, `pit`, `race_control`).
- **Targeted Telemetry Ingest:** Heavy time-series (`car_data` and `location`) are pulled **strictly on demand** for the selected 2 drivers and target laps.
- **Safe Network Layer:** Uses connection pooling, retries, timeout safety (`timeout=15.0`), and single-pass JSON deserialization.

### 3. Spatial Distance Resampling (`calculations/spatial_resampler.py`)
- Telemetry streams recorded at ~3.7 Hz have differing vehicle speeds and time timestamps.
- Telemetry channels (`speed`, `throttle`, `brake`, `gear`, `x`, `y`, `time_s`) are fitted with natural cubic splines (`scipy.interpolate.CubicSpline`) and resampled onto a standard uniform distance grid:
  $$D \in [0, L] \quad \text{with step } \Delta s = 1.0\text{ meter}$$
- Gives Driver A and Driver B exact index-to-index distance alignment for differential analysis.

### 4. Automated Corner Breakdown (`calculations/corner_analysis.py`)
- Automatically detects corner apexes from local speed minima ($v_{\text{min}}$) using `scipy.signal.find_peaks`.
- For each turn, extracts:
  - **Braking Point:** Exact distance where brake pressure rises $>5\%$.
  - **Apex Speed:** Minimum speed ($v_{\text{min}}$) through the corner.
  - **Throttle Pick-up Point:** Distance where throttle application exceeds $>10\%$.
  - **Trail-Braking & Style Indicator:** Distance of overlapping brake and throttle or braking extended into the apex.

### 5. Mini-Sector Delta Engine (`calculations/micro_sector_engine.py`)
- Segments the circuit into 25 micro-sectors.
- Computes time delta ($\Delta t = t_B - t_A$) and speed delta ($\Delta v = v_A - v_B$).
- Identifies the dominant driver per sector and colors track map segments accordingly.

### 6. Fuel-Corrected Tire Degradation (`calculations/tire_degradation.py`)
- Filters out pit in/out laps, SC/VSC laps, and deleted track limits laps.
- Corrects for fuel mass burn ($\approx -0.050$ s/lap pace advantage due to fuel reduction):
  $$t_{\text{corrected}} = t_{\text{lap}} + 0.050 \times (L - 1)$$
  TO change it enter to the file. Change the variable fuel_effect_per_lap
- Fits linear regression per tire compound ($t_{\text{corrected}} = a \cdot \text{TireAge} + b$) to extract degradation slope ($a = \text{sec/lap}$) and $R^2$.

### 7. Theoretical Ideal Lap Builder (`calculations/ideal_lap.py`)
- Evaluates personal best Sector 1, 2, and 3 splits across all valid laps in the session.
- Calculates potential time gain:
  $$\Delta t_{\text{potential}} = \text{Actual Best Lap} - \text{Theoretical Ideal Lap}$$

### 8. Synchronized Real-Time Cursor Tracking
- **60 FPS Clientside Callback:** Moving the cursor over any telemetry trace (Speed, Brake, Throttle, Gear, Delta) reads the embedded track coordinates and continuously repositions a high-visibility neon indicator dot on the 2D Circuit Map with **zero network latency**.

---

## Installation & Execution

### 1. Virtual Environment Setup
Ensure Python 3.10+ is installed. Create and activate a virtual environment:

```powershell
# Using uv (fastest)
uv venv .venv
.\.venv\Scripts\activate

# Or using standard python
python -m venv .venv
.\.venv\Scripts\activate
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Launch the Dashboard
```powershell
python app.py
```

Open your browser at:
```
  http://127.0.0.1:8050
```

---

## Quick Start Guide

1. **Select Season & Grand Prix:** Choose a season (e.g., `2024`) and Grand Prix (e.g., `Sakhir` or `Monaco`).
2. **Select Session:** Select `Race` or `Qualifying`.
3. **Choose Drivers:** Pick Driver A (e.g., `VER #1`) and Driver B (e.g., `HAM #44`).
4. **Choose Target Laps:** Fastest valid laps are automatically pre-selected.
5. **Click "Load & Compare Telemetry":** Fetches and processes telemetry in-RAM, displaying:
   - Synchronized stacked telemetry graphs (Speed, Throttle/Brake, Gear, Time Delta)
   - 2D Track Map with micro-sector dominance
   - Automated turn-by-turn corner breakdown table
   - Lap timeline with pit, safety car, and deletion markers
   - Fuel-corrected tire wear regression curves
6. **Live Hover Exploration:** Move your mouse over any telemetry curve (e.g. Turn 4 braking zone) to watch the cursor dot track the car's exact position on the 2D circuit map.
7. **Purge RAM:** Click **"Purge RAM"** or change session to clear all in-RAM caches and trigger explicit garbage collection.
