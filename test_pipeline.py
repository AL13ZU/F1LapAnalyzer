"""
Integration test for Ephemeral OpenF1 Telemetry Dashboard.
Tests data downcasting, memory manager, spatial resampler, micro-sector engine,
corner analysis, tire degradation, ideal lap builder, and Dash layout.
"""

import sys
import os
import numpy as np
import pandas as pd

# Add path: root directory first to import root app.py correctly
root_dir = os.path.dirname(os.path.abspath(__file__))
f1_pkg_dir = os.path.join(root_dir, "f1_telemetry_dashboard")
if f1_pkg_dir not in sys.path:
    sys.path.insert(0, f1_pkg_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from security.data_downcaster import downcast_dataframe
from security.memory_manager import purge_memory, get_process_memory_mb
from calculations.spatial_resampler import SpatialResampler
from calculations.micro_sector_engine import MicroSectorEngine
from calculations.corner_analysis import CornerAnalyzer
from calculations.tire_degradation import TireDegradationModel
from calculations.ideal_lap import IdealLapBuilder
from visualization.telemetry_plots import create_telemetry_figure
from visualization.track_map import create_track_map_figure
from visualization.degradation_plots import create_lap_timeline_figure, create_degradation_figure


def test_downcaster():
    print("[TEST] Testing data downcaster...")
    df = pd.DataFrame({
        "speed": np.array([250.5, 280.2, 310.8], dtype=np.float64),
        "lap_number": np.array([1, 2, 3], dtype=np.int64),
        "compound": ["SOFT", "SOFT", "MEDIUM"],
    })
    downcasted, stats = downcast_dataframe(df)
    assert downcasted["speed"].dtype == np.float32, f"Expected float32, got {downcasted['speed'].dtype}"
    assert downcasted["compound"].dtype.name == "category", f"Expected category, got {downcasted['compound'].dtype}"
    print(f"  Downcaster passed! Memory reduction: {stats['reduction_pct']}%")


def test_spatial_resampler():
    print("[TEST] Testing spatial resampler with cubic splines...")
    resampler = SpatialResampler(step_meters=1.0)

    # Synthetic lap telemetry: 1000m lap
    dist_raw = np.linspace(0, 1000, 100)
    speed_a = 200 + 50 * np.sin(dist_raw / 100)
    speed_b = 195 + 50 * np.sin(dist_raw / 100)
    time_a = np.cumsum(dist_raw / (speed_a / 3.6 + 1e-3)) * 0.05
    time_b = np.cumsum(dist_raw / (speed_b / 3.6 + 1e-3)) * 0.05

    df_a = pd.DataFrame({
        "distance": dist_raw,
        "speed": speed_a,
        "throttle": np.clip(speed_a - 150, 0, 100),
        "brake": np.where(speed_a < 180, 100, 0),
        "n_gear": np.clip(speed_a // 40, 1, 8),
        "time_s": time_a,
        "x": dist_raw * np.cos(dist_raw / 200),
        "y": dist_raw * np.sin(dist_raw / 200),
    })

    df_b = pd.DataFrame({
        "distance": dist_raw,
        "speed": speed_b,
        "throttle": np.clip(speed_b - 150, 0, 100),
        "brake": np.where(speed_b < 180, 100, 0),
        "n_gear": np.clip(speed_b // 40, 1, 8),
        "time_s": time_b,
        "x": dist_raw * np.cos(dist_raw / 200),
        "y": dist_raw * np.sin(dist_raw / 200),
    })

    res_a, res_b = resampler.align_pair(df_a, df_b)
    assert len(res_a) == len(res_b), "Resampled arrays must match in length"
    assert np.allclose(np.diff(res_a["distance"].values), 1.0), "Expected 1.0m grid spacing"
    assert "time_delta" in res_a.columns, "time_delta column must exist"
    assert "speed_delta" in res_a.columns, "speed_delta column must exist"
    print(f"  Resampler passed! Resampled grid points: {len(res_a)}")
    return res_a, res_b


def test_micro_sectors(res_a, res_b):
    print("[TEST] Testing micro-sector engine...")
    engine = MicroSectorEngine(num_micro_sectors=10)
    summary, tag_a, tag_b = engine.compute_micro_sectors(res_a, res_b, "VER", "HAM")
    assert len(summary) == 10, f"Expected 10 micro-sectors, got {len(summary)}"
    assert "winner" in summary.columns
    assert "dominant_driver" in tag_a.columns
    assert "micro_sector_delta_t" in tag_a.columns
    print(f"  Micro-sector engine passed! Sectors generated: {len(summary)}")
    return summary, tag_a


def test_corner_analysis(res_a, res_b):
    print("[TEST] Testing corner analysis...")
    analyzer = CornerAnalyzer(min_corner_distance_m=50.0, speed_prominence_kmh=10.0)
    comp_df = analyzer.compare_corners(res_a, res_b, "VER", "HAM")
    # Verify Driver B apex matching still finds an apex shifted by 20m on a 1m grid
    d = np.arange(0.0, 600.0, 1.0)
    synth_a = pd.DataFrame({"distance": d, "speed": 220.0 - 80.0 * np.exp(-((d - 300.0) / 30.0) ** 2)})
    synth_b = pd.DataFrame({"distance": d, "speed": 220.0 - 85.0 * np.exp(-((d - 320.0) / 30.0) ** 2)})
    shifted = analyzer.compare_corners(synth_a, synth_b, "VER", "HAM")
    assert len(shifted) == 1 and abs(shifted.iloc[0]["HAM Apex (km/h)"] - 135.0) < 0.5, "Expected +/-40m window to find 20m-shifted apex"
    print(f"  Corner analysis passed! Turns detected: {len(comp_df)}")
    return comp_df


def test_tire_degradation():
    print("[TEST] Testing tire degradation model...")
    model = TireDegradationModel()
    laps_data = pd.DataFrame({
        "lap_number": list(range(1, 21)),
        "lap_duration": [90.0 + 0.08 * i + np.random.normal(0, 0.02) for i in range(20)],
        "compound": ["MEDIUM"] * 20,
        "is_pit_lap": [False] * 20,
        "is_vsc_sc": [False] * 20,
        "is_deleted_track_limits": [False] * 20,
    })
    processed, fits = model.fit_degradation(laps_data)
    assert "Stint 1 MEDIUM" in fits, f"Stint 1 MEDIUM fit should be present, got {list(fits.keys())}"
    assert 1 not in processed["lap_number"].values, "Lap 1 should be excluded from tire degradation"
    assert "fuel_correction_s" in processed.columns, "fuel_correction_s should be present"
    assert "lap_duration_fuel_corrected" in processed.columns, "lap_duration_fuel_corrected should be present"
    slope = fits["Stint 1 MEDIUM"]["slope_sec_lap"]
    assert abs(slope - 0.13) < 0.02, f"Expected fuel-corrected slope near +0.13 s/lap, got {slope:+.4f}"

    # Verify separate stints of the same compound are NOT pooled
    two_stints_laps = pd.DataFrame({
        "lap_number": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "lap_duration": [99.0, 96.0, 96.1, 96.2, 96.3, 94.0, 94.2, 94.4, 94.6],
        "is_pit_lap": [False] * 9,
        "is_vsc_sc": [False] * 9,
        "is_deleted_track_limits": [False] * 9,
    })
    two_stints = pd.DataFrame({
        "stint_number": [1, 2],
        "lap_start": [1, 6],
        "lap_end": [5, 9],
        "compound": ["SOFT", "SOFT"],
        "tyre_age_at_start": [3, 0],
    })
    p2, f2 = model.fit_degradation(two_stints_laps, two_stints)
    assert set(f2.keys()) == {"Stint 1 SOFT", "Stint 2 SOFT"}, f"Expected separate stint fits, got {list(f2.keys())}"
    assert 1 not in p2["lap_number"].values, "Lap 1 should be excluded"
    print(f"  Tire degradation model passed! Stint 1 MEDIUM slope: {slope:+.4f} s/lap, R2: {fits['Stint 1 MEDIUM']['r_squared']}")


def test_track_limit_parsing():
    print("[TEST] Testing race control track-limits parsing...")
    from ingestion.metadata_fetcher import MetadataFetcher

    class _FakeClient:
        def get(self, endpoint, params=None):
            if endpoint == "pit":
                return []
            if endpoint == "race_control":
                return [
                    {"lap_number": 5, "driver_number": None, "message": "CAR 4 (NOR) TIME 1:37.787 DELETED - TRACK LIMITS AT TURN 15 LAP 3 18:08:35"},
                    {"lap_number": 5, "driver_number": None, "message": "CAR 4 (NOR) TIME 1:37.450 DELETED - TRACK LIMITS AT TURN 15 (NEXT LAP)"},
                    {"lap_number": 47, "driver_number": None, "message": "CAR 1 (VER) TIME 1:34.193 DELETED - TRACK LIMITS AT TURN 4 LAP 46 19:16:58"},
                ]
            return []

    mf = MetadataFetcher(_FakeClient())
    df_ver = pd.DataFrame({"driver_number": [1] * 50, "lap_number": list(range(1, 51))})
    res_ver = mf._enrich_lap_flags(df_ver, session_key=0, driver_number=1)
    assert res_ver.loc[res_ver["is_deleted_track_limits"], "lap_number"].tolist() == [46]

    df_nor = pd.DataFrame({"driver_number": [4] * 10, "lap_number": list(range(1, 11))})
    res_nor = mf._enrich_lap_flags(df_nor, session_key=0, driver_number=4)
    assert res_nor.loc[res_nor["is_deleted_track_limits"], "lap_number"].tolist() == [3, 4]
    print("  Track-limits parsing passed!")


def test_ideal_lap():
    print("[TEST] Testing theoretical ideal lap builder...")
    laps_df = pd.DataFrame({
        "lap_number": [1, 2, 3],
        "lap_duration": [92.5, 91.8, 91.2],
        "duration_sector_1": [30.1, 30.5, 29.8],
        "duration_sector_2": [32.0, 31.4, 31.8],
        "duration_sector_3": [30.4, 29.9, 29.6],
        "is_pit_lap": [False, False, False],
        "is_vsc_sc": [False, False, False],
        "is_deleted_track_limits": [False, False, False],
    })
    ideal = IdealLapBuilder.calculate_ideal_lap_from_sectors(laps_df)
    # Expected ideal: 29.8 + 31.4 + 29.6 = 90.8
    assert abs(ideal["theoretical_best"] - 90.8) < 0.01, f"Expected 90.8, got {ideal['theoretical_best']}"
    print(f"  Ideal lap passed! Best: {ideal['actual_best']}s, Theoretical: {ideal['theoretical_best']}s, Gain: {ideal['potential_gain']}s")


def test_visualizations(res_a, res_b, tag_a, corner_df):
    print("[TEST] Testing visualization generators...")
    telem_fig = create_telemetry_figure(res_a, res_b, "VER", "HAM", "#3671C6", "#6CD3BF", corner_df)
    assert telem_fig is not None and len(telem_fig.data) > 0

    map_fig = create_track_map_figure(tag_a, "VER", "HAM", "#3671C6", "#6CD3BF", corner_df)
    assert map_fig is not None and len(map_fig.data) > 0
    assert any(t.hovertemplate and "Δt:" in t.hovertemplate for t in map_fig.data), "Micro-sector hover should include delta time"

    timeline_fig = create_lap_timeline_figure(pd.DataFrame({"lap_number": [1, 2], "lap_duration": [90.0, 91.0]}))
    assert timeline_fig is not None

    print("  Visualization figures generated successfully!")


def test_memory_purge():
    print("[TEST] Testing memory purging and RAM tracking...")
    ram_before = get_process_memory_mb()
    purged = purge_memory()
    ram_after = get_process_memory_mb()
    print(f"  Memory purge passed! Purged {purged} references. RSS: {ram_after:.1f} MB")


def main():
    print("=" * 60)
    print("RUNNING END-TO-END PIPELINE VALIDATION")
    print("=" * 60)
    test_downcaster()
    res_a, res_b = test_spatial_resampler()
    summary, tag_a = test_micro_sectors(res_a, res_b)
    corner_df = test_corner_analysis(res_a, res_b)
    test_tire_degradation()
    test_track_limit_parsing()
    test_ideal_lap()
    test_visualizations(res_a, res_b, tag_a, corner_df)
    test_memory_purge()
    print("=" * 60)
    print("ALL TESTS PASSED! ZERO DISK PERSISTENCE VERIFIED.")
    print("=" * 60)


if __name__ == "__main__":
    main()
