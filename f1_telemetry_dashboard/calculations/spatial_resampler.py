"""
Spatial distance resampling and cubic spline interpolation module.
Interpolates telemetry from raw ~3.7 Hz time-series onto a uniform spatial distance grid (5m steps).
"""

from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, interp1d

from security.data_downcaster import downcast_dataframe


class SpatialResampler:
    """
    Fits cubic splines along track distance and samples telemetry onto a uniform
    spatial grid, ensuring identical index alignment between Driver A and Driver B.
    """

    def __init__(self, step_meters: float = 5.0):
        self.step_meters = step_meters

    def _prepare_monotonic_distance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensures distance is strictly increasing so spline interpolation is stable."""
        df = df.copy()
        if "distance" not in df.columns or df["distance"].empty:
            return pd.DataFrame()

        # Remove negative or NaN distances
        df = df.dropna(subset=["distance"])
        df = df[df["distance"] >= 0].sort_values("distance").reset_index(drop=True)

        # Drop duplicate distances
        df = df.drop_duplicates(subset=["distance"], keep="first").reset_index(drop=True)

        if len(df) < 4:
            return pd.DataFrame()

        # Force strict monotonicity with small epsilon if needed
        dist = df["distance"].values
        diffs = np.diff(dist)
        if np.any(diffs <= 0):
            # enforce strictly increasing
            for i in range(1, len(dist)):
                if dist[i] <= dist[i - 1]:
                    dist[i] = dist[i - 1] + 1e-4
            df["distance"] = dist

        return df

    def resample_lap(
        self,
        df_telemetry: pd.DataFrame,
        grid_distance: Optional[np.ndarray] = None,
        max_distance: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Resamples a single driver's lap telemetry onto a uniform 5-meter grid.

        If grid_distance is provided, uses that exact array.
        Otherwise creates np.arange(0, max_distance, step_meters).
        """
        df_clean = self._prepare_monotonic_distance(df_telemetry)
        if df_clean.empty:
            return pd.DataFrame()

        dist_raw = df_clean["distance"].values
        total_len = max_distance if max_distance is not None else float(dist_raw[-1])

        if grid_distance is None:
            grid_distance = np.arange(0.0, total_len, self.step_meters)

        resampled: Dict[str, np.ndarray] = {"distance": grid_distance}

        # Continuous channels: fit CubicSpline
        continuous_cols = ["speed", "time_s", "x", "y"]
        for col in continuous_cols:
            if col in df_clean.columns:
                try:
                    cs = CubicSpline(dist_raw, df_clean[col].values, bc_type="natural", extrapolate=True)
                    val = cs(grid_distance)
                    if col == "speed":
                        val = np.clip(val, 0.0, 380.0)
                    elif col == "time_s":
                        val = np.maximum.accumulate(val)
                    resampled[col] = val
                except Exception:
                    f = interp1d(dist_raw, df_clean[col].values, kind="linear", fill_value="extrapolate")
                    resampled[col] = f(grid_distance)

        # Step / bounded channels: throttle, brake
        for col in ["throttle", "brake"]:
            if col in df_clean.columns:
                try:
                    f = interp1d(dist_raw, df_clean[col].values, kind="linear", fill_value="extrapolate")
                    val = np.clip(f(grid_distance), 0.0, 100.0)
                    resampled[col] = val
                except Exception:
                    resampled[col] = np.zeros_like(grid_distance)

        # Discrete channel: n_gear
        if "n_gear" in df_clean.columns:
            try:
                f_gear = interp1d(dist_raw, df_clean["n_gear"].values, kind="nearest", fill_value="extrapolate")
                resampled["n_gear"] = np.clip(np.round(f_gear(grid_distance)), 1, 8).astype(int)
            except Exception:
                resampled["n_gear"] = np.ones_like(grid_distance, dtype=int)

        # DRS channel if present
        if "drs" in df_clean.columns:
            try:
                f_drs = interp1d(dist_raw, df_clean["drs"].values, kind="nearest", fill_value="extrapolate")
                resampled["drs"] = np.round(f_drs(grid_distance)).astype(int)
            except Exception:
                pass

        df_resampled = pd.DataFrame(resampled)
        df_resampled, _ = downcast_dataframe(df_resampled)
        return df_resampled

    def align_pair(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Aligns Driver A and Driver B telemetry onto an identical spatial distance grid.
        Calculates time_delta (t_B - t_A) and speed_delta (v_A - v_B).
        """
        if df_a.empty or df_b.empty:
            return pd.DataFrame(), pd.DataFrame()

        max_dist_a = df_a["distance"].max() if "distance" in df_a.columns else 0.0
        max_dist_b = df_b["distance"].max() if "distance" in df_b.columns else 0.0

        # Common lap length
        common_len = min(max_dist_a, max_dist_b)
        if common_len <= 10.0:
            return pd.DataFrame(), pd.DataFrame()

        grid_dist = np.arange(0.0, common_len, self.step_meters)

        res_a = self.resample_lap(df_a, grid_distance=grid_dist)
        res_b = self.resample_lap(df_b, grid_distance=grid_dist)

        if res_a.empty or res_b.empty:
            return res_a, res_b

        # Time Delta: Δt = t_B - t_A (Positive = Driver A is faster / ahead in time)
        # Speed Delta: Δv = v_A - v_B (Positive = Driver A has higher speed)
        res_a["time_delta"] = res_b["time_s"] - res_a["time_s"]
        res_b["time_delta"] = -(res_b["time_s"] - res_a["time_s"])

        res_a["speed_delta"] = res_a["speed"] - res_b["speed"]
        res_b["speed_delta"] = res_b["speed"] - res_a["speed"]

        return res_a, res_b
