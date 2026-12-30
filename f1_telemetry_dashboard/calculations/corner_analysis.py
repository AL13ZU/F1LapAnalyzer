"""
Automated corner detection and telemetry breakdown.
Detects turns from speed minima and extracts braking points, apex speeds, throttle pick-ups, and trail-braking.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from security.data_downcaster import downcast_dataframe


class CornerAnalyzer:
    """
    Automated algorithm to detect corners and extract race engineering metrics:
    - Braking point (distance where brake > 0)
    - Apex minimum speed (v_min)
    - Throttle pick-up point (distance where throttle > 10%)
    - Trail-braking overlap & style indicator
    """

    def __init__(
        self,
        min_corner_distance_m: float = 120.0,
        speed_prominence_kmh: float = 12.0,
        max_apex_speed_kmh: float = 290.0,
        brake_threshold_pct: float = 5.0,
        throttle_threshold_pct: float = 10.0,
    ):
        self.min_corner_distance_m = min_corner_distance_m
        self.speed_prominence_kmh = speed_prominence_kmh
        self.max_apex_speed_kmh = max_apex_speed_kmh
        self.brake_threshold_pct = brake_threshold_pct
        self.throttle_threshold_pct = throttle_threshold_pct

    def detect_corner_apexes(self, df: pd.DataFrame) -> List[int]:
        """Finds indices of local minimum speed points (corner apexes)."""
        if df.empty or "speed" not in df.columns or "distance" not in df.columns:
            return []

        speed = df["speed"].values
        dist = df["distance"].values

        # Estimate step distance
        step = np.median(np.diff(dist)) if len(dist) > 1 else 1.0
        min_samples = max(int(self.min_corner_distance_m / max(step, 1.0)), 5)

        # Invert speed to find valleys as peaks
        inv_speed = -speed
        peaks, properties = find_peaks(
            inv_speed,
            distance=min_samples,
            prominence=self.speed_prominence_kmh,
        )

        # Filter out high-speed kinks above max_apex_speed_kmh
        valid_apexes = [p for p in peaks if speed[p] <= self.max_apex_speed_kmh]
        return valid_apexes

    def analyze_driver_corner(self, df: pd.DataFrame, apex_idx: int) -> Dict:
        """Extracts braking, apex, throttle pick-up, and trail-braking for a single corner."""
        dist = df["distance"].values
        speed = df["speed"].values
        throttle = df["throttle"].values if "throttle" in df.columns else np.zeros_like(speed)
        brake = df["brake"].values if "brake" in df.columns else np.zeros_like(speed)

        d_apex = float(dist[apex_idx])
        v_apex = float(speed[apex_idx])

        # Step size
        step = float(dist[1] - dist[0]) if len(dist) > 1 else 1.0
        lookback_samples = int(350.0 / max(step, 1.0))
        lookforward_samples = int(250.0 / max(step, 1.0))

        start_idx = max(0, apex_idx - lookback_samples)
        end_idx = min(len(dist) - 1, apex_idx + lookforward_samples)

        # 1. Braking Point: first brake application > threshold in the approach to apex
        braking_point_m = np.nan
        for idx in range(apex_idx, start_idx - 1, -1):
            if brake[idx] >= self.brake_threshold_pct:
                # Find start of this braking zone
                b_start = idx
                while b_start > start_idx and brake[b_start - 1] >= self.brake_threshold_pct:
                    b_start -= 1
                braking_point_m = float(dist[b_start])
                break

        # Fallback if binary brake not present: look at deceleration start
        if np.isnan(braking_point_m):
            window_speed = speed[start_idx:apex_idx]
            if len(window_speed) > 3:
                max_speed_idx = start_idx + int(np.argmax(window_speed))
                braking_point_m = float(dist[max_speed_idx])

        # 2. Throttle Pick-up Point: first throttle application > 10% after apex
        throttle_point_m = np.nan
        for idx in range(apex_idx, end_idx):
            if throttle[idx] >= self.throttle_threshold_pct:
                throttle_point_m = float(dist[idx])
                break

        # 3. Trail-Braking & Style Indicator:
        # Distance where brake > 0 and throttle > 0 concurrently, or brake extending past turn-in
        overlap_dist_m = 0.0
        for idx in range(start_idx, end_idx):
            if brake[idx] > self.brake_threshold_pct and throttle[idx] > self.throttle_threshold_pct:
                overlap_dist_m += step

        # Trail-braking into apex: braking inside 50m of apex
        trail_into_apex_m = 0.0
        near_apex_start = max(start_idx, apex_idx - int(60.0 / max(step, 1.0)))
        for idx in range(near_apex_start, apex_idx + 1):
            if brake[idx] > self.brake_threshold_pct:
                trail_into_apex_m += step

        return {
            "apex_distance_m": round(d_apex, 1),
            "apex_speed_kmh": round(v_apex, 2),
            "braking_point_m": round(braking_point_m, 1) if not np.isnan(braking_point_m) else None,
            "throttle_pickup_m": round(throttle_point_m, 1) if not np.isnan(throttle_point_m) else None,
            "trail_braking_m": round(trail_into_apex_m, 1),
            "pedal_overlap_m": round(overlap_dist_m, 1),
        }

    def compare_corners(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        driver_a_code: str = "A",
        driver_b_code: str = "B"
    ) -> pd.DataFrame:
        """
        Detects corners and compiles side-by-side comparison table between Driver A and B.
        """
        if df_a.empty or "speed" not in df_a.columns:
            return pd.DataFrame()

        # Detect apexes from Driver A (reference)
        apexes = self.detect_corner_apexes(df_a)
        if not apexes:
            return pd.DataFrame()

        rows: List[Dict] = []
        for i, apex_idx in enumerate(apexes):
            turn_num = f"T{i + 1}"
            a_metrics = self.analyze_driver_corner(df_a, apex_idx)

            # Find matching apex index in B near the same distance
            d_target = a_metrics["apex_distance_m"]
            b_metrics = None
            if not df_b.empty and "distance" in df_b.columns:
                b_dist = df_b["distance"].values
                # Local minimum in B within +/- 40m (independent of grid spacing)
                b_window = np.flatnonzero(np.abs(b_dist - d_target) <= 40.0)
                if b_window.size > 0:
                    b_apex_idx = int(b_window[np.argmin(df_b["speed"].values[b_window])])
                else:
                    b_apex_idx = int(np.argmin(np.abs(b_dist - d_target)))
                b_metrics = self.analyze_driver_corner(df_b, b_apex_idx)

            row = {
                "Turn": turn_num,
                "Distance (m)": d_target,
                f"{driver_a_code} Brake (m)": a_metrics["braking_point_m"],
                f"{driver_b_code} Brake (m)": b_metrics["braking_point_m"] if b_metrics else None,
                "Brake Delta (m)": round(a_metrics["braking_point_m"] - b_metrics["braking_point_m"], 1)
                if (b_metrics and a_metrics["braking_point_m"] and b_metrics["braking_point_m"]) else None,
                f"{driver_a_code} Apex (km/h)": a_metrics["apex_speed_kmh"],
                f"{driver_b_code} Apex (km/h)": b_metrics["apex_speed_kmh"] if b_metrics else None,
                "Apex Delta (km/h)": round(a_metrics["apex_speed_kmh"] - b_metrics["apex_speed_kmh"], 2)
                if b_metrics else None,
                f"{driver_a_code} Throttle (m)": a_metrics["throttle_pickup_m"],
                f"{driver_b_code} Throttle (m)": b_metrics["throttle_pickup_m"] if b_metrics else None,
                f"{driver_a_code} Trail (m)": a_metrics["trail_braking_m"],
                f"{driver_b_code} Trail (m)": b_metrics["trail_braking_m"] if b_metrics else None,
            }
            rows.append(row)

        comp_df = pd.DataFrame(rows)
        comp_df, _ = downcast_dataframe(comp_df)
        return comp_df
