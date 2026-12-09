"""
Theoretical ideal lap builder module.
Calculates the theoretical best lap by aggregating best sector and micro-sector split times.
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np


class IdealLapBuilder:
    """
    Constructs a theoretical ideal lap by summing a driver's best sector
    and mini-sector splits across all valid laps in a session.
    """

    @staticmethod
    def calculate_ideal_lap_from_sectors(df_laps: pd.DataFrame) -> Dict:
        """
        Calculates theoretical best lap using duration_sector_1, 2, and 3.

        Returns:
            Dict containing best_s1, best_s2, best_s3, theoretical_best, actual_best, potential_gain
        """
        if df_laps.empty:
            return {
                "theoretical_best": None,
                "actual_best": None,
                "potential_gain": None,
                "best_s1": None,
                "best_s2": None,
                "best_s3": None,
            }

        valid = df_laps.copy()
        if "is_pit_lap" in valid.columns:
            valid = valid[~valid["is_pit_lap"].astype(bool)]
        if "is_vsc_sc" in valid.columns:
            valid = valid[~valid["is_vsc_sc"].astype(bool)]
        if "is_deleted_track_limits" in valid.columns:
            valid = valid[~valid["is_deleted_track_limits"].astype(bool)]

        valid = valid[valid.get("lap_duration", pd.Series(dtype=float)) > 0]
        if valid.empty:
            valid = df_laps[df_laps.get("lap_duration", pd.Series(dtype=float)) > 0]

        if valid.empty:
            return {
                "theoretical_best": None,
                "actual_best": None,
                "potential_gain": None,
                "best_s1": None,
                "best_s2": None,
                "best_s3": None,
            }

        s1_series = pd.to_numeric(valid.get("duration_sector_1"), errors="coerce").dropna()
        s2_series = pd.to_numeric(valid.get("duration_sector_2"), errors="coerce").dropna()
        s3_series = pd.to_numeric(valid.get("duration_sector_3"), errors="coerce").dropna()
        lap_dur_series = pd.to_numeric(valid.get("lap_duration"), errors="coerce").dropna()

        best_s1 = float(s1_series.min()) if not s1_series.empty else None
        best_s2 = float(s2_series.min()) if not s2_series.empty else None
        best_s3 = float(s3_series.min()) if not s3_series.empty else None
        actual_best = float(lap_dur_series.min()) if not lap_dur_series.empty else None

        if best_s1 is not None and best_s2 is not None and best_s3 is not None:
            theoretical_best = round(best_s1 + best_s2 + best_s3, 3)
            gain = round(actual_best - theoretical_best, 3) if actual_best is not None else 0.0
        else:
            theoretical_best = actual_best
            gain = 0.0

        return {
            "theoretical_best": theoretical_best,
            "actual_best": round(actual_best, 3) if actual_best else None,
            "potential_gain": max(0.0, gain) if gain is not None else 0.0,
            "best_s1": round(best_s1, 3) if best_s1 else None,
            "best_s2": round(best_s2, 3) if best_s2 else None,
            "best_s3": round(best_s3, 3) if best_s3 else None,
        }

    @staticmethod
    def calculate_ideal_lap_from_micro_sectors(micro_sector_dfs: List[pd.DataFrame]) -> Dict:
        """
        Calculates theoretical best lap across multiple analyzed micro-sector telemetry laps.
        Summing min(time_s) for each micro-sector.
        """
        if not micro_sector_dfs:
            return {"theoretical_best": None, "sectors": []}

        # Combine micro-sector results
        combined = pd.concat(micro_sector_dfs, ignore_index=True)
        if "micro_sector" not in combined.columns or "time_a_s" not in combined.columns:
            return {"theoretical_best": None, "sectors": []}

        best_splits = combined.groupby("micro_sector")["time_a_s"].min().reset_index()
        ideal_time = float(best_splits["time_a_s"].sum())

        return {
            "theoretical_best": round(ideal_time, 3),
            "micro_sectors_count": len(best_splits),
            "best_splits": best_splits.to_dict(orient="records"),
        }
