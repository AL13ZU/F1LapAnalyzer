"""
Micro-sector (mini-sector) calculation engine.
Divides circuit into micro-sectors and evaluates driver dominance, time deltas, and speed deficits.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from security.data_downcaster import downcast_dataframe


class MicroSectorEngine:
    """
    Computes mini-sector timing splits, speed deficits, and track dominance
    for Driver A vs Driver B.
    """

    def __init__(self, num_micro_sectors: int = 25):
        self.num_micro_sectors = num_micro_sectors

    def compute_micro_sectors(
        self,
        df_a: pd.DataFrame,
        df_b: pd.DataFrame,
        driver_a_code: str = "A",
        driver_b_code: str = "B"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Calculates micro-sector boundaries, time spent per sector, and dominance.

        Returns:
            summary_df: Per-micro-sector metrics table (sector_id, d_start, d_end, time_a, time_b, delta_t, speed_a, speed_b, winner)
            df_a_tagged: df_a with 'micro_sector' and 'dominant_driver' columns
            df_b_tagged: df_b with 'micro_sector' and 'dominant_driver' columns
        """
        if df_a.empty or df_b.empty or "distance" not in df_a.columns:
            return pd.DataFrame(), df_a, df_b

        total_distance = min(df_a["distance"].max(), df_b["distance"].max())
        sector_boundaries = np.linspace(0.0, total_distance, self.num_micro_sectors + 1)

        summary_rows: List[Dict] = []
        df_a_out = df_a.copy()
        df_b_out = df_b.copy()

        df_a_out["micro_sector"] = 0
        df_a_out["dominant_driver"] = "TIE"
        df_a_out["micro_sector_delta_t"] = 0.0
        df_b_out["micro_sector"] = 0
        df_b_out["dominant_driver"] = "TIE"
        df_b_out["micro_sector_delta_t"] = 0.0

        for i in range(self.num_micro_sectors):
            d_start = sector_boundaries[i]
            d_end = sector_boundaries[i + 1]

            mask_a = (df_a_out["distance"] >= d_start) & (df_a_out["distance"] <= d_end)
            mask_b = (df_b_out["distance"] >= d_start) & (df_b_out["distance"] <= d_end)

            df_a_sec = df_a_out.loc[mask_a]
            df_b_sec = df_b_out.loc[mask_b]

            if df_a_sec.empty or df_b_sec.empty:
                continue

            # Time duration across this micro-sector
            t_a_duration = float(df_a_sec["time_s"].iloc[-1] - df_a_sec["time_s"].iloc[0])
            t_b_duration = float(df_b_sec["time_s"].iloc[-1] - df_b_sec["time_s"].iloc[0])
            delta_t = t_b_duration - t_a_duration  # >0 means A was faster (took less time)

            speed_a_mean = float(df_a_sec["speed"].mean())
            speed_b_mean = float(df_b_sec["speed"].mean())
            delta_v = speed_a_mean - speed_b_mean

            if delta_t > 0.005:
                winner = driver_a_code
            elif delta_t < -0.005:
                winner = driver_b_code
            else:
                winner = "TIE"

            df_a_out.loc[mask_a, "micro_sector"] = i + 1
            df_a_out.loc[mask_a, "dominant_driver"] = winner
            df_a_out.loc[mask_a, "micro_sector_delta_t"] = round(delta_t, 3)
            df_b_out.loc[mask_b, "micro_sector"] = i + 1
            df_b_out.loc[mask_b, "dominant_driver"] = winner
            df_b_out.loc[mask_b, "micro_sector_delta_t"] = round(delta_t, 3)

            summary_rows.append({
                "micro_sector": i + 1,
                "d_start_m": round(d_start, 1),
                "d_end_m": round(d_end, 1),
                "time_a_s": round(t_a_duration, 3),
                "time_b_s": round(t_b_duration, 3),
                "delta_t_s": round(delta_t, 3),
                "speed_a_kmh": round(speed_a_mean, 1),
                "speed_b_kmh": round(speed_b_mean, 1),
                "delta_v_kmh": round(delta_v, 1),
                "winner": winner
            })

        summary_df = pd.DataFrame(summary_rows)
        summary_df, _ = downcast_dataframe(summary_df)
        return summary_df, df_a_out, df_b_out
