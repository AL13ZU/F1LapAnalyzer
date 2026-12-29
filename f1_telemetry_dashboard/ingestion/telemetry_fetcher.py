"""
Selective telemetry fetcher for car_data and location streams.
Merges telemetry and 2D spatial coordinates in-RAM using as-of timestamp alignment.
"""

from datetime import timedelta
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np

from ingestion.openf1_client import OpenF1Client
from security.data_downcaster import downcast_dataframe


class TelemetryFetcher:
    """Fetches and aligns car_data and location endpoints on-demand."""

    def __init__(self, client: Optional[OpenF1Client] = None):
        self.client = client or OpenF1Client()

    def get_lap_telemetry(
        self,
        session_key: int,
        driver_number: int,
        lap_dict: Dict,
        next_lap_dict: Optional[Dict] = None,
    ) -> pd.DataFrame:
        """
        Fetches car_data and location for a specific lap and merges them on timestamp.

        Computes cumulative lap distance (in meters) via numerical integration
        of speed over time.
        """
        date_start_str = lap_dict.get("date_start")
        if date_start_str is None or pd.isna(date_start_str):
            return pd.DataFrame()

        try:
            if isinstance(date_start_str, str):
                t_start = pd.to_datetime(date_start_str, format="ISO8601", utc=True)
            else:
                t_start = pd.to_datetime(date_start_str, utc=True)
            if pd.isna(t_start):
                return pd.DataFrame()
        except Exception:
            return pd.DataFrame()

        # Compute end timestamp safely
        lap_dur = lap_dict.get("lap_duration")
        if lap_dur is not None and not pd.isna(lap_dur) and float(lap_dur) > 0:
            t_end = t_start + timedelta(seconds=float(lap_dur) + 0.5)
        elif next_lap_dict and next_lap_dict.get("date_start") is not None and not pd.isna(next_lap_dict.get("date_start")):
            try:
                nxt = next_lap_dict["date_start"]
                t_end = pd.to_datetime(nxt, format="ISO8601", utc=True) if isinstance(nxt, str) else pd.to_datetime(nxt, utc=True)
                if pd.isna(t_end):
                    t_end = t_start + timedelta(seconds=120)
            except Exception:
                t_end = t_start + timedelta(seconds=120)
        else:
            t_end = t_start + timedelta(seconds=120)

        t_start_iso = t_start.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        t_end_iso = t_end.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

        # 1. Fetch car_data
        car_params = {
            "session_key": session_key,
            "driver_number": driver_number,
            "date>=": t_start_iso,
            "date<=": t_end_iso,
        }
        car_raw = self.client.get("car_data", params=car_params)
        if not car_raw:
            return pd.DataFrame()

        df_car = pd.DataFrame(car_raw)

        # 2. Fetch location
        loc_params = {
            "session_key": session_key,
            "driver_number": driver_number,
            "date>=": t_start_iso,
            "date<=": t_end_iso,
        }
        loc_raw = self.client.get("location", params=loc_params)
        df_loc = pd.DataFrame(loc_raw) if loc_raw else pd.DataFrame()

        # Convert date to UTC datetime and sort consistently for merge_asof
        df_car["date"] = pd.to_datetime(df_car["date"], format="ISO8601", utc=True, errors="coerce")
        df_car = df_car.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

        if not df_loc.empty:
            df_loc["date"] = pd.to_datetime(df_loc["date"], format="ISO8601", utc=True, errors="coerce")
            df_loc = df_loc.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

            # Keep essential location columns
            loc_cols = [c for c in ["date", "x", "y", "z"] if c in df_loc.columns]
            df_loc = df_loc[loc_cols]

            # Merge as-of nearest timestamp
            df_merged = pd.merge_asof(
                df_car,
                df_loc,
                on="date",
                direction="nearest",
                tolerance=pd.Timedelta(seconds=1.0)
            )
        else:
            df_merged = df_car
            df_merged["x"] = 0.0
            df_merged["y"] = 0.0
            df_merged["z"] = 0.0

        # Calculate time elapsed and cumulative distance in meters
        t0 = df_merged["date"].iloc[0]
        df_merged["time_s"] = (df_merged["date"] - t0).dt.total_seconds()

        # Speed is in km/h -> m/s: v_ms = speed / 3.6
        df_merged["speed"] = pd.to_numeric(df_merged.get("speed", 0), errors="coerce").fillna(0.0)
        speed_ms = df_merged["speed"] / 3.6
        dt = df_merged["time_s"].diff().fillna(0.0).clip(lower=0.0, upper=1.0)
        distance_increments = speed_ms * dt
        df_merged["distance"] = distance_increments.cumsum()

        # Ensure numeric channels
        for col in ["throttle", "brake", "rpm", "n_gear", "drs", "x", "y"]:
            if col in df_merged.columns:
                df_merged[col] = pd.to_numeric(df_merged[col], errors="coerce").fillna(0.0)

        df_merged, _ = downcast_dataframe(df_merged)
        return df_merged
