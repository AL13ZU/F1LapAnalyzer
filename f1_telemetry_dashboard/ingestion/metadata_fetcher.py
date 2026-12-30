"""
Metadata fetcher for OpenF1 sessions, drivers, laps, stints, pit stops, and race control.
Includes automatic lap flagging (pit lap, VSC/SC, deleted track limits) and memory downcasting.
"""

import re
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from ingestion.openf1_client import OpenF1Client
from security.data_downcaster import downcast_dataframe


class MetadataFetcher:
    """Fetches lightweight session metadata and flags laps without disk persistence."""

    def __init__(self, client: Optional[OpenF1Client] = None):
        self.client = client or OpenF1Client()

    def get_years(self) -> List[int]:
        """Returns sorted list of recent F1 seasons available in OpenF1."""
        return [2024, 2023]

    def get_sessions(self, year: int, session_type: Optional[str] = None) -> pd.DataFrame:
        """
        Fetches sessions for a given year.
        Columns: session_key, session_name, session_type, circuit_short_name, country_name, date_start, year
        """
        params = {"year": year}
        if session_type:
            params["session_type"] = session_type

        data = self.client.get("sessions", params=params)
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        keep_cols = [
            col for col in [
                "session_key", "session_name", "session_type", "circuit_short_name",
                "country_name", "location", "date_start", "date_end", "year"
            ] if col in df.columns
        ]
        df = df[keep_cols].copy()
        if "date_start" in df.columns:
            df["date_start"] = pd.to_datetime(df["date_start"], errors="coerce")
            df = df.sort_values(by="date_start", ascending=True).reset_index(drop=True)

        df, _ = downcast_dataframe(df)
        return df

    def get_drivers(self, session_key: int) -> pd.DataFrame:
        """
        Fetches drivers competing in the given session.
        Columns: driver_number, broadcast_name, full_name, name_acronym, team_name, team_colour
        """
        data = self.client.get("drivers", params={"session_key": session_key})
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        # Standardize team colours (OpenF1 sometimes omits '#')
        if "team_colour" in df.columns:
            df["team_colour"] = df["team_colour"].fillna("888888").astype(str).apply(
                lambda c: f"#{c}" if not c.startswith("#") and len(c) == 6 else ("#888888" if not c.startswith("#") else c)
            )

        # De-duplicate by driver_number
        if "driver_number" in df.columns:
            df = df.drop_duplicates(subset=["driver_number"]).reset_index(drop=True)

        df, _ = downcast_dataframe(df)
        return df

    def get_stints(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """Fetches tire stints for the session."""
        params = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number

        data = self.client.get("stints", params=params)
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        df, _ = downcast_dataframe(df)
        return df

    def get_pit_stops(self, session_key: int, driver_number: Optional[int] = None) -> pd.DataFrame:
        """Fetches pit stop records."""
        params = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number

        data = self.client.get("pit", params=params)
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        df, _ = downcast_dataframe(df)
        return df

    def get_race_control(self, session_key: int) -> pd.DataFrame:
        """Fetches race control messages (flags, safety cars, track limit deletions)."""
        data = self.client.get("race_control", params={"session_key": session_key})
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df, _ = downcast_dataframe(df)
        return df

    def get_laps(
        self,
        session_key: int,
        driver_number: Optional[int] = None,
        enrich_flags: bool = True
    ) -> pd.DataFrame:
        """
        Fetches laps and optionally cross-references them with pit stops and
        race control events to add boolean flags:
        - is_pit_lap: Lap contains pit in/out or pit stop
        - is_vsc_sc: Lap took place during SC or VSC
        - is_deleted_track_limits: Lap was deleted for track limits violation
        """
        params = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number

        data = self.client.get("laps", params=params)
        if not data:
            return pd.DataFrame()

        df = pd.DataFrame(data)
        if "lap_duration" in df.columns:
            df["lap_duration"] = pd.to_numeric(df["lap_duration"], errors="coerce")
        if "lap_number" in df.columns:
            df["lap_number"] = pd.to_numeric(df["lap_number"], errors="coerce")

        if enrich_flags and not df.empty:
            df = self._enrich_lap_flags(df, session_key, driver_number)

        df, _ = downcast_dataframe(df)
        return df

    def _enrich_lap_flags(
        self,
        df_laps: pd.DataFrame,
        session_key: int,
        driver_number: Optional[int] = None
    ) -> pd.DataFrame:
        """Adds is_pit_lap, is_vsc_sc, and is_deleted_track_limits boolean flags."""
        df_laps["is_pit_lap"] = False
        df_laps["is_vsc_sc"] = False
        df_laps["is_deleted_track_limits"] = False

        # Mark pit laps from is_pit_out_lap
        if "is_pit_out_lap" in df_laps.columns:
            df_laps["is_pit_lap"] = df_laps["is_pit_out_lap"].fillna(False).astype(bool)

        # Cross-reference pit stops
        pit_df = self.get_pit_stops(session_key, driver_number)
        if not pit_df.empty and "lap_number" in pit_df.columns:
            pit_laps = set(pit_df["lap_number"].dropna().astype(int))
            df_laps.loc[df_laps["lap_number"].isin(pit_laps), "is_pit_lap"] = True

        # Cross-reference race control
        rc_df = self.get_race_control(session_key)
        if not rc_df.empty and "message" in rc_df.columns:
            # Detect Track limits deletions (OpenF1 leaves driver_number null and lap_number as broadcast lap)
            track_limit_msgs = rc_df[
                rc_df["message"].str.contains("TRACK LIMITS", case=False, na=False) &
                rc_df["message"].str.contains("DELETED", case=False, na=False)
            ]
            last_deleted_lap_by_driver: Dict[int, int] = {}
            for _, row in track_limit_msgs.iterrows():
                msg = str(row.get("message", ""))
                r_driver = row.get("driver_number")
                if pd.isna(r_driver):
                    car_match = re.search(r"\bCAR\s+(\d+)\b", msg, flags=re.IGNORECASE)
                    r_driver = int(car_match.group(1)) if car_match else None
                else:
                    r_driver = int(r_driver)

                lap_match = re.search(r"\bLAP\s+(\d+)\b", msg, flags=re.IGNORECASE)
                if lap_match:
                    r_lap = int(lap_match.group(1))
                elif "NEXT LAP" in msg.upper() and r_driver in last_deleted_lap_by_driver:
                    r_lap = last_deleted_lap_by_driver[r_driver] + 1
                else:
                    raw_lap = row.get("lap_number")
                    r_lap = int(raw_lap) if pd.notna(raw_lap) and "NEXT LAP" not in msg.upper() else None

                if r_driver is not None and r_lap is not None:
                    last_deleted_lap_by_driver[r_driver] = r_lap
                    cond = df_laps["lap_number"] == r_lap
                    if "driver_number" in df_laps.columns:
                        cond = cond & (df_laps["driver_number"] == r_driver)
                    elif driver_number is not None and r_driver != int(driver_number):
                        continue
                    df_laps.loc[cond, "is_deleted_track_limits"] = True

            # Detect Safety Car / VSC laps
            sc_msgs = rc_df[
                rc_df["message"].str.contains("SAFETY CAR|VSC", case=False, na=False) |
                rc_df.get("category", pd.Series(dtype=str)).str.contains("SafetyCar|VSC", case=False, na=False)
            ]
            sc_laps = set(sc_msgs["lap_number"].dropna().astype(int))
            if sc_laps:
                df_laps.loc[df_laps["lap_number"].isin(sc_laps), "is_vsc_sc"] = True

        return df_laps
