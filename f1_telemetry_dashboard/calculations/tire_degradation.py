"""
Tire degradation calculation module.
Filters valid race laps, applies fuel mass burn correction, and fits linear regression models.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import linregress

from security.data_downcaster import downcast_dataframe

#CHANGE THIS

fuel_effect_per_lap = 0.050

class TireDegradationModel:
    """
    Filters laps and calculates compound degradation slopes (sec/lap).
    Formula:
      Fuel-corrected lap time: t_corrected = t_lap + 0.050 * (lap_number - 1)
      Degradation model: t_corrected = a * TireAge + b
    """

    def __init__(self, fuel_effect_per_lap_s: float = fuel_effect_per_lap, outlier_cutoff_pct: float = 1.07):
        self.fuel_effect_per_lap_s = fuel_effect_per_lap_s
        self.outlier_cutoff_pct = outlier_cutoff_pct

    def filter_valid_pace_laps(self, df_laps: pd.DataFrame) -> pd.DataFrame:
        """Filters out Lap 1, pit laps, SC/VSC laps, deleted laps, and pace outliers."""
        if df_laps.empty or "lap_duration" not in df_laps.columns:
            return pd.DataFrame()

        df = df_laps.copy()
        df = df.dropna(subset=["lap_duration", "lap_number"])
        df = df[(df["lap_duration"] > 0) & (df["lap_number"] > 1)].reset_index(drop=True)

        # Exclude pit laps
        if "is_pit_lap" in df.columns:
            df = df[~df["is_pit_lap"].astype(bool)]

        # Exclude SC / VSC laps
        if "is_vsc_sc" in df.columns:
            df = df[~df["is_vsc_sc"].astype(bool)]

        # Exclude track limit deletions
        if "is_deleted_track_limits" in df.columns:
            df = df[~df["is_deleted_track_limits"].astype(bool)]

        if df.empty:
            return pd.DataFrame()

        # Outlier filtering based on median lap time
        med_lap = df["lap_duration"].median()
        upper_limit = med_lap * self.outlier_cutoff_pct
        lower_limit = med_lap * 0.85
        df = df[(df["lap_duration"] <= upper_limit) & (df["lap_duration"] >= lower_limit)].reset_index(drop=True)

        return df

    def match_stints(self, df_laps: pd.DataFrame, df_stints: pd.DataFrame) -> pd.DataFrame:
        """Enriches laps with tire compound and tire age from stint records."""
        if df_laps.empty:
            return df_laps

        df = df_laps.copy()
        df["stint_number"] = 1
        df["compound"] = "UNKNOWN"
        df["tyre_age"] = df["lap_number"]

        if df_stints.empty or "lap_start" not in df_stints.columns:
            return df

        for idx, (_, stint) in enumerate(df_stints.iterrows(), start=1):
            stint_num = stint.get("stint_number", idx)
            stint_num = int(stint_num) if pd.notna(stint_num) else idx
            l_start = stint.get("lap_start", 1)
            l_end = stint.get("lap_end", 999)
            compound = str(stint.get("compound", "UNKNOWN")).upper()
            age_at_start = stint.get("tyre_age_at_start", 0)
            if pd.isna(age_at_start):
                age_at_start = 0

            mask = (df["lap_number"] >= l_start) & (df["lap_number"] <= l_end)
            df.loc[mask, "stint_number"] = stint_num
            df.loc[mask, "compound"] = compound
            df.loc[mask, "tyre_age"] = (df.loc[mask, "lap_number"] - l_start + age_at_start + 1)

        return df

    def fit_degradation(
        self,
        df_laps: pd.DataFrame,
        df_stints: Optional[pd.DataFrame] = None
    ) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
        """
        Calculates fuel-corrected lap times and fits linear regression per stint.

        Returns:
            processed_df: DataFrame with lap_duration_fuel_corrected, tyre_age, stint_number, and stint_label
            fits: Dictionary mapping stint label to fit statistics:
                  {stint_label: {'stint_number': n, 'compound': c, 'slope_sec_lap': a, 'intercept': b, 'r_squared': r2, 'laps_count': k}}
        """
        valid_laps = self.filter_valid_pace_laps(df_laps)
        if valid_laps.empty:
            return pd.DataFrame(), {}

        if df_stints is not None and not df_stints.empty:
            valid_laps = self.match_stints(valid_laps, df_stints)
        else:
            if "stint_number" not in valid_laps.columns:
                valid_laps["stint_number"] = 1
            if "compound" not in valid_laps.columns:
                valid_laps["compound"] = "UNKNOWN"
            if "tyre_age" not in valid_laps.columns:
                valid_laps["tyre_age"] = valid_laps["lap_number"]

        # Apply fuel mass burn correction (+0.050s per elapsed lap)
        min_lap = valid_laps["lap_number"].min()
        valid_laps["fuel_correction_s"] = (valid_laps["lap_number"] - min_lap) * self.fuel_effect_per_lap_s
        valid_laps["lap_duration_fuel_corrected"] = valid_laps["lap_duration"] + valid_laps["fuel_correction_s"]

        fits: Dict[str, Dict] = {}
        valid_laps["stint_label"] = ""

        for (stint_num, comp), comp_df in valid_laps.groupby(["stint_number", "compound"], sort=True, observed=True):
            stint_int = int(stint_num) if pd.notna(stint_num) else 1
            comp_str = str(comp).upper()
            stint_label = f"Stint {stint_int} {comp_str}"
            valid_laps.loc[comp_df.index, "stint_label"] = stint_label
            if len(comp_df) >= 3:
                x = comp_df["tyre_age"].values.astype(float)
                y = comp_df["lap_duration_fuel_corrected"].values.astype(float)
                res = linregress(x, y)
                fits[stint_label] = {
                    "stint_number": stint_int,
                    "compound": comp_str,
                    "slope_sec_lap": round(float(res.slope), 4),
                    "intercept": round(float(res.intercept), 3),
                    "r_squared": round(float(res.rvalue ** 2), 3),
                    "p_value": round(float(res.pvalue), 4),
                    "laps_count": int(len(comp_df)),
                }

        valid_laps, _ = downcast_dataframe(valid_laps)
        return valid_laps, fits
