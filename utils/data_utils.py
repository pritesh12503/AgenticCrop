"""
utils/data_utils.py
Data loading, district normalization, and per-agent filtering utilities.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# ── District alias corrections (common name variations) ───────────────────────
DISTRICT_ALIASES = {
    "bengaluru": "bangalore",
    "bengaluru urban": "bangalore",
    "bengaluru rural": "bangalore",
    "bombay": "mumbai",
    "calcutta": "kolkata",
    "madras": "chennai",
    "prayagraj": "allahabad",
    "mysore": "mysuru",
    "tumkur": "tumakuru",
    "bellary": "ballari",
    "bijapur": "vijayapura",
    "gulbarga": "kalaburagi",
    "shimoga": "shivamogga",
    "belgaum": "belagavi",
    "dharwar": "dharwad",
    "raichur": "raichur",
}


def normalize_district(name: str) -> str:
    """Lowercase, strip, and apply alias corrections."""
    name = name.lower().strip()
    return DISTRICT_ALIASES.get(name, name)


def load_agronomic_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["District"] = df["District"].astype(str).apply(normalize_district)
    df["State"] = df["State"].astype(str).str.lower().str.strip()
    return df


def load_yield_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["Dist Name"] = df["Dist Name"].astype(str).apply(normalize_district)
    df["State Name"] = df["State Name"].astype(str).str.lower().str.strip()
    df["Crop"] = df["Crop"].astype(str).str.lower().str.strip()
    return df


def load_price_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["District"] = df["District"].astype(str).apply(normalize_district)
    df["State"] = df["State"].astype(str).str.lower().str.strip()
    df["Commodity"] = df["Commodity"].astype(str).str.strip()
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], dayfirst=True, errors="coerce")
    return df


def filter_agronomic(df: pd.DataFrame, district: str) -> pd.DataFrame:
    """Filter agronomic data by district; fall back to state-level if empty."""
    district = normalize_district(district)
    filtered = df[df["District"] == district]
    if filtered.empty:
        logger.warning(f"No agronomic data for district '{district}'. Using full dataset mean.")
        return df  # fallback: use all data to compute mean profile
    return filtered


def filter_yield(df: pd.DataFrame, district: str) -> pd.DataFrame:
    """Filter yield data by district; fall back to state if empty."""
    district = normalize_district(district)
    filtered = df[df["Dist Name"] == district]
    if filtered.empty:
        logger.warning(f"No yield data for district '{district}'. Using full dataset.")
        return df
    return filtered


def filter_price(df: pd.DataFrame, commodities: list) -> pd.DataFrame:
    """Filter price data for given commodity names."""
    return df[df["Commodity"].isin(commodities)]


def get_district_soil_profile(agro_df: pd.DataFrame, district: str) -> dict:
    """
    Returns mean soil+climate values for a district.
    Used as the feature vector for the agronomic model.
    """
    filtered = filter_agronomic(agro_df, district)
    features = [
        "Nitrogen Value", "Phosphorous value", "Potassium value",
        "pHsoil", "Temperature_C", "Humidity_%", "Rainfall_mm"
    ]
    profile = {}
    for f in features:
        if f in filtered.columns:
            profile[f] = float(filtered[f].mean())
        else:
            profile[f] = 0.0
    return profile


def get_yield_stats(yield_df: pd.DataFrame, district: str, crop: str) -> dict:
    """Returns mean and std of yield for a crop in a district."""
    filtered = filter_yield(yield_df, district)
    crop_data = filtered[filtered["Crop"] == crop.lower()]
    if crop_data.empty:
        # fallback to national average for that crop
        crop_data = yield_df[yield_df["Crop"] == crop.lower()]
    if crop_data.empty:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    return {
        "mean": float(crop_data["Yield_kg_per_ha"].mean()),
        "std":  float(crop_data["Yield_kg_per_ha"].std()),
        "count": int(len(crop_data)),
    }


def get_price_stats(price_df: pd.DataFrame, commodities: list) -> dict:
    """Returns mean modal price across matched commodities (₹/quintal → ₹/kg)."""
    filtered = filter_price(price_df, commodities)
    if filtered.empty:
        return {"mean_per_kg": 0.0, "min_per_kg": 0.0, "max_per_kg": 0.0}
    mean_modal = float(filtered["Modal Price"].mean())
    return {
        "mean_per_kg": mean_modal / 100.0,   # quintal → kg
        "min_per_kg":  float(filtered["Min Price"].mean()) / 100.0,
        "max_per_kg":  float(filtered["Max Price"].mean()) / 100.0,
    }
