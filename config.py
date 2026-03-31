"""
config.py
All project-wide constants, file paths, crop/commodity mappings.
"""

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

AGRONOMIC_CSV   = DATA_DIR / "thesis_agronomic_dataset_clean.csv"
YIELD_CSV       = DATA_DIR / "Custom_Crops_yield_Historical_Dataset.csv"
PRICE_CSV       = DATA_DIR / "Price_Agriculture_commodities_Week.csv"

# ── Groq ──────────────────────────────────────────────────────────────────────
GROQ_MODEL = "llama3-8b-8192"          # Fast, free on Groq
# GROQ_MODEL = "llama3-70b-8192"       # Uncomment for smarter responses

# ── Crops in the yield dataset ────────────────────────────────────────────────
SUPPORTED_CROPS = ["rice", "maize", "chickpea", "cotton"]

# Map yield dataset crop names → price dataset commodity names
CROP_TO_COMMODITY = {
    "rice":     ["Rice", "Paddy(Dhan)(Common)", "Paddy(Dhan)(Basmati)"],
    "maize":    ["Maize"],
    "chickpea": ["Bengal Gram(Gram)(Whole)", "Kabuli Chana(Chickpeas-White)", "Bengal Gram Dal (Chana Dal)"],
    "cotton":   ["Cotton"],
}

# ── Agronomic feature columns ─────────────────────────────────────────────────
AGRO_FEATURES = [
    "Nitrogen Value",
    "Phosphorous value",
    "Potassium value",
    "pHsoil",
    "Temperature_C",
    "Humidity_%",
    "Rainfall_mm",
]

AGRO_FEATURE_LABELS = {
    "Nitrogen Value":    "Nitrogen (N)",
    "Phosphorous value": "Phosphorus (P)",
    "Potassium value":   "Potassium (K)",
    "pHsoil":            "Soil pH",
    "Temperature_C":     "Temperature (°C)",
    "Humidity_%":        "Humidity (%)",
    "Rainfall_mm":       "Rainfall (mm)",
}

# ── Orchestrator weights (defaults, user can override in UI) ──────────────────
DEFAULT_W1 = 0.5    # agronomic weight
DEFAULT_W2 = 0.5    # economic weight

# ── Season definitions (used for UI only, not filtering currently) ────────────
SEASONS = ["Kharif", "Rabi", "Zaid", "Annual"]

# ── Approximate MSP policy text (static knowledge base) ──────────────────────
POLICY_KNOWLEDGE = """
Minimum Support Price (MSP) is the guaranteed price set by the Government of India
for agricultural commodities to protect farmers from price crashes.

Key MSP rates (2023-24 season, indicative):
- Rice (Common): ₹2,183 per quintal
- Maize: ₹2,090 per quintal
- Chickpea (Gram): ₹5,440 per quintal
- Cotton (Medium Staple): ₹6,620 per quintal
- Cotton (Long Staple): ₹7,020 per quintal

PM-KISAN: Direct income support of ₹6,000/year to farmer families.
PMFBY (Pradhan Mantri Fasal Bima Yojana): Crop insurance scheme covering yield losses
due to natural calamities, pests, and diseases. Premium: 1.5-2% for Rabi, 2% for Kharif.
KCC (Kisan Credit Card): Short-term credit for crop cultivation at subsidized interest rates.

Selling Strategy:
- Avoid selling immediately post-harvest (prices are lowest due to surplus supply).
- Wait 2-3 months after harvest for 15-25% better prices.
- Rice: Best prices December-February (Kharif harvest) or May-June (Rabi).
- Maize: Best prices April-June (off-season demand from poultry/starch industries).
- Chickpea: Best prices May-August when stock depletes.
- Cotton: Best prices January-March when ginners increase procurement.
- Use APMC mandis and e-NAM (National Agriculture Market) for transparent price discovery.
"""
