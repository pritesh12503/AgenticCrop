"""
agents/market_agent.py

LangGraph node: Market Agent (Economic Intelligence)
- Predicts yield per crop using regression on yield dataset
- Predicts price per crop from price dataset
- Computes expected profit = predicted_yield × predicted_price_per_kg
- Normalizes to economic scores
- Calls Groq LLM for market reasoning narrative
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from state import CropAdvisorState
from config import (
    YIELD_CSV, PRICE_CSV, GROQ_MODEL,
    SUPPORTED_CROPS, CROP_TO_COMMODITY
)
from utils.data_utils import (
    load_yield_data, load_price_data,
    get_yield_stats, get_price_stats, normalize_district
)
from utils.model_utils import normalize_scores

logger = logging.getLogger(__name__)


def _predict_yield_for_crop(yield_df: pd.DataFrame, district: str, crop: str) -> float:
    """
    Predict yield (kg/ha) for a crop in a district.
    Uses mean yield from district data; falls back to national mean if no district data.
    A simple time-trend regression is applied if enough data points exist.
    """
    district = normalize_district(district)
    crop = crop.lower()

    dist_crop = yield_df[(yield_df["Dist Name"] == district) & (yield_df["Crop"] == crop)]
    if len(dist_crop) >= 5:
        data = dist_crop.sort_values("Year")
    else:
        # Fallback: national average for that crop
        data = yield_df[yield_df["Crop"] == crop].sort_values("Year")

    if data.empty:
        return 0.0

    if len(data) >= 5:
        # Simple linear trend extrapolation
        X = data["Year"].values.reshape(-1, 1)
        y = data["Yield_kg_per_ha"].values
        reg = LinearRegression().fit(X, y)
        next_year = np.array([[data["Year"].max() + 1]])
        pred = float(reg.predict(next_year)[0])
        return max(pred, 0.0)
    else:
        return float(data["Yield_kg_per_ha"].mean())


def _predict_price_for_crop(price_df: pd.DataFrame, crop: str) -> float:
    """
    Predict modal price (₹/kg) for a crop from price dataset.
    Uses mean modal price across all matched commodity records.
    """
    commodities = CROP_TO_COMMODITY.get(crop.lower(), [])
    stats = get_price_stats(price_df, commodities)
    return stats["mean_per_kg"]


def _estimate_profit(yield_kg_ha: float, price_per_kg: float, crop: str) -> float:
    """
    Estimate net profit per hectare.
    Profit = (yield × price) - estimated_cost_per_ha
    Rough input costs from literature (₹/ha):
    """
    input_costs = {
        "rice":     25000,
        "maize":    20000,
        "chickpea": 18000,
        "cotton":   35000,
    }
    cost = input_costs.get(crop.lower(), 20000)
    gross = yield_kg_ha * price_per_kg
    return max(gross - cost, 0.0)


def market_agent_node(state: CropAdvisorState) -> CropAdvisorState:
    """
    LangGraph node function for the Market Agent.
    Reads: district, state_name, season
    Writes: economic_scores, yield_predictions, price_predictions,
            profit_estimates, market_reasoning
    """
    logger.info(f"[MarketAgent] Running for district: {state['district']}")
    errors = list(state.get("errors") or [])

    try:
        yield_df  = load_yield_data(YIELD_CSV)
        price_df  = load_price_data(PRICE_CSV)

        yield_preds:  Dict[str, float] = {}
        price_preds:  Dict[str, float] = {}
        profit_ests:  Dict[str, float] = {}

        for crop in SUPPORTED_CROPS:
            # ── Yield prediction ──────────────────────────────────────────────
            y_pred = _predict_yield_for_crop(yield_df, state["district"], crop)
            yield_preds[crop] = y_pred

            # ── Price prediction ──────────────────────────────────────────────
            p_pred = _predict_price_for_crop(price_df, crop)
            price_preds[crop] = p_pred

            # ── Profit estimation ─────────────────────────────────────────────
            profit = _estimate_profit(y_pred, p_pred, crop)
            profit_ests[crop] = profit

            logger.info(
                f"[MarketAgent] {crop}: yield={y_pred:.1f} kg/ha, "
                f"price=₹{p_pred:.2f}/kg, profit=₹{profit:.0f}/ha"
            )

        # ── Normalize profits to economic score [0,1] ─────────────────────────
        economic_scores = normalize_scores(profit_ests)

        # ── Call Groq for market reasoning narrative ──────────────────────────
        crops_table = "\n".join(
            f"  {c.title():10s}: yield={yield_preds[c]:.0f} kg/ha, "
            f"price=₹{price_preds[c]:.2f}/kg, "
            f"profit=₹{profit_ests[c]:,.0f}/ha, "
            f"score={economic_scores[c]:.3f}"
            for c in sorted(economic_scores, key=economic_scores.get, reverse=True)
        )

        prompt = f"""You are an agricultural economics AI agent analyzing market conditions for Indian farmers.

District: {state['district'].title()}, {state['state_name'].title()}
Season: {state['season']}

Crop Economic Analysis:
{crops_table}

Write a concise 3-4 sentence market intelligence summary that:
1. Identifies the most economically attractive crop and why
2. Notes yield and price dynamics
3. Mentions any market risk (price volatility, surplus supply, etc.)

Be specific with the numbers. Keep it practical and farmer-focused."""

        groq_llm = ChatGroq(model=GROQ_MODEL, temperature=0.3)
        response = groq_llm.invoke([HumanMessage(content=prompt)])
        market_reasoning = response.content

        return {
            **state,
            "economic_scores":    economic_scores,
            "yield_predictions":  yield_preds,
            "price_predictions":  price_preds,
            "profit_estimates":   profit_ests,
            "market_reasoning":   market_reasoning,
            "errors": errors,
        }

    except Exception as e:
        logger.error(f"[MarketAgent] Error: {e}", exc_info=True)
        errors.append(f"MarketAgent error: {str(e)}")
        return {
            **state,
            "economic_scores":   {c: 0.0 for c in SUPPORTED_CROPS},
            "yield_predictions": {c: 0.0 for c in SUPPORTED_CROPS},
            "price_predictions": {c: 0.0 for c in SUPPORTED_CROPS},
            "profit_estimates":  {c: 0.0 for c in SUPPORTED_CROPS},
            "market_reasoning":  f"Market analysis failed: {str(e)}",
            "errors": errors,
        }
