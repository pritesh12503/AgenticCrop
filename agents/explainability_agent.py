"""
agents/explainability_agent.py

LangGraph node: Explainability + Post-Harvest Strategy Agent
- Summarizes SHAP values for the recommended crop
- Generates selling-time and post-harvest strategy
- Retrieves policy information (MSP, subsidies)
- Calls Groq LLM for final holistic explanation
"""

import logging
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from state import CropAdvisorState
from config import GROQ_MODEL, AGRO_FEATURE_LABELS, POLICY_KNOWLEDGE

logger = logging.getLogger(__name__)


SELL_TIMING_GUIDE = {
    "rice":     "Best selling window: December–February (post-Kharif) or May–June (post-Rabi). "
                "Avoid October–November when post-harvest glut keeps prices 20–30% below MSP.",
    "maize":    "Best selling window: April–June when poultry and starch industries increase demand. "
                "Avoid November–December (harvest glut period).",
    "chickpea": "Best selling window: May–August when stored stocks deplete and dal mills increase procurement. "
                "Store in moisture-proof bags; quality holds for 8–10 months.",
    "cotton":   "Best selling window: January–March when ginners are active and export demand rises. "
                "Do not rush to sell in October–November; wait for prices to stabilize post-harvest.",
}


def _top_shap_features(shap_vals: dict, crop: str, n: int = 5) -> str:
    """Format top SHAP features for a crop as bullet points."""
    if crop not in shap_vals or not shap_vals[crop]:
        return "SHAP feature breakdown not available."
    crop_shap = shap_vals[crop]
    sorted_feats = sorted(crop_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:n]
    lines = []
    for fname, val in sorted_feats:
        label = AGRO_FEATURE_LABELS.get(fname, fname)
        direction = "positive" if val > 0 else "negative"
        lines.append(f"  • {label}: {direction} influence (SHAP = {val:+.4f})")
    return "\n".join(lines)


def explainability_node(state: CropAdvisorState) -> CropAdvisorState:
    """
    LangGraph node function for the Explainability Agent.
    Reads: recommended_crop, top_3_crops, agro_scores, economic_scores,
           final_scores, shap_values, yield_predictions, price_predictions,
           profit_estimates, agro_reasoning, market_reasoning
    Writes: shap_summary, sell_timing, policy_note, final_explanation
    """
    logger.info("[ExplainabilityAgent] Generating explanation.")
    errors = list(state.get("errors") or [])

    crop = state.get("recommended_crop", "")
    top_3 = state.get("top_3_crops", [])
    agro_scores = state.get("agro_scores") or {}
    econ_scores = state.get("economic_scores") or {}
    final_scores = state.get("final_scores") or {}
    shap_vals = state.get("shap_values") or {}
    yield_preds = state.get("yield_predictions") or {}
    price_preds = state.get("price_predictions") or {}
    profit_ests = state.get("profit_estimates") or {}

    try:
        # ── SHAP summary text ─────────────────────────────────────────────────
        shap_summary = _top_shap_features(shap_vals, crop)

        # ── Selling time ──────────────────────────────────────────────────────
        sell_timing = SELL_TIMING_GUIDE.get(crop.lower(), "No specific selling guidance available.")

        # ── Policy note ───────────────────────────────────────────────────────
        policy_note = POLICY_KNOWLEDGE

        # ── Build final explanation via Groq ──────────────────────────────────
        scores_summary = "\n".join(
            f"  {c.title():10s}: agro={agro_scores.get(c, 0):.3f}, "
            f"econ={econ_scores.get(c, 0):.3f}, "
            f"combined={final_scores.get(c, 0):.3f}, "
            f"profit=₹{profit_ests.get(c, 0):,.0f}/ha"
            for c in top_3
        )

        prompt = f"""You are an explainable AI crop advisory system for Indian farmers.

District: {state.get('district', '').title()}, {state.get('state_name', '').title()}
Season: {state.get('season', '')}

RECOMMENDED CROP: {crop.upper()}
Top 3 crops: {', '.join(c.title() for c in top_3)}

Score comparison:
{scores_summary}

Agronomic Agent reasoning:
{state.get('agro_reasoning', 'Not available')}

Market Agent reasoning:
{state.get('market_reasoning', 'Not available')}

Top SHAP feature drivers for {crop}:
{shap_summary}

Selling timing advice:
{sell_timing}

Write a complete, clear advisory recommendation (5-6 sentences) that:
1. States the recommended crop and confidence
2. Explains the agronomic justification (soil/climate factors)
3. Explains the economic justification (yield, price, profit)
4. Gives post-harvest advice
5. Mentions any key risk or caveat the farmer should know

Write as if speaking directly to the farmer. Be practical, specific, and encouraging."""

        groq_llm = ChatGroq(model=GROQ_MODEL, temperature=0.4)
        response = groq_llm.invoke([HumanMessage(content=prompt)])
        final_explanation = response.content

        logger.info(f"[ExplainabilityAgent] Explanation generated for crop: {crop}")

        return {
            **state,
            "shap_summary":      shap_summary,
            "sell_timing":       sell_timing,
            "policy_note":       policy_note,
            "final_explanation": final_explanation,
            "errors": errors,
        }

    except Exception as e:
        logger.error(f"[ExplainabilityAgent] Error: {e}", exc_info=True)
        errors.append(f"ExplainabilityAgent error: {str(e)}")

        fallback_explanation = (
            f"Recommended crop: {crop.title()}. "
            f"Agronomic score: {agro_scores.get(crop, 0):.3f}. "
            f"Economic score: {econ_scores.get(crop, 0):.3f}. "
            f"Estimated profit: ₹{profit_ests.get(crop, 0):,.0f}/ha."
        )
        return {
            **state,
            "shap_summary":      shap_summary if "shap_summary" in dir() else "",
            "sell_timing":       SELL_TIMING_GUIDE.get(crop.lower(), ""),
            "policy_note":       POLICY_KNOWLEDGE,
            "final_explanation": fallback_explanation,
            "errors": errors,
        }
