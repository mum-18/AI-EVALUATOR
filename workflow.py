"""
MacroPilot AI — 12-Agent Institutional Multi-Agent Workflow (Groq API).

Uses:
- Primary Model:  openai/gpt-oss-120b  (Chief Trading Officer / Supervisor & Deep Agents)
- Fallback/Fast:  openai/gpt-oss-20b   (Fast specialist workers & automatic fallback)
- Audio Model:    whisper-large-v3-turbo (Voice memo / audio briefing transcription)

Core Safety & Integrity Rule:
Every agent output is independently inspectable with structured JSON provenance.
The Supervisor MUST return WAIT if critical data is missing, stale, or contradictory.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from groq import Groq
from pydantic import BaseModel, Field

from data_engine import get_secret

logger = logging.getLogger("macropilot.workflow")

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-20b"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"


# ---------------------------------------------------------------------------
# Structured Agent Output Schemas
# ---------------------------------------------------------------------------

class AgentReport(BaseModel):
    agent_id: int
    agent_name: str
    role: str
    model_used: str
    stance: str = "NEUTRAL"  # BULLISH, BEARISH, NEUTRAL, WAIT, UNAVAILABLE
    confidence_pct: int = 0
    key_findings: List[str] = Field(default_factory=list)
    risks_or_gaps: List[str] = Field(default_factory=list)
    data_status: str = "DELAYED"
    raw_summary: str = ""
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class FinalTradeDecision(BaseModel):
    instrument: str
    current_price: Optional[float] = None
    data_status_summary: str
    htf_trend: str
    ltf_structure: str
    macro_bias: str
    event_risk: str
    news_geopolitical_risk: str
    liquidity_positioning: str
    orderflow_confirmation: str
    options_gex_confirmation: str
    key_support: Optional[float] = None
    key_resistance: Optional[float] = None
    entry_zone: str
    stop_loss: Optional[float] = None
    take_profit_1: Optional[float] = None
    take_profit_2: Optional[float] = None
    take_profit_3: Optional[float] = None
    risk_reward_ratio: str
    invalidation_level: Optional[float] = None
    bullish_scenario: str
    bearish_scenario: str
    confidence_pct: int = 0
    recommendation: str = "WAIT"  # BUY, SELL, WAIT
    decision_rationale: str = ""
    model_used: str = ""
    agent_reports: List[AgentReport] = Field(default_factory=list)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


# ---------------------------------------------------------------------------
# Groq Client Helper with Automatic Primary -> Fallback Routing
# ---------------------------------------------------------------------------

def _get_groq_client(api_key_override: str = "") -> Optional[Groq]:
    key = api_key_override.strip() or get_secret("GROQ_API_KEY")
    if not key:
        return None
    try:
        return Groq(api_key=key)
    except Exception as exc:
        logger.error("Failed to initialize Groq client: %s", exc)
        return None


def _call_groq_json(
    client: Groq,
    system_prompt: str,
    user_prompt: str,
    primary_model: str,
    fallback_model: str,
    temperature: float = 0.15,
    max_tokens: int = 900,
) -> tuple[Dict[str, Any], str]:
    """Call Groq with JSON response mode and clean fallback from primary to secondary model."""
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    last_err = ""
    for model_id in models_to_try:
        try:
            completion = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            content = completion.choices[0].message.content or "{}"
            return json.loads(content), model_id
        except Exception as exc:
            last_err = f"{model_id}: {exc}"
            logger.warning("Groq call failed on %s: %s", model_id, exc)
            continue

    return {"error": last_err}, "ERROR_FALLBACK"


def transcribe_audio_with_whisper(audio_bytes: bytes, filename: str = "note.wav", api_key_override: str = "") -> Dict[str, Any]:
    """Transcribe voice trading notes or macro briefings using Groq whisper-large-v3-turbo."""
    client = _get_groq_client(api_key_override)
    if client is None:
        return {"ok": False, "text": "", "error": "GROQ_API_KEY not configured."}
    whisper_model = get_secret("GROQ_WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
    try:
        tx = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=whisper_model,
            response_format="verbose_json",
        )
        return {"ok": True, "text": getattr(tx, "text", str(tx)), "model": whisper_model}
    except Exception as exc:
        return {"ok": False, "text": "", "error": str(exc)}


# ---------------------------------------------------------------------------
# Evidence Builder (Deterministic Pre-AI Audit)
# ---------------------------------------------------------------------------

def _build_specialist_prompt_specs(context: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build compact, strictly grounded context packs for all 11 specialist agents."""
    snap = context.get("snapshot", {})
    htf = context.get("smc_htf", {})
    ltf = context.get("smc_ltf", {})
    macro = context.get("macro", {})
    cal = context.get("calendar", {})
    news = context.get("news", {})
    vp = context.get("volume_profile", {})
    cot = context.get("cot", {})
    gex = context.get("gex", {})
    inter = context.get("intermarket", {})
    risk = context.get("risk_preview", {})

    # Compact series summary (no raw dataframes)
    macro_summary = {
        k: {
            "latest": v.get("latest"),
            "previous": v.get("previous"),
            "delta": v.get("delta"),
            "status": (v.get("provenance") or {}).get("status"),
            "date": (v.get("provenance") or {}).get("data_timestamp"),
        }
        for k, v in (macro.get("series") or {}).items()
    }

    news_headlines = [
        {"title": a["title"], "source": a["source"], "severity": a["severity"], "gold_impact": a["gold_impact"]}
        for a in (news.get("articles") or [])[:8]
    ]

    cal_events = (cal.get("events") or [])[:8]

    return [
        {
            "id": 1,
            "name": "Market Data Agent",
            "role": "Price Feed Validator & Spot/Futures Separator",
            "data_status": (snap.get("provenance") or {}).get("status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "instrument": snap.get("instrument"),
                "symbol_used": snap.get("symbol_used"),
                "market_type": snap.get("market_type"),
                "last_price": snap.get("last_price"),
                "change_pct": snap.get("change_pct"),
                "high_24h": snap.get("high_24h"),
                "low_24h": snap.get("low_24h"),
                "bar_count": snap.get("bar_count"),
                "provenance": snap.get("provenance"),
            },
        },
        {
            "id": 2,
            "name": "Macro Fundamentals Agent",
            "role": "Rates, Real Yields (DFII10), Inflation & Monetary Policy Researcher",
            "data_status": "DELAYED" if macro.get("available_series", 0) > 0 else "UNAVAILABLE",
            "use_primary": True,
            "payload": {
                "gold_macro_score": macro.get("gold_macro_score"),
                "gold_macro_bias": macro.get("gold_macro_bias"),
                "drivers": macro.get("drivers"),
                "fred_series": macro_summary,
                "treasury_debt": (macro.get("treasury") or {}).get("debt_to_penny"),
            },
        },
        {
            "id": 3,
            "name": "Economic Calendar Agent",
            "role": "Scheduled Catalysts, Forecast Surprises & Event Risk Officer",
            "data_status": (cal.get("provenance") or {}).get("status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "high_impact_count": cal.get("high_impact_count", 0),
                "events": cal_events,
                "validation_note": (cal.get("provenance") or {}).get("validation_result"),
            },
        },
        {
            "id": 4,
            "name": "Financial News Agent",
            "role": "Geopolitical & Central Bank News Severity Analyst",
            "data_status": (news.get("provenance") or {}).get("status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "sources_active": news.get("sources_active"),
                "high_severity_count": news.get("high_severity_count"),
                "bullish_headlines": news.get("bullish_headlines"),
                "bearish_headlines": news.get("bearish_headlines"),
                "top_headlines": news_headlines,
            },
        },
        {
            "id": 5,
            "name": "Technical Analysis Agent",
            "role": "Multi-Timeframe Trend, EMA/VWAP/RSI/MACD & Key Levels Specialist",
            "data_status": "DELAYED" if htf.get("status") == "OK" else "UNAVAILABLE",
            "use_primary": False,
            "payload": {
                "htf_bias": htf.get("bias"),
                "htf_ema_regime": htf.get("ema_regime"),
                "htf_indicators": htf.get("indicators"),
                "htf_key_levels": htf.get("key_levels"),
                "ltf_bias": ltf.get("bias"),
                "ltf_ema_regime": ltf.get("ema_regime"),
                "ltf_indicators": ltf.get("indicators"),
                "ltf_key_levels": ltf.get("key_levels"),
            },
        },
        {
            "id": 6,
            "name": "Smart Money Concepts Agent",
            "role": "Institutional SMC/ICT Specialist (BOS, CHoCH, MSS, FVG, OB, Sweeps, IDM)",
            "data_status": "DELAYED" if ltf.get("status") == "OK" else "UNAVAILABLE",
            "use_primary": True,
            "payload": {
                "htf_structure_events": [{"type": e["type"], "price": e["price"]} for e in (htf.get("structure_events") or [])[-5:]],
                "ltf_structure_events": [{"type": e["type"], "price": e["price"]} for e in (ltf.get("structure_events") or [])[-6:]],
                "active_fvgs_ltf": [{"type": f["type"], "bottom": f["bottom"], "top": f["top"]} for f in (ltf.get("fvgs") or [])[-5:]],
                "order_blocks_ltf": [{"type": o["type"], "bottom": o["bottom"], "top": o["top"]} for o in (ltf.get("order_blocks") or [])[-4:]],
                "recent_sweeps_ltf": [{"type": s["type"], "level": s["level_swept"]} for s in (ltf.get("sweeps") or [])[-5:]],
                "inducement_ltf": ltf.get("inducement"),
                "dealing_range_htf": htf.get("dealing_range"),
                "dealing_range_ltf": ltf.get("dealing_range"),
            },
        },
        {
            "id": 7,
            "name": "Order Flow Agent",
            "role": "Volume Profile (POC/VAH/VAL) & Liquidity Reality Checker",
            "data_status": vp.get("status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "poc": vp.get("poc"),
                "vah": vp.get("vah"),
                "val": vp.get("val"),
                "total_volume": vp.get("total_volume"),
                "cvd_status": vp.get("cvd_status"),
                "orderbook_footprint": vp.get("orderbook_footprint"),
                "caveat": vp.get("caveat") or vp.get("reason"),
            },
        },
        {
            "id": 8,
            "name": "Options and GEX Agent",
            "role": "COMEX Gold Options & Gamma Exposure Auditor",
            "data_status": gex.get("comex_gold_gex_status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "comex_gold_gex_status": gex.get("comex_gold_gex_status"),
                "reason": gex.get("reason"),
                "gld_etf_oi_proxy": gex.get("gld_etf_oi_proxy"),
            },
        },
        {
            "id": 9,
            "name": "Intermarket Correlation Agent",
            "role": "Cross-Asset Regime Specialist (DXY, US10Y, Silver, Oil, SPX, VIX)",
            "data_status": (inter.get("provenance") or {}).get("status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "window_days": inter.get("window_days"),
                "gold_correlations": inter.get("gold_correlations"),
                "regime_notes": inter.get("regime_notes"),
            },
        },
        {
            "id": 10,
            "name": "Institutional Positioning Agent",
            "role": "CFTC Weekly COT & Futures Open Interest Analyst",
            "data_status": (cot.get("provenance") or {}).get("status", "UNAVAILABLE"),
            "use_primary": False,
            "payload": {
                "latest_report": cot.get("latest"),
                "delay_warning": "Weekly Tuesday cutoff released Friday — NEVER treat as live intraday positioning.",
            },
        },
        {
            "id": 11,
            "name": "Risk Management Agent",
            "role": "Position Sizing, SL/TP Guardrails & Drawdown Controller",
            "data_status": "ESTIMATED" if risk.get("valid") else "UNAVAILABLE",
            "use_primary": False,
            "payload": risk,
        },
    ]


# ---------------------------------------------------------------------------
# Deterministic Non-AI Fallback (when GROQ_API_KEY is missing or offline)
# ---------------------------------------------------------------------------

def _build_deterministic_fallback(context: Dict[str, Any], specs: List[Dict[str, Any]], reason: str) -> FinalTradeDecision:
    snap = context.get("snapshot", {})
    htf = context.get("smc_htf", {})
    ltf = context.get("smc_ltf", {})
    macro = context.get("macro", {})
    risk = context.get("risk_preview", {})
    price = snap.get("last_price")

    reports: List[AgentReport] = []
    for sp in specs:
        reports.append(
            AgentReport(
                agent_id=sp["id"],
                agent_name=sp["name"],
                role=sp["role"],
                model_used="DETERMINISTIC_ENGINE",
                stance="NEUTRAL",
                confidence_pct=50 if sp["data_status"] != "UNAVAILABLE" else 0,
                key_findings=[f"Quantitative payload loaded (status: {sp['data_status']}).", f"Configure GROQ_API_KEY for full AI reasoning ({reason})."],
                risks_or_gaps=["AI synthesis unavailable without Groq API key."],
                data_status=sp["data_status"],
                raw_summary="Deterministic rule-based summary (LLM offline).",
            )
        )

    htf_bias = htf.get("bias", "NEUTRAL")
    ltf_bias = ltf.get("bias", "NEUTRAL")
    macro_bias = macro.get("gold_macro_bias", "NEUTRAL")

    # Strict conservative gate: require alignment for non-WAIT
    rec = "WAIT"
    conf = 35
    if price and htf_bias == ltf_bias == "BULLISH" and "BULL" in macro_bias:
        rec, conf = "BUY", 62
    elif price and htf_bias == ltf_bias == "BEARISH" and "BEAR" in macro_bias:
        rec, conf = "SELL", 62

    return FinalTradeDecision(
        instrument=snap.get("instrument", "XAUUSD"),
        current_price=price,
        data_status_summary=f"Market: {(snap.get('provenance') or {}).get('status', 'UNAVAILABLE')} | Mode: Deterministic fallback ({reason})",
        htf_trend=htf_bias,
        ltf_structure=ltf_bias,
        macro_bias=macro_bias,
        event_risk=f"{(context.get('calendar') or {}).get('high_impact_count', 0)} high-impact events loaded",
        news_geopolitical_risk=f"{(context.get('news') or {}).get('high_severity_count', 0)} high-severity headlines",
        liquidity_positioning=f"HTF zone: {(htf.get('dealing_range') or {}).get('zone', 'N/A')} | COT: {((context.get('cot') or {}).get('latest') or {}).get('spec_net', 'N/A')}",
        orderflow_confirmation=(context.get("volume_profile") or {}).get("cvd_status", "UNAVAILABLE"),
        options_gex_confirmation=(context.get("gex") or {}).get("comex_gold_gex_status", "UNAVAILABLE"),
        key_support=(ltf.get("key_levels") or {}).get("nearest_support"),
        key_resistance=(ltf.get("key_levels") or {}).get("nearest_resistance"),
        entry_zone=f"Near {price:.2f}" if price else "UNAVAILABLE",
        stop_loss=risk.get("stop_loss"),
        take_profit_1=risk.get("take_profit_1"),
        take_profit_2=risk.get("take_profit_2"),
        take_profit_3=risk.get("take_profit_3"),
        risk_reward_ratio=f"1:{risk.get('rr_tp1', 'N/A')}",
        invalidation_level=risk.get("stop_loss"),
        bullish_scenario="Price holds demand/OB zone and breaks above recent swing high with aligned macro yields easing.",
        bearish_scenario="Price rejects supply/OB zone with BOS downside and rising US real yields/DXY.",
        confidence_pct=conf,
        recommendation=rec,
        decision_rationale=f"Deterministic quantitative gate ({reason}). Add GROQ_API_KEY in Secrets/Env to run full 12-agent Groq openai/gpt-oss-120b analysis.",
        model_used="DETERMINISTIC_FALLBACK",
        agent_reports=reports,
    )


# ---------------------------------------------------------------------------
# Full 12-Agent Supervisor Orchestrator
# ---------------------------------------------------------------------------

def run_multi_agent_analysis(
    context: Dict[str, Any],
    api_key_override: str = "",
    primary_model: str = DEFAULT_PRIMARY_MODEL,
    fallback_model: str = DEFAULT_FALLBACK_MODEL,
    voice_note_context: str = "",
    progress_callback: Any = None,
) -> FinalTradeDecision:
    """Execute 11 independent specialist agents + Agent 12 Chief Trading Officer Supervisor."""
    specs = _build_specialist_prompt_specs(context)
    client = _get_groq_client(api_key_override)

    if client is None:
        return _build_deterministic_fallback(context, specs, reason="GROQ_API_KEY missing")

    agent_reports: List[AgentReport] = []
    total_steps = len(specs) + 1

    # Agents 1–11: Independent Specialist Execution
    for idx, sp in enumerate(specs, start=1):
        if progress_callback:
            progress_callback(idx / total_steps, f"Running Agent {sp['id']}: {sp['name']}...")

        sys_prompt = (
            f"You are Agent {sp['id']} — {sp['name']} ({sp['role']}) at an institutional gold & macro trading desk. "
            "Analyze ONLY the verified data payload provided. NEVER invent prices, order-book depth, GEX, news, or forecasts. "
            "If data is UNAVAILABLE or stale, explicitly state that in stance='UNAVAILABLE' or risks_or_gaps. "
            "Return valid JSON ONLY with keys: "
            '{"stance": "BULLISH|BEARISH|NEUTRAL|WAIT|UNAVAILABLE", "confidence_pct": 0-100, '
            '"key_findings": ["..."], "risks_or_gaps": ["..."], "raw_summary": "concise 2-sentence institutional assessment"}.'
        )
        usr_prompt = (
            f"Data Status: {sp['data_status']}\n"
            f"Verified JSON Payload:\n{json.dumps(sp['payload'], default=str)[:4500]}"
        )
        if voice_note_context:
            usr_prompt += f"\nTrader Voice Note Context: {voice_note_context[:500]}"

        p_model = primary_model if sp["use_primary"] else fallback_model
        parsed, used_model = _call_groq_json(
            client,
            sys_prompt,
            usr_prompt,
            primary_model=p_model,
            fallback_model=fallback_model if p_model == primary_model else primary_model,
            max_tokens=550,
        )

        if "error" in parsed:
            agent_reports.append(
                AgentReport(
                    agent_id=sp["id"],
                    agent_name=sp["name"],
                    role=sp["role"],
                    model_used=used_model,
                    stance="UNAVAILABLE",
                    confidence_pct=0,
                    key_findings=[],
                    risks_or_gaps=[f"LLM call error: {parsed['error']}"],
                    data_status=sp["data_status"],
                    raw_summary="Agent failed to complete due to API error.",
                )
            )
        else:
            agent_reports.append(
                AgentReport(
                    agent_id=sp["id"],
                    agent_name=sp["name"],
                    role=sp["role"],
                    model_used=used_model,
                    stance=str(parsed.get("stance", "NEUTRAL")).upper(),
                    confidence_pct=int(max(0, min(100, int(parsed.get("confidence_pct", 0) or 0)))),
                    key_findings=[str(x) for x in (parsed.get("key_findings") or [])[:5]],
                    risks_or_gaps=[str(x) for x in (parsed.get("risks_or_gaps") or [])[:4]],
                    data_status=sp["data_status"],
                    raw_summary=str(parsed.get("raw_summary", "")),
                )
            )

    # Agent 12: Chief Trading Officer / Supervisor Synthesis
    if progress_callback:
        progress_callback(1.0, "Running Agent 12: Chief Trading Officer (Supervisor)...")

    snap = context.get("snapshot", {})
    risk = context.get("risk_preview", {})
    htf = context.get("smc_htf", {})
    ltf = context.get("smc_ltf", {})

    supervisor_sys = (
        "You are Agent 12 — Chief Trading Officer / Supervisor Agent for MacroPilot AI. "
        "Synthesize the 11 independent specialist reports into ONE institutional trading decision. "
        "MANDATORY DISCIPLINE: "
        "1. NEVER issue BUY or SELL unless verified price data exists AND multi-timeframe technical/SMC structure and macro/risk context provide clear confluence. "
        "2. If critical data is missing, conflicting, or R:R is weak, return recommendation='WAIT'. "
        "3. NEVER fabricate missing GEX, bid/ask footprint, or news figures. "
        "4. Distinguish Spot XAUUSD vs COMEX GC=F futures proxy when applicable. "
        "Return valid JSON ONLY with keys: "
        '{"htf_trend": "...", "ltf_structure": "...", "macro_bias": "...", "event_risk": "...", '
        '"news_geopolitical_risk": "...", "liquidity_positioning": "...", "orderflow_confirmation": "...", '
        '"options_gex_confirmation": "...", "entry_zone": "...", "stop_loss": number|null, '
        '"take_profit_1": number|null, "take_profit_2": number|null, "take_profit_3": number|null, '
        '"risk_reward_ratio": "...", "invalidation_level": number|null, '
        '"bullish_scenario": "...", "bearish_scenario": "...", '
        '"confidence_pct": 0-100, "recommendation": "BUY|SELL|WAIT", "decision_rationale": "..."}'
    )
    reports_compact = [
        {
            "id": r.agent_id,
            "name": r.agent_name,
            "stance": r.stance,
            "conf": r.confidence_pct,
            "status": r.data_status,
            "summary": r.raw_summary,
            "gaps": r.risks_or_gaps[:2],
        }
        for r in agent_reports
    ]
    sup_user = (
        f"Instrument: {snap.get('instrument')} | Market Type: {snap.get('market_type')} | "
        f"Current Price: {snap.get('last_price')} | Timestamp: {(snap.get('provenance') or {}).get('data_timestamp')}\n"
        f"Risk Engine Baseline SL/TP: {json.dumps(risk, default=str)}\n"
        f"Key Levels (LTF): {json.dumps(ltf.get('key_levels', {}))}\n"
        f"Trader Voice Note: {voice_note_context[:500] if voice_note_context else 'None'}\n"
        f"11 Specialist Agent Reports:\n{json.dumps(reports_compact, default=str)}"
    )

    sup_json, sup_model = _call_groq_json(
        client,
        supervisor_sys,
        sup_user,
        primary_model=primary_model,
        fallback_model=fallback_model,
        max_tokens=1100,
    )

    if "error" in sup_json:
        fb = _build_deterministic_fallback(context, specs, reason=f"Supervisor error: {sup_json['error']}")
        fb.agent_reports = agent_reports
        return fb

    def _safe_float(val: Any) -> Optional[float]:
        try:
            return round(float(val), 4) if val is not None else None
        except Exception:
            return None

    rec = str(sup_json.get("recommendation", "WAIT")).upper()
    if rec not in ("BUY", "SELL", "WAIT"):
        rec = "WAIT"

    # Hard safety check: cannot BUY/SELL without valid current price
    if snap.get("last_price") is None:
        rec = "WAIT"

    return FinalTradeDecision(
        instrument=snap.get("instrument", "XAUUSD"),
        current_price=snap.get("last_price"),
        data_status_summary=f"Market: {(snap.get('provenance') or {}).get('status', 'UNAVAILABLE')} | Symbol: {snap.get('symbol_used')} ({snap.get('market_type')})",
        htf_trend=str(sup_json.get("htf_trend", htf.get("bias", "NEUTRAL"))),
        ltf_structure=str(sup_json.get("ltf_structure", ltf.get("bias", "NEUTRAL"))),
        macro_bias=str(sup_json.get("macro_bias", "NEUTRAL")),
        event_risk=str(sup_json.get("event_risk", "Check calendar")),
        news_geopolitical_risk=str(sup_json.get("news_geopolitical_risk", "See news feed")),
        liquidity_positioning=str(sup_json.get("liquidity_positioning", "See COT/SMC")),
        orderflow_confirmation=str(sup_json.get("orderflow_confirmation", "UNAVAILABLE")),
        options_gex_confirmation=str(sup_json.get("options_gex_confirmation", "UNAVAILABLE")),
        key_support=(ltf.get("key_levels") or {}).get("nearest_support"),
        key_resistance=(ltf.get("key_levels") or {}).get("nearest_resistance"),
        entry_zone=str(sup_json.get("entry_zone", f"Near {snap.get('last_price')}")),
        stop_loss=_safe_float(sup_json.get("stop_loss")) or risk.get("stop_loss"),
        take_profit_1=_safe_float(sup_json.get("take_profit_1")) or risk.get("take_profit_1"),
        take_profit_2=_safe_float(sup_json.get("take_profit_2")) or risk.get("take_profit_2"),
        take_profit_3=_safe_float(sup_json.get("take_profit_3")) or risk.get("take_profit_3"),
        risk_reward_ratio=str(sup_json.get("risk_reward_ratio", f"1:{risk.get('rr_tp1', 'N/A')}")),
        invalidation_level=_safe_float(sup_json.get("invalidation_level")) or risk.get("stop_loss"),
        bullish_scenario=str(sup_json.get("bullish_scenario", "")),
        bearish_scenario=str(sup_json.get("bearish_scenario", "")),
        confidence_pct=int(max(0, min(100, int(sup_json.get("confidence_pct", 0) or 0)))),
        recommendation=rec,
        decision_rationale=str(sup_json.get("decision_rationale", "")),
        model_used=sup_model,
        agent_reports=agent_reports,
    )
