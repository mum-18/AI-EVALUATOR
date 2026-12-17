"""
Quantitative feature engine and independent Groq-powered specialist agents.
All LLM outputs are opinions over supplied evidence, not market data sources.
"""
import json
import math
import re
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Tuple
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from openai import OpenAI

MODEL_FALLBACKS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
AGENTS = {
    "technical": {
        "agent": "Technical Structure Agent",
        "job": "Assess multi-timeframe-style trend context from the supplied timeframe, EMA alignment, momentum, ATR, swing structure, BOS and CHoCH approximations. Do not invent other timeframe data.",
    },
    "smc_ict": {
        "agent": "SMC / ICT Specialist",
        "job": "Evaluate supplied fair value gaps, order-block candidates, liquidity pools, equal highs/lows, sweep and inducement proxies. Clearly distinguish detected candidates from confirmed institutional orders.",
    },
    "institutional": {
        "agent": "Institutional Market Context Agent",
        "job": "Interpret volume, range expansion, relative volume and market structure from the supplied dataset. State that exchange-level footprint, DOM, COT, options gamma and dealer positioning are unavailable unless explicitly provided.",
    },
    "fundamental": {
        "agent": "Macro & Fundamental Agent",
        "job": "Assess macro drivers for the instrument. Use only supplied macro data and headlines. Explain likely USD/rates/inflation/risk channels; do not fabricate economic releases or current yields.",
    },
    "sentiment": {
        "agent": "News & Sentiment Agent",
        "job": "Classify the supplied headlines for directional relevance, event risk and uncertainty. If no headlines are supplied, say sentiment cannot be assessed.",
    },
    "reversal": {
        "agent": "Reversal & Liquidity Agent",
        "job": "Look for exhaustion, failed breakouts, liquidity sweeps, momentum divergence if supplied, and evidence against the prevailing trend. Avoid calling every wick a reversal.",
    },
    "risk": {
        "agent": "Trade Risk & Execution Agent",
        "job": "Assess whether the proposed directional idea has a clear invalidation point, acceptable volatility context, event risk and reward-to-risk potential. Do not invent broker contract specifications or calculate executable lot sizes without them.",
    },
    "validator": {
        "agent": "Data Quality & Evidence Validator",
        "job": "Audit data freshness, missing fields, price source limitations, indicator reliability and contradictions among the supplied evidence. Be conservative.",
    },
}
def available_models():
    return MODEL_FALLBACKS

def _yf_interval(timeframe):
    # Yahoo has no consistent native 4h interval; fetch 1h and resample locally.
    return {"5m":"5m", "15m":"15m", "30m":"30m", "1h":"60m", "4h":"60m", "1d":"1d"}.get(timeframe, "1h")

def fetch_market_data(ticker: str, timeframe: str, period: str):
    interval = _yf_interval(timeframe)
    # Yahoo limits intraday lookback windows; cap where necessary.
    if interval in ("5m", "15m", "30m") and period in ("3mo", "6mo", "1y"):
        period = "1mo"
    if interval == "60m" and period == "1y":
        period = "730d"
    frame = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False, threads=False)
    if frame is None or frame.empty:
        raise RuntimeError(f"No data returned for {ticker} at {timeframe}. Yahoo Finance may not support this interval/symbol.")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.columns = [str(c).lower() for c in frame.columns]
    needed = ["open", "high", "low", "close"]
    if not set(needed).issubset(frame.columns):
        raise RuntimeError("Market data response is missing OHLC columns.")
    if "volume" not in frame.columns:
        frame["volume"] = 0
    frame = frame[["open","high","low","close","volume"]].dropna(subset=needed)
    if timeframe == "4h":
        frame = frame.resample("4h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna(subset=needed)
    return frame, "YAHOO FINANCE • DELAYED / UNVERIFIED"

def _swing_points(series: pd.Series, left=3, right=3, highs=True):
    vals = series.to_numpy(dtype=float)
    points = []
    for i in range(left, len(vals)-right):
        window = vals[i-left:i+right+1]
        if highs and vals[i] == np.max(window):
            points.append((i, float(vals[i])))
        elif not highs and vals[i] == np.min(window):
            points.append((i, float(vals[i])))
    return points

def analyse_market(df: pd.DataFrame, instrument: str, timeframe: str) -> Dict[str, Any]:
    d = df.copy()
    for c in ["open","high","low","close","volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["open","high","low","close"])
    close, high, low = d.close, d.high, d.low
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    tr = pd.concat([(high-low), (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    vol_mean = d.volume.rolling(20).mean()
    rel_vol = (d.volume / vol_mean.replace(0, np.nan)).replace([np.inf,-np.inf],np.nan)
    sh = _swing_points(high, highs=True)
    sl = _swing_points(low, highs=False)
    last = float(close.iloc[-1])
    prev_sh = sh[-1][1] if sh else None
    prev_sl = sl[-1][1] if sl else None
    prior_sh = sh[-2][1] if len(sh)>1 else None
    prior_sl = sl[-2][1] if len(sl)>1 else None
    structure = "RANGE / UNCONFIRMED"
    if prev_sh and last > prev_sh:
        structure = "BULLISH BOS CANDIDATE"
    elif prev_sl and last < prev_sl:
        structure = "BEARISH BOS CANDIDATE"
    elif prev_sh and prior_sh and prev_sl and prior_sl:
        if prev_sh > prior_sh and prev_sl > prior_sl:
            structure = "HIGHER HIGHS / HIGHER LOWS"
        elif prev_sh < prior_sh and prev_sl < prior_sl:
            structure = "LOWER HIGHS / LOWER LOWS"
    trend = "BULLISH" if last > ema20.iloc[-1] > ema50.iloc[-1] else ("BEARISH" if last < ema20.iloc[-1] < ema50.iloc[-1] else "MIXED")
    # Three-candle FVG candidates; these are price-imbalance proxies.
    fvgs = []
    for i in range(max(2, len(d)-80), len(d)):
        if low.iloc[i] > high.iloc[i-2]:
            fvgs.append({"type":"bullish FVG candidate","lower":float(high.iloc[i-2]),"upper":float(low.iloc[i]),"bar":i})
        if high.iloc[i] < low.iloc[i-2]:
            fvgs.append({"type":"bearish FVG candidate","lower":float(high.iloc[i]),"upper":float(low.iloc[i-2]),"bar":i})
    # Simple order-block candidates: last opposing candle before a range expansion.
    obs = []
    start = max(2, len(d)-60)
    for i in range(start, len(d)-1):
        body = abs(float(close.iloc[i+1])-float(close.iloc[i]))
        atr_i = float(atr.iloc[i]) if pd.notna(atr.iloc[i]) else 0
        if atr_i and body > 1.2*atr_i:
            if close.iloc[i] < d.open.iloc[i] and close.iloc[i+1] > d.open.iloc[i+1]:
                obs.append({"type":"bullish OB candidate","low":float(low.iloc[i]),"high":float(high.iloc[i]),"bar":i})
            elif close.iloc[i] > d.open.iloc[i] and close.iloc[i+1] < d.open.iloc[i+1]:
                obs.append({"type":"bearish OB candidate","low":float(low.iloc[i]),"high":float(high.iloc[i]),"bar":i})
    # Liquidity sweep proxy against most recent confirmed swing.
    sweep = "NONE DETECTED"
    if prev_sh and float(high.iloc[-1]) > prev_sh and last < prev_sh:
        sweep = "POTENTIAL BUY-SIDE LIQUIDITY SWEEP"
    elif prev_sl and float(low.iloc[-1]) < prev_sl and last > prev_sl:
        sweep = "POTENTIAL SELL-SIDE LIQUIDITY SWEEP"
    recent = d.tail(30)
    snapshot = {
        "instrument":instrument, "timeframe":timeframe, "bars":len(d),
        "last_close":last, "ema_20":float(ema20.iloc[-1]), "ema_50":float(ema50.iloc[-1]),
        "rsi_14":float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else None,
        "atr_14":float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else None,
        "trend_bias":trend, "structure":structure, "last_swing_high":prev_sh,
        "last_swing_low":prev_sl, "relative_volume":float(rel_vol.iloc[-1]) if pd.notna(rel_vol.iloc[-1]) else None,
        "recent_30_bar_high":float(recent.high.max()), "recent_30_bar_low":float(recent.low.min()),
        "liquidity_sweep_proxy":sweep, "fvg_candidates":fvgs[-6:], "order_block_candidates":obs[-6:],
        "data_caveats":["Swing/BOS/CHoCH are rule-based approximations.","FVG and order blocks are candidate zones, not confirmed institutional orders.","No true tick footprint, DOM, broker liquidity, COT or options gamma is included by default."]
    }
    snapshot["ema20_series"] = ema20
    snapshot["ema50_series"] = ema50
    return snapshot

def get_market_news(instrument: str, api_key: str):
    if not api_key:
        return []
    try:
        # Finnhub general news endpoint; instrument-specific filtering is not guaranteed.
        r = requests.get("https://finnhub.io/api/v1/news",
                         params={"category":"general","token":api_key}, timeout=12)
        r.raise_for_status()
        items = r.json()
        return [{"headline":x.get("headline",""),"source":x.get("source",""),
                 "summary":x.get("summary",""),"url":x.get("url",""),
                 "datetime":x.get("datetime")} for x in items[:12]]
    except Exception as exc:
        return [{"headline":"News retrieval unavailable","source":"Finnhub","summary":str(exc)}]

def _macro_context(fred_key: str):
    """Fetch a small set of latest FRED observations; unavailable data stays explicit."""
    if not fred_key:
        return {"status": "NOT CONFIGURED", "note": "FRED API key not supplied; no live macro series retrieved."}
    output = {"status": "PARTIAL", "retrieved_at_utc": datetime.now(timezone.utc).isoformat()}
    series_map = [("FEDFUNDS", "Federal funds rate"), ("DGS10", "US 10Y Treasury yield"), ("CPIAUCSL", "CPI index")]
    session = requests.Session()
    for series, label in series_map:
        try:
            response = session.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": series, "api_key": fred_key, "file_type": "json", "sort_order": "desc", "limit": 2},
                timeout=(4, 10),
            )
            response.raise_for_status()
            observations = response.json().get("observations", [])
            output[label] = [
                {"date": item.get("date"), "value": item.get("value")}
                for item in observations if item.get("value") not in (".", None)
            ]
        except Exception as exc:
            output[label] = {"status": "UNAVAILABLE", "reason": str(exc)[:240]}
    return output

def _jsonable(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (pd.Timestamp,)): return obj.isoformat()
    if isinstance(obj, dict): return {k:_jsonable(v) for k,v in obj.items() if not k.endswith("_series")}
    if isinstance(obj, list): return [_jsonable(x) for x in obj]
    return obj

def _extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            try: return json.loads(match.group(0))
            except Exception: pass
    return {"analysis":text, "bias":"UNSPECIFIED", "evidence_quality":"LOW", "limitations":"Agent did not return valid JSON."}

def _retry_after_seconds(exc, default=8):
    """Read Retry-After where available; otherwise use a conservative short delay."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value:
        try:
            return max(1.0, min(float(value), 30.0))
        except (TypeError, ValueError):
            try:
                parsed = parsedate_to_datetime(value)
                return max(1.0, min((parsed - datetime.now(timezone.utc)).total_seconds(), 30.0))
            except Exception:
                pass
    return float(default)


def _is_rate_limit(exc):
    text = str(exc).lower()
    return "429" in text or "rate_limit" in text or "rate limit" in text or "too many requests" in text


def _call_groq(client, model, system, payload, max_tokens=650):
    response = client.chat.completions.create(
        model=model,
        temperature=0.1,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, default=str)},
        ],
    )
    return response.choices[0].message.content or ""


def _run_agent(client, preferred_model, spec, payload):
    system = f"""You are the {spec['agent']} in a professional multi-agent trading research desk.
Role: {spec['job']}
Use only facts in supplied JSON. Do not claim web browsing, exchange access, order books or live feeds. Never invent prices, releases, volume or institutional positioning. Distinguish observations from hypotheses. You do not issue the final trade decision.
Return ONLY valid JSON with keys: analysis (short, specific), bias (BULLISH/BEARISH/NEUTRAL/UNSPECIFIED), evidence_quality (HIGH/MEDIUM/LOW), supporting_evidence (array), opposing_evidence (array), limitations (string), watch_conditions (array)."""
    models = [preferred_model] + [candidate for candidate in MODEL_FALLBACKS if candidate != preferred_model]
    last_error = None
    for model in models:
        try:
            raw = _call_groq(client, model, system, payload)
            parsed = _extract_json(raw)
            parsed["agent"] = spec["agent"]
            parsed["model_used"] = model
            # Malformed/non-JSON output must never be treated as a directional vote.
            if parsed.get("bias") not in ("BULLISH", "BEARISH", "NEUTRAL", "UNSPECIFIED"):
                parsed["bias"] = "UNSPECIFIED"
                parsed["evidence_quality"] = "LOW"
            return parsed
        except Exception as exc:
            last_error = exc
            # A 429 is generally account/model quota scoped: retry once, do not fan out
            # across every model and multiply the quota problem.
            if _is_rate_limit(exc):
                time.sleep(min(_retry_after_seconds(exc), 8))
                try:
                    raw = _call_groq(client, model, system, payload)
                    parsed = _extract_json(raw)
                    parsed["agent"] = spec["agent"]
                    parsed["model_used"] = model
                    if parsed.get("bias") not in ("BULLISH", "BEARISH", "NEUTRAL", "UNSPECIFIED"):
                        parsed["bias"] = "UNSPECIFIED"
                        parsed["evidence_quality"] = "LOW"
                    return parsed
                except Exception as retry_exc:
                    last_error = retry_exc
                    break
            # Only try another model for model/access/not-found failures.
            error_text = str(exc).lower()
            if any(token in error_text for token in ("model_not_found", "model not found", "does not exist", "permission", "access denied", "404")):
                continue
            break
    return {
        "agent": spec["agent"],
        "analysis": f"Agent unavailable: {last_error}",
        "bias": "UNSPECIFIED",
        "evidence_quality": "LOW",
        "limitations": "LLM call failed; no independent assessment was produced.",
    }


def run_multi_agent_workflow(groq_key: str, model: str, snapshot: Dict[str, Any],
                             news: List[Dict[str, Any]], fred_key: str):
    """Run specialist agents with bounded concurrency, then one supervisor call."""
    client = OpenAI(
        api_key=groq_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=35,
        max_retries=0,  # retries are controlled above to avoid hidden request bursts
    )
    payload = {
        "market_snapshot": _jsonable(snapshot),
        "news": (news or [])[:8],
        "macro_context": _macro_context(fred_key),
    }
    reports = {}
    # Two simultaneous calls reduce burst pressure on free-tier RPM/TPM quotas.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(_run_agent, client, model, spec, payload): key
                   for key, spec in AGENTS.items()}
        for future in as_completed(futures):
            key = futures[future]
            try:
                reports[key] = future.result()
            except Exception as exc:
                reports[key] = {
                    "agent": AGENTS[key]["agent"], "analysis": f"Agent failed: {exc}",
                    "bias": "UNSPECIFIED", "evidence_quality": "LOW",
                }

    supervisor_payload = {
        "market_snapshot": _jsonable(snapshot),
        "specialist_reports": reports,
        "decision_rules": [
            "Return WAIT if key evidence is missing, stale, contradictory or low quality.",
            "Do not use majority vote alone; weigh technical structure and evidence quality.",
            "Do not invent entry, stop, target, spreads or contract specifications.",
            "A directional opinion is not an executable trade signal.",
        ],
    }
    supervisor_system = """You are the Supervisor / Head of Trading Risk. Reconcile independent specialist reports and objective market measurements. A majority vote is insufficient. If technical structure, SMC context and independent evidence do not align, return WAIT. If fewer than five specialist reports are available, return WAIT. Return ONLY JSON with keys: decision (BUY/SELL/WAIT), summary, confidence (0-100), rationale, invalidation, supporting_agents (array), conflicts (array), warnings (array). Never claim a trade is guaranteed."""
    try:
        raw = _call_groq(client, model, supervisor_system, supervisor_payload, max_tokens=500)
        supervisor = _extract_json(raw)
        supervisor["agent"] = "Supervisor / Head of Trading Risk"
        supervisor["model_used"] = model
        if str(supervisor.get("decision", "WAIT")).upper() not in ("BUY", "SELL", "WAIT"):
            supervisor["decision"] = "WAIT"
    except Exception as exc:
        supervisor = {
            "agent": "Supervisor / Head of Trading Risk",
            "decision": "WAIT",
            "summary": f"Supervisor unavailable; conservative WAIT applied. {str(exc)[:180]}",
            "confidence": 0,
            "warnings": ["Supervisor call failed. No trade decision was generated."],
        }
    reports["supervisor"] = supervisor
    return reports

def validate_and_build_trade_plan(snapshot, agent_reports, balance, risk_pct,
                                  rr_target, instrument):
    """Fail-closed decision gate. Position units are withheld without broker contract data."""
    supervisor = agent_reports.get("supervisor", {})
    decision = str(supervisor.get("decision", "WAIT")).upper()
    if decision not in ("BUY", "SELL"):
        decision = "WAIT"

    specialist_keys = [key for key in AGENTS if key in agent_reports]
    available = [key for key in specialist_keys
                 if agent_reports[key].get("evidence_quality") in ("MEDIUM", "HIGH")]
    votes = [agent_reports[key].get("bias") for key in specialist_keys]
    buy_votes, sell_votes = votes.count("BULLISH"), votes.count("BEARISH")
    technical_bias = agent_reports.get("technical", {}).get("bias", "UNSPECIFIED")
    smc_bias = agent_reports.get("smc_ict", {}).get("bias", "UNSPECIFIED")
    validator_quality = agent_reports.get("validator", {}).get("evidence_quality", "LOW")

    if len(available) < 5 or validator_quality == "LOW":
        decision = "WAIT"
    if decision == "BUY" and not (buy_votes >= 3 and technical_bias == "BULLISH" and smc_bias in ("BULLISH", "NEUTRAL")):
        decision = "WAIT"
    if decision == "SELL" and not (sell_votes >= 3 and technical_bias == "BEARISH" and smc_bias in ("BEARISH", "NEUTRAL")):
        decision = "WAIT"

    price = float(snapshot.get("last_close") or 0)
    atr = float(snapshot.get("atr_14") or 0)
    warnings = list(snapshot.get("data_caveats", []))
    supervisor_warnings = supervisor.get("warnings", [])
    if isinstance(supervisor_warnings, list):
        warnings.extend(str(item) for item in supervisor_warnings)
    elif supervisor_warnings:
        warnings.append(str(supervisor_warnings))

    if not math.isfinite(price) or price <= 0:
        decision = "WAIT"
        warnings.append("Latest price is invalid; trade plan disabled.")
    if not math.isfinite(atr) or atr <= 0:
        decision = "WAIT"
        warnings.append("ATR unavailable; cannot calculate a volatility-based stop.")

    stop_distance = max(1.5 * atr, price * 0.0005) if atr > 0 and price > 0 else 0
    entry = stop = target = None
    if decision == "BUY":
        entry, stop, target = price, price - stop_distance, price + stop_distance * float(rr_target)
    elif decision == "SELL":
        entry, stop, target = price, price + stop_distance, price - stop_distance * float(rr_target)

    risk_amount = float(balance) * float(risk_pct) / 100.0
    confidence = supervisor.get("confidence", 0)
    try:
        confidence = max(0, min(100, int(confidence)))
    except (TypeError, ValueError):
        confidence = 0
    if decision == "WAIT":
        confidence = min(confidence, 35)

    warnings.append("Position units/lots are intentionally not calculated: broker contract size, tick value, account currency, lot step and conversion rules are not configured.")
    warnings.append("Entry uses the last completed/available candle close, not a broker executable quote. Spread, commission, slippage and event execution risk are not modelled.")
    warnings.append("Yahoo Finance proxy prices may differ from your broker's spot FX/CFD feed. No broker execution is connected.")
    return {
        "decision": decision,
        "summary": supervisor.get("summary", supervisor.get("analysis", "No validated trade setup; WAIT.")),
        "confidence": confidence,
        "entry": entry,
        "stop_loss": stop,
        "take_profit": target,
        "risk_amount": risk_amount,
        "position_size": "NOT CALCULATED — broker contract specifications required",
        "rr": f"1:{float(rr_target):g}" if decision != "WAIT" else "—",
        "invalidation": supervisor.get("invalidation", "No trade is active; wait for a validated setup."),
        "execution_status": "RESEARCH ONLY — MANUAL VALIDATION REQUIRED",
        "agent_votes": {"bullish": buy_votes, "bearish": sell_votes, "available_quality_reports": len(available)},
        "warnings": list(dict.fromkeys(warnings)),
    }

