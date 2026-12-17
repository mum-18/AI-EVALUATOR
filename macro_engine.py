"""
MacroPilot AI — Official Macroeconomic Data Engine.

Prioritizes official government/central bank sources:
1. FRED API (with public CSV graph fallback for zero-key operation)
2. U.S. Treasury Fiscal Data API (free, public, no API key required)
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

from data_engine import DataProvenance, DataStatus, get_secret

logger = logging.getLogger("macropilot.macro_engine")

FRED_SERIES_MAP: Dict[str, Dict[str, str]] = {
    "DGS10": {"name": "US 10Y Treasury Yield (%)", "freq": "Daily", "gold_relation": "Inverse"},
    "DGS2": {"name": "US 2Y Treasury Yield (%)", "freq": "Daily", "gold_relation": "Inverse"},
    "DFII10": {"name": "US 10Y Real Yield / TIPS (%)", "freq": "Daily", "gold_relation": "Strong Inverse"},
    "T10YIE": {"name": "10Y Breakeven Inflation (%)", "freq": "Daily", "gold_relation": "Supportive"},
    "T10Y2Y": {"name": "10Y-2Y Yield Curve Spread (%)", "freq": "Daily", "gold_relation": "Recession/Macro Gauge"},
    "FEDFUNDS": {"name": "Effective Fed Funds Rate (%)", "freq": "Monthly", "gold_relation": "Inverse"},
    "CPIAUCSL": {"name": "US CPI All Urban Consumers (Index)", "freq": "Monthly", "gold_relation": "Inflation Driver"},
    "PCEPI": {"name": "US PCE Price Index", "freq": "Monthly", "gold_relation": "Fed Inflation Gauge"},
    "PAYEMS": {"name": "US Nonfarm Payrolls (Thousands)", "freq": "Monthly", "gold_relation": "Growth/USD Driver"},
}


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fred_series(series_id: str, lookback_days: int = 180) -> Dict[str, Any]:
    """Fetch a FRED series via official API (if FRED_API_KEY set) or public CSV endpoint."""
    meta = FRED_SERIES_MAP.get(series_id, {"name": series_id, "freq": "Unknown", "gold_relation": "N/A"})
    fred_key = get_secret("FRED_API_KEY")
    start_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    # 1) Official JSON API with key
    if fred_key:
        try:
            url = "https://api.fred.stlouisfed.org/fred/series/observations"
            params = {
                "series_id": series_id,
                "api_key": fred_key,
                "file_type": "json",
                "observation_start": start_date,
            }
            resp = requests.get(url, params=params, timeout=12)
            if resp.status_code == 200:
                obs = resp.json().get("observations", [])
                rows = []
                for o in obs:
                    val = o.get("value", ".")
                    if val not in (".", "", None):
                        rows.append({"date": pd.to_datetime(o["date"]), "value": float(val)})
                if rows:
                    df = pd.DataFrame(rows).set_index("date").sort_index()
                    return _package_series(series_id, meta, df, "FRED Official API", DataStatus.HISTORICAL)
        except Exception as exc:
            logger.warning("FRED JSON API error for %s: %s", series_id, exc)

    # 2) Public CSV fallback (no key required)
    try:
        csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(csv_url, timeout=12, headers={"User-Agent": "MacroPilotAI/2.0"})
        if resp.status_code == 200 and "," in resp.text[:100]:
            df = pd.read_csv(io.StringIO(resp.text))
            date_col = df.columns[0]
            val_col = df.columns[1]
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
            df = df.dropna().rename(columns={date_col: "date", val_col: "value"}).set_index("date").sort_index()
            df = df[df.index >= pd.to_datetime(start_date)]
            if not df.empty:
                return _package_series(series_id, meta, df, "FRED Public CSV", DataStatus.DELAYED)
    except Exception as exc:
        logger.warning("FRED CSV fallback error for %s: %s", series_id, exc)

    return {
        "series_id": series_id,
        "name": meta["name"],
        "latest": None,
        "previous": None,
        "delta": None,
        "gold_relation": meta["gold_relation"],
        "history": pd.DataFrame(),
        "provenance": DataProvenance(
            source_name="FRED",
            instrument=series_id,
            symbol_used=series_id,
            market_type="MACRO_SERIES",
            timeframe=meta["freq"],
            status=DataStatus.UNAVAILABLE,
            validation_result="Unable to retrieve from FRED API or CSV fallback",
        ).model_dump(),
    }


def _package_series(
    series_id: str, meta: Dict[str, str], df: pd.DataFrame, source: str, status: DataStatus
) -> Dict[str, Any]:
    latest = float(df["value"].iloc[-1])
    prev = float(df["value"].iloc[-2]) if len(df) >= 2 else latest
    last_date = df.index[-1].strftime("%Y-%m-%d")
    return {
        "series_id": series_id,
        "name": meta["name"],
        "latest": round(latest, 4),
        "previous": round(prev, 4),
        "delta": round(latest - prev, 4),
        "gold_relation": meta["gold_relation"],
        "history": df,
        "provenance": DataProvenance(
            source_name=source,
            instrument=series_id,
            symbol_used=series_id,
            market_type="MACRO_SERIES",
            timeframe=meta["freq"],
            status=status,
            data_timestamp=last_date,
            timezone="US/Eastern",
            delay_info="Official publication lag (daily/monthly)",
            reliability="High (Official)",
            validation_result=f"OK ({len(df)} obs)",
        ).model_dump(),
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_treasury_fiscal_snapshot() -> Dict[str, Any]:
    """Fetch Debt to the Penny and Avg Interest Rates from official US Treasury Fiscal Data API (no key)."""
    base = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
    result: Dict[str, Any] = {
        "debt_to_penny": None,
        "avg_interest_rates": [],
        "provenance": DataProvenance(
            source_name="US Treasury Fiscal Data API",
            instrument="US_TREASURY_FISCAL",
            market_type="MACRO_SERIES",
            timeframe="Daily/Monthly",
            status=DataStatus.UNAVAILABLE,
        ).model_dump(),
    }
    try:
        r_debt = requests.get(
            f"{base}/v2/accounting/od/debt_to_penny?sort=-record_date&page[size]=5",
            timeout=10,
        )
        if r_debt.status_code == 200:
            data = r_debt.json().get("data", [])
            if data:
                latest = data[0]
                result["debt_to_penny"] = {
                    "record_date": latest.get("record_date"),
                    "total_public_debt_usd": float(latest.get("tot_pub_debt_out_amt", 0.0)),
                }
        r_rates = requests.get(
            f"{base}/v2/accounting/od/avg_interest_rates?sort=-record_date&page[size]=10",
            timeout=10,
        )
        if r_rates.status_code == 200:
            rows = r_rates.json().get("data", [])
            result["avg_interest_rates"] = [
                {
                    "date": row.get("record_date"),
                    "security": row.get("security_desc"),
                    "rate_pct": float(row["avg_interest_rate_amt"]) if row.get("avg_interest_rate_amt") else None,
                }
                for row in rows[:6]
            ]
        if result["debt_to_penny"] or result["avg_interest_rates"]:
            result["provenance"] = DataProvenance(
                source_name="US Treasury Fiscal Data API",
                instrument="US_TREASURY_FISCAL",
                market_type="MACRO_SERIES",
                timeframe="Daily/Monthly",
                status=DataStatus.DELAYED,
                data_timestamp=(result["debt_to_penny"] or {}).get("record_date"),
                timezone="US/Eastern",
                delay_info="Official Treasury release",
                reliability="High (Official)",
                validation_result="OK",
            ).model_dump()
    except Exception as exc:
        logger.warning("Treasury Fiscal API error: %s", exc)
        result["provenance"]["status"] = DataStatus.ERROR.value
        result["provenance"]["validation_result"] = str(exc)
    return result


def build_macro_dashboard_bundle() -> Dict[str, Any]:
    """Retrieve core macro series and synthesize quantitative macro bias for Gold."""
    keys = ["DGS10", "DGS2", "DFII10", "T10YIE", "T10Y2Y", "FEDFUNDS"]
    series = {k: fetch_fred_series(k) for k in keys}
    treasury = fetch_treasury_fiscal_snapshot()

    # Quantitative macro score for Gold (-100 bearish to +100 bullish)
    score = 0
    drivers: List[str] = []

    real_yield = series["DFII10"]
    if real_yield["delta"] is not None:
        if real_yield["delta"] < -0.02:
            score += 30
            drivers.append(f"Falling 10Y Real Yield (DFII10: {real_yield['latest']:.2f}%, {real_yield['delta']:+.2f}%) supports Gold.")
        elif real_yield["delta"] > 0.02:
            score -= 30
            drivers.append(f"Rising 10Y Real Yield (DFII10: {real_yield['latest']:.2f}%, {real_yield['delta']:+.2f}%) pressures Gold.")
        else:
            drivers.append(f"Flat 10Y Real Yield (DFII10: {real_yield['latest']:.2f}%) — neutral rate impulse.")

    dgs10 = series["DGS10"]
    if dgs10["delta"] is not None:
        if dgs10["delta"] < -0.02:
            score += 20
            drivers.append(f"US 10Y yield easing ({dgs10['latest']:.2f}%, {dgs10['delta']:+.2f}%).")
        elif dgs10["delta"] > 0.02:
            score -= 20
            drivers.append(f"US 10Y yield rising ({dgs10['latest']:.2f}%, {dgs10['delta']:+.2f}%).")

    be = series["T10YIE"]
    if be["delta"] is not None:
        if be["delta"] > 0.01:
            score += 15
            drivers.append(f"Rising 10Y breakeven inflation ({be['latest']:.2f}%) supports gold hedge demand.")
        elif be["delta"] < -0.01:
            score -= 10
            drivers.append(f"Cooling inflation expectations ({be['latest']:.2f}%).")

    curve = series["T10Y2Y"]
    if curve["latest"] is not None:
        if curve["latest"] < 0:
            score += 10
            drivers.append(f"Inverted 10Y-2Y curve ({curve['latest']:.2f}%) signals macro stress.")
        else:
            drivers.append(f"Positive 10Y-2Y slope ({curve['latest']:.2f}%).")

    available_count = sum(1 for s in series.values() if s["latest"] is not None)
    if available_count == 0:
        bias = "UNAVAILABLE"
    elif score >= 25:
        bias = "BULLISH_GOLD"
    elif score <= -25:
        bias = "BEARISH_GOLD"
    else:
        bias = "NEUTRAL"

    return {
        "series": series,
        "treasury": treasury,
        "gold_macro_score": max(-100, min(100, score)),
        "gold_macro_bias": bias,
        "drivers": drivers,
        "available_series": available_count,
        "total_series": len(series),
    }
