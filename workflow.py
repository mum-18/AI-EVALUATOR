"""AURELIUS v2: source-aware, risk-first multi-agent FX/commodities research engine.

Important:
- No model or data vendor can guarantee accurate/profitable trades.
- Yahoo Finance is a fallback/indicative source, not institutional execution data.
- Paid/licensed feeds are required for true depth/order flow, dealer gamma and DIX.
- AI agents interpret computed evidence; deterministic code owns levels and risk gates.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

import feedparser
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from openai import OpenAI

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
HTTP_TIMEOUT = 18

AGENTS = [
    ("Structure & Multi-Timeframe Analyst",
     "Evaluate trend regime, swing sequence, BOS/CHoCH hypotheses, displacement, EMA structure, momentum, and alignment between execution and higher timeframe. Distinguish confirmed candle facts from interpretations."),
    ("SMC / ICT Analyst",
     "Evaluate liquidity pools, equal highs/lows, sweeps, inducement hypotheses, FVGs, order-block candidates, breaker/mitigation candidates, dealing range, premium/discount and session context. These are price-action proxies, not proof of institutional orders."),
    ("Macro & Intermarket Analyst",
     "Evaluate the supplied USD, Treasury yield, volatility, equity, oil and gold context. Explain direction, conflicts, correlation instability and data staleness. Do not fill missing macro fields."),
    ("News & Event Risk Analyst",
     "Evaluate supplied headlines and publication timestamps for catalysts, event uncertainty and potential volatility. RSS is incomplete and not a complete economic calendar. Never invent release times or facts."),
    ("Quantitative Risk Analyst",
     "Independently audit ATR, stop distance, target distance, minimum R multiple, risk budget, data freshness, spread limitations and missing contract specifications. Reject weak or untradeable ideas."),
    ("Market Data Quality Auditor",
     "Audit symbol mapping, timestamp freshness, missing bars, feed provenance, timeframe limitations, and unavailable institutional inputs. Recommend WAIT when the evidence is incomplete or stale.")
]

SUPERVISOR_ROLE = """You are the chief research supervisor of a conservative multi-asset trading desk.
Return valid JSON only with keys:
bias, action, confidence, setup_grade, selected_plan, rationale, confirmations, invalidation,
data_gaps, risk_notes.
Allowed action: BUY, SELL, WAIT. selected_plan must be exactly LONG_REFERENCE, SHORT_REFERENCE, or null.
You may select a plan only when specialists broadly agree, execution and higher timeframe evidence align,
data quality passes, and the deterministic plan satisfies the minimum R:R.
Never output or modify numeric entry/stop/target levels. The Python risk engine inserts those levels.
Confidence is evidence-quality score, not probability of profit. No guaranteed edge.
If evidence conflicts, data is stale, required inputs are missing, or specialist calls fail, choose WAIT.
Do not infer GEX, DIX, order book, dealer positions, COT or institutional flow when absent.
No broker execution or investment guarantees."""

def instrument_catalog():
    return {
        "XAUUSD / Gold (COMEX proxy)": {"ticker":"GC=F","asset":"Gold","price_source":"Yahoo Finance COMEX continuous futures proxy","tick_size":0.1},
        "XAGUSD / Silver (COMEX proxy)": {"ticker":"SI=F","asset":"Silver","price_source":"Yahoo Finance COMEX continuous futures proxy","tick_size":0.005},
        "EURUSD": {"ticker":"EURUSD=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "GBPUSD": {"ticker":"GBPUSD=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "USDJPY": {"ticker":"JPY=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "AUDUSD": {"ticker":"AUDUSD=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "NZDUSD": {"ticker":"NZDUSD=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "USDCAD": {"ticker":"CAD=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "USDCHF": {"ticker":"CHF=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "EURJPY": {"ticker":"EURJPY=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "GBPJPY": {"ticker":"GBPJPY=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "EURGBP": {"ticker":"EURGBP=X","asset":"FX","price_source":"Yahoo Finance indicative FX"},
        "WTI Crude": {"ticker":"CL=F","asset":"Energy","price_source":"Yahoo Finance futures proxy"},
        "Brent Crude": {"ticker":"BZ=F","asset":"Energy","price_source":"Yahoo Finance futures proxy"},
        "US500 / S&P 500 futures": {"ticker":"ES=F","asset":"Index","price_source":"Yahoo Finance futures proxy"},
        "NASDAQ 100 futures": {"ticker":"NQ=F","asset":"Index","price_source":"Yahoo Finance futures proxy"},
        "US Dollar Index": {"ticker":"DX-Y.NYB","asset":"Macro","price_source":"Yahoo Finance index proxy"},
    }

def _clean_yf(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    cols = [c for c in ["Open","High","Low","Close","Volume"] if c in frame.columns]
    frame = frame[cols].dropna(subset=["Open","High","Low","Close"])
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    return frame

def _download_interval(ticker: str, interval: str, period: str) -> pd.DataFrame:
    # yfinance intraday retention is limited; 4h bars are aggregated from 1h.
    provider_interval = "1h" if interval == "4h" else interval
    provider_period = period
    if provider_interval in ("15m","30m"):
        provider_period = "1mo"
    elif provider_interval == "1h" and period in ("1y","2y"):
        provider_period = "730d"
    frame = _clean_yf(yf.download(
        ticker, period=provider_period, interval=provider_interval,
        auto_adjust=False, progress=False, threads=False, timeout=20
    ))
    if interval == "4h" and not frame.empty:
        frame = frame.resample("4h", origin="start_day").agg({
            "Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"
        }).dropna(subset=["Close"])
    return frame

def _fred_observation(api_key: str, series_id: str, limit: int = 3) -> dict:
    if not api_key:
        return {"value":None,"status":"API key not configured","source":"FRED"}
    url = "https://api.stlouisfed.org/fred/series/observations"
    response = requests.get(url, params={
        "series_id":series_id,"api_key":api_key,"file_type":"json",
        "sort_order":"desc","limit":limit
    }, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    obs = response.json().get("observations",[])
    valid = [x for x in obs if x.get("value") not in (None,".")]
    if not valid:
        return {"value":None,"status":"No observations","source":"FRED"}
    return {"value":float(valid[0]["value"]),"date":valid[0].get("date"),
            "previous":float(valid[1]["value"]) if len(valid)>1 else None,"source":"FRED"}

def _download_macro(fred_api_key: str | None) -> dict:
    proxies = {"DXY":{"ticker":"DX-Y.NYB","label":"Dollar index proxy"},
               "US10Y":{"ticker":"^TNX","label":"10-year Treasury yield proxy"},
               "VIX":{"ticker":"^VIX","label":"Volatility index"},
               "SP500":{"ticker":"^GSPC","label":"S&P 500 cash index"},
               "WTI":{"ticker":"CL=F","label":"WTI futures proxy"}}
    out = {}
    for key, meta in proxies.items():
        try:
            f = _clean_yf(yf.download(meta["ticker"],period="3mo",interval="1d",progress=False,threads=False))
            out[key] = {"last":float(f.Close.iloc[-1]) if not f.empty else None,
                        "previous":float(f.Close.iloc[-2]) if len(f)>1 else None,
                        "date":str(f.index[-1]) if not f.empty else None,
                        "source":"Yahoo Finance proxy","ticker":meta["ticker"]}
        except Exception as exc:
            out[key] = {"last":None,"status":str(exc),"source":"Yahoo Finance proxy"}
    if fred_api_key:
        for key, sid in {"FRED_DGS10":"DGS10","FRED_DFF":"DFF","FRED_BROAD_USD":"DTWEXBGS","FRED_VIX":"VIXCLS"}.items():
            try:
                out[key] = _fred_observation(fred_api_key,sid)
                out[key]["series_id"] = sid
            except Exception as exc:
                out[key] = {"value":None,"status":str(exc),"source":"FRED","series_id":sid}
    return out

def fetch_market_data(instrument: dict, interval: str, period: str, higher_tf: str,
                      fred_api_key: str | None = None) -> dict:
    ticker = instrument["ticker"]
    execution = _download_interval(ticker,interval,period)
    higher_period = "2y" if higher_tf in ("1d","4h") else "6mo"
    higher = _download_interval(ticker,higher_tf,higher_period)
    if execution.empty:
        raise RuntimeError(f"No price history for {ticker}. Check symbol/timeframe or use a different provider.")
    macro = _download_macro(fred_api_key)
    return {"execution":execution,"higher":higher,"context":macro,"ticker":ticker,
            "source":instrument.get("price_source","Yahoo Finance"),
            "retrieved_at":datetime.now(timezone.utc).isoformat()}

def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n,adjust=False).mean()

def _atr_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df.Close.shift(1)
    tr = pd.concat([(df.High-df.Low),(df.High-prev).abs(),(df.Low-prev).abs()],axis=1).max(axis=1)
    return tr.ewm(alpha=1/n,adjust=False).mean()

def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d=s.diff()
    up=d.clip(lower=0).ewm(alpha=1/n,adjust=False).mean()
    down=(-d.clip(upper=0)).ewm(alpha=1/n,adjust=False).mean()
    rs=up/down.replace(0,np.nan)
    return 100-(100/(1+rs))

def _macd(s: pd.Series) -> dict:
    line=_ema(s,12)-_ema(s,26)
    signal=_ema(line,9)
    return {"line":float(line.iloc[-1]),"signal":float(signal.iloc[-1]),
            "histogram":float((line-signal).iloc[-1])}

def _adx(df: pd.DataFrame,n:int=14) -> dict:
    up=df.High.diff()
    down=-df.Low.diff()
    plus_dm=up.where((up>down)&(up>0),0.0)
    minus_dm=down.where((down>up)&(down>0),0.0)
    atr=_atr_series(df,n).replace(0,np.nan)
    plus_di=100*plus_dm.ewm(alpha=1/n,adjust=False).mean()/atr
    minus_di=100*minus_dm.ewm(alpha=1/n,adjust=False).mean()/atr
    dx=100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    adx=dx.ewm(alpha=1/n,adjust=False).mean()
    return {"adx":float(adx.iloc[-1]) if pd.notna(adx.iloc[-1]) else None,
            "plus_di":float(plus_di.iloc[-1]) if pd.notna(plus_di.iloc[-1]) else None,
            "minus_di":float(minus_di.iloc[-1]) if pd.notna(minus_di.iloc[-1]) else None}

def _confirmed_swings(series: pd.Series, left: int=3, right: int=3, is_high: bool=True) -> list[dict]:
    vals=series.to_numpy(dtype=float)
    found=[]
    for i in range(left,len(vals)-right):
        window=vals[i-left:i+right+1]
        if (is_high and vals[i]>=np.max(window)) or ((not is_high) and vals[i]<=np.min(window)):
            found.append({"index":i,"price":float(vals[i]),"time":str(series.index[i])})
    return found

def _market_structure(df: pd.DataFrame) -> dict:
    highs=_confirmed_swings(df.High,is_high=True)
    lows=_confirmed_swings(df.Low,is_high=False)
    last=float(df.Close.iloc[-1])
    h1=highs[-1]["price"] if highs else None
    h0=highs[-2]["price"] if len(highs)>1 else None
    l1=lows[-1]["price"] if lows else None
    l0=lows[-2]["price"] if len(lows)>1 else None
    trend="Neutral"
    if None not in (h1,h0,l1,l0):
        if h1>h0 and l1>l0: trend="Bullish HH/HL"
        elif h1<h0 and l1<l0: trend="Bearish LH/LL"
    bos="None"
    if h1 is not None and last>h1: bos="Bullish BOS candidate"
    elif l1 is not None and last<l1: bos="Bearish BOS candidate"
    return {"trend":trend,"last_confirmed_swing_high":h1,"previous_swing_high":h0,
            "last_confirmed_swing_low":l1,"previous_swing_low":l0,
            "bos_candidate":bos,"swing_highs":highs[-5:],"swing_lows":lows[-5:]}

def _fair_value_gaps(df: pd.DataFrame) -> list[dict]:
    found=[]
    for i in range(max(2,len(df)-120),len(df)):
        older=df.iloc[i-2]; newer=df.iloc[i]
        if float(older.High)<float(newer.Low):
            found.append({"side":"bullish","low":float(older.High),"high":float(newer.Low),
                          "mid":(float(older.High)+float(newer.Low))/2,"time":str(df.index[i])})
        elif float(older.Low)>float(newer.High):
            found.append({"side":"bearish","low":float(newer.High),"high":float(older.Low),
                          "mid":(float(newer.High)+float(older.Low))/2,"time":str(df.index[i])})
    return found[-12:]

def _order_blocks(df: pd.DataFrame, atr: float) -> list[dict]:
    found=[]
    if len(df)<30 or not atr or not np.isfinite(atr): return found
    for i in range(max(2,len(df)-100),len(df)-2):
        candle=df.iloc[i]
        impulse=df.iloc[i+1:i+4]
        up_move=float(impulse.Close.max()-float(candle.High))
        down_move=float(float(candle.Low)-impulse.Close.min())
        if float(candle.Close)<float(candle.Open) and up_move>1.0*atr:
            found.append({"side":"bullish","low":float(candle.Low),"high":float(candle.High),
                          "origin_time":str(df.index[i]),"impulse_atr":round(up_move/atr,2)})
        if float(candle.Close)>float(candle.Open) and down_move>1.0*atr:
            found.append({"side":"bearish","low":float(candle.Low),"high":float(candle.High),
                          "origin_time":str(df.index[i]),"impulse_atr":round(down_move/atr,2)})
    return found[-10:]

def _equal_levels(swings: list[dict], tolerance: float) -> list[float]:
    vals=[x["price"] for x in swings]
    groups=[]
    for v in vals:
        match=next((g for g in groups if abs(np.mean(g)-v)<=tolerance),None)
        if match is None: groups.append([v])
        else: match.append(v)
    return [round(float(np.mean(g)),8) for g in groups if len(g)>=2]

def _liquidity_sweeps(df: pd.DataFrame, structure: dict, atr: float) -> list[dict]:
    if len(df)<5 or not atr:return []
    recent=df.iloc[-3:]
    prior=df.iloc[-30:-3]
    if prior.empty:return []
    prior_high=float(prior.High.max()); prior_low=float(prior.Low.min())
    last=recent.iloc[-1]
    sweeps=[]
    if float(last.High)>prior_high and float(last.Close)<prior_high:
        sweeps.append({"type":"buy_side_liquidity_sweep_candidate","level":prior_high,"close_back_inside":True})
    if float(last.Low)<prior_low and float(last.Close)>prior_low:
        sweeps.append({"type":"sell_side_liquidity_sweep_candidate","level":prior_low,"close_back_inside":True})
    return sweeps

def _freshness(df: pd.DataFrame, interval: str) -> dict:
    stamp=df.index[-1]
    try:
        stamp=stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        age=(datetime.now(timezone.utc)-stamp.to_pydatetime()).total_seconds()/60
    except Exception:
        age=None
    max_age={"15m":90,"30m":150,"1h":240,"4h":720,"1d":60*60*48}.get(interval,240)
    return {"last_bar":str(df.index[-1]),"age_minutes":round(age,1) if age is not None else None,
            "fresh":bool(age is not None and age<=max_age),"freshness_threshold_minutes":max_age}

def _candidate_plan(side: str, price: float, stop: float, atr: float, min_rr: float) -> dict:
    risk=abs(price-stop)
    if risk<=0:return {}
    target=price+risk*min_rr if side=="long" else price-risk*min_rr
    return {"entry":round(price,8),"stop":round(stop,8),"target":round(target,8),
            "rr":round(abs(target-price)/risk,2),"risk_distance":round(risk,8),
            "stop_distance_atr":round(risk/atr,2) if atr else None}

def build_market_snapshot(raw: dict, instrument_name: str, interval: str, higher_tf: str,
                          min_rr: float=2.5) -> dict:
    df=raw["execution"].copy()
    htf=raw["higher"].copy()
    if len(df)<60: raise RuntimeError("At least 60 execution candles are required for the indicator set.")
    close=df.Close
    atr_series=_atr_series(df)
    atr=float(atr_series.iloc[-1])
    rsi=float(_rsi(close).iloc[-1])
    ema20=float(_ema(close,20).iloc[-1]); ema50=float(_ema(close,50).iloc[-1]); ema200=float(_ema(close,200).iloc[-1])
    macd=_macd(close); adx=_adx(df)
    structure=_market_structure(df)
    htf_structure=_market_structure(htf) if len(htf)>=30 else {"trend":"Unavailable"}
    highs=_confirmed_swings(df.High,is_high=True); lows=_confirmed_swings(df.Low,is_high=False)
    price=float(close.iloc[-1])
    range_high=float(df.High.tail(50).max()); range_low=float(df.Low.tail(50).min())
    midpoint=(range_high+range_low)/2
    fvgs=_fair_value_gaps(df)
    obs=_order_blocks(df,atr)
    sweeps=_liquidity_sweeps(df,structure,atr)
    equal_highs=_equal_levels(highs, max(atr*0.12,1e-8))
    equal_lows=_equal_levels(lows, max(atr*0.12,1e-8))
    fresh=_freshness(df,interval)
    long_stop=min(price-0.8*atr,(structure.get("last_confirmed_swing_low") or price-atr)-0.15*atr)
    short_stop=max(price+0.8*atr,(structure.get("last_confirmed_swing_high") or price+atr)+0.15*atr)
    long_plan=_candidate_plan("long",price,long_stop,atr,min_rr)
    short_plan=_candidate_plan("short",price,short_stop,atr,min_rr)
    # Deterministic confluence. The LLM cannot manufacture a setup.
    long_score=0; short_score=0; evidence=[]
    if "Bullish" in structure["trend"]: long_score+=2; evidence.append("Execution structure bullish")
    if "Bearish" in structure["trend"]: short_score+=2; evidence.append("Execution structure bearish")
    if "Bullish" in str(htf_structure.get("trend")): long_score+=2
    if "Bearish" in str(htf_structure.get("trend")): short_score+=2
    if price>ema20>ema50: long_score+=1
    if price<ema20<ema50: short_score+=1
    if macd["histogram"]>0: long_score+=1
    if macd["histogram"]<0: short_score+=1
    if 45<=rsi<=68: long_score+=1
    if 32<=rsi<=55: short_score+=1
    if any(x["side"]=="bullish" and x["low"]<=price for x in fvgs[-5:]): long_score+=1
    if any(x["side"]=="bearish" and x["high"]>=price for x in fvgs[-5:]): short_score+=1
    if any("sell_side" in x["type"] for x in sweeps): long_score+=1
    if any("buy_side" in x["type"] for x in sweeps): short_score+=1
    quality_ok=fresh["fresh"] and len(htf)>=30 and np.isfinite(atr) and atr>0
    candidate = None
    if quality_ok and long_score>=5 and long_score>short_score and long_plan.get("rr",0)>=min_rr:
        candidate="LONG_REFERENCE"
    elif quality_ok and short_score>=5 and short_score>long_score and short_plan.get("rr",0)>=min_rr:
        candidate="SHORT_REFERENCE"
    technical={
        "last_price":price,"atr14":atr,"rsi14":rsi,"ema20":ema20,"ema50":ema50,"ema200":ema200,
        "macd":macd,"adx":adx,"execution_structure":structure,"higher_timeframe":higher_tf,
        "higher_timeframe_structure":htf_structure,"fvg_candidates":fvgs,"order_block_candidates":obs,
        "liquidity_sweep_candidates":sweeps,"equal_high_levels":equal_highs,"equal_low_levels":equal_lows,
        "dealing_range_50":{"high":range_high,"low":range_low,"equilibrium":midpoint,
                            "zone":"discount" if price<midpoint else "premium"},
        "candidate_reference_plans":{"LONG_REFERENCE":long_plan,"SHORT_REFERENCE":short_plan},
        "confluence":{"long_score":long_score,"short_score":short_score,"candidate":candidate,
                      "minimum_score":5,"quality_gate_passed":quality_ok},
        "volume_latest":float(df.Volume.iloc[-1]) if "Volume" in df and pd.notna(df.Volume.iloc[-1]) else None,
        "data_freshness":fresh,"bars":len(df),"data_timestamp":str(df.index[-1]),
        "method_note":"Candle-derived SMC/ICT approximations. Not order-book, bank-flow or dealer-position evidence."
    }
    data_gaps=[]
    if not fresh["fresh"]: data_gaps.append("Price candle is stale or freshness cannot be verified.")
    if len(htf)<30: data_gaps.append("Insufficient higher-timeframe history.")
    if not raw.get("context"): data_gaps.append("Macro context unavailable.")
    data_gaps += ["No licensed order-book/depth/footprint feed connected.",
                  "No verified options GEX/DIX feed connected.",
                  "No broker spread, swap, contract specification or execution quote connected.",
                  "No complete economic calendar connected."]
    return {"instrument":instrument_name,"ticker":raw["ticker"],"interval":interval,
            "technical":technical,"macro_proxies":raw["context"],
            "data_quality":{"execution_bars":len(df),"higher_tf_bars":len(htf),
                "price_source":raw.get("source"),"retrieved_at":raw.get("retrieved_at"),
                "freshness":fresh,"quality_gate_passed":quality_ok,"gaps":data_gaps}}

NEWS_FEEDS = [
    "https://www.federalreserve.gov/feeds/press_all.xml",
    "https://www.ecb.europa.eu/rss/press.html",
    "https://www.bankofengland.co.uk/rss/news",
    "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "https://www.investing.com/rss/news_25.rss"
]

def fetch_news(instrument_name: str, max_items: int=12) -> list[dict]:
    keywords=set(re.findall(r"[a-z0-9]+",instrument_name.lower()))
    found=[]
    for url in NEWS_FEEDS:
        try:
            feed=feedparser.parse(url)
            for entry in feed.entries[:max_items]:
                title=getattr(entry,"title","")
                summary=re.sub(r"<[^>]+>"," ",getattr(entry,"summary",""))
                text=(title+" "+summary).lower()
                # Keep major macro headlines even if asset keyword isn't present.
                if keywords and not any(k in text for k in keywords) and not any(k in text for k in
                    ("federal reserve","inflation","interest rate","treasury","dollar","central bank","employment")):
                    continue
                found.append({"title":title[:280],"summary":summary[:600],
                    "published":getattr(entry,"published",""),"source":url.split("/")[2],
                    "url":getattr(entry,"link","")})
        except Exception:
            continue
    # Deduplicate headlines.
    seen=set(); unique=[]
    for item in found:
        key=item["title"].strip().lower()
        if key and key not in seen:
            seen.add(key); unique.append(item)
    return unique[:max_items]

def get_groq_models(api_key: str) -> list[str]:
    response=requests.get(GROQ_BASE_URL+"/models",
        headers={"Authorization":f"Bearer {api_key}"},timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    return sorted(x["id"] for x in response.json().get("data",[]) if x.get("id"))

def _llm_call(client: OpenAI, model: str, system: str, user: str,
              temperature: float=0.1, max_tokens: int=1200) -> str:
    result=client.chat.completions.create(
        model=model,messages=[{"role":"system","content":system},{"role":"user","content":user}],
        temperature=temperature,max_tokens=max_tokens,timeout=45
    )
    return result.choices[0].message.content or ""

def _parse_json(raw: str) -> dict:
    clean=re.sub(r"^```(?:json)?\s*|\s*```$","",raw.strip(),flags=re.I)
    start=clean.find("{"); end=clean.rfind("}")
    if start<0 or end<=start: return {}
    try: return json.loads(clean[start:end+1])
    except json.JSONDecodeError: return {}

def _specialist_call(args):
    client,model,name,role,payload=args
    system=("You are an independent specialist on a professional trading research desk. "+role+
        " Return concise JSON with observations, interpretation, bias, confidence, confirmations, "
        "invalidation, data_gaps. Cite only supplied evidence. Never invent live data or claim bank intent.")
    try:
        answer=_llm_call(client,model,system,json.dumps(payload,default=str)[:18000],0.1,1100)
        return {"agent":name,"status":"completed","analysis":answer}
    except Exception as exc:
        return {"agent":name,"status":"error","analysis":f"Agent failed: {type(exc).__name__}: {exc}"}

def run_multi_agent_workflow(api_key: str, model: str, snapshot: dict, news: list,
                             extras: dict, risk_pct: float, account_size: float,
                             min_rr: float) -> dict:
    client=OpenAI(api_key=api_key,base_url=GROQ_BASE_URL)
    payload={"market_snapshot":snapshot,"news_headlines":news,
        "supplemental_user_inputs":{k:v for k,v in (extras or {}).items() if v and k!="fred_api_key"},
        "risk_constraints":{"risk_pct":risk_pct,"account_size":account_size,
            "risk_budget":round(account_size*risk_pct/100,2),"minimum_rr":min_rr}}
    # Specialist agents run independently in parallel; failures remain visible to supervisor.
    tasks=[(client,model,name,role,payload) for name,role in AGENTS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        reports=list(pool.map(_specialist_call,tasks))
    success_count=sum(r["status"]=="completed" for r in reports)
    tech=snapshot.get("technical",{})
    plans=tech.get("candidate_reference_plans",{})
    confluence=tech.get("confluence",{})
    quality=snapshot.get("data_quality",{}).get("quality_gate_passed",False)
    deterministic_candidate=confluence.get("candidate")
    # No LLM output can create a trade plan that the deterministic engine did not create.
    if success_count<4 or not quality or not deterministic_candidate:
        return {"supervisor":{"bias":"Neutral","action":"WAIT","confidence":0,
            "setup_grade":"NO TRADE","entry_zone":None,"stop_loss":None,"take_profit":None,
            "reward_risk":None,"rationale":"Hard safety gate: specialist availability, price freshness, timeframe or deterministic confluence requirements were not met.",
            "confirmations":[],"invalidation":"No trade until all required gates pass.",
            "data_gaps":snapshot.get("data_quality",{}).get("gaps",[]),
            "risk_notes":["No actionable setup generated."]},
            "agents":reports,"generated_at":datetime.now(timezone.utc).isoformat()}
    supervisor_input={"snapshot":snapshot,"specialist_reports":reports,"news":news,
        "allowed_plan":deterministic_candidate,"available_reference_plans":plans,
        "risk_constraints":payload["risk_constraints"]}
    try:
        raw=_llm_call(client,model,SUPERVISOR_ROLE,json.dumps(supervisor_input,default=str)[:26000],0.0,1500)
        decision=_parse_json(raw)
    except Exception as exc:
        decision={"action":"WAIT","bias":"Neutral","rationale":f"Supervisor unavailable: {exc}"}
    selected=decision.get("selected_plan")
    expected_action="BUY" if deterministic_candidate=="LONG_REFERENCE" else "SELL"
    if (decision.get("action")!=expected_action or selected!=deterministic_candidate
        or not confluence.get("quality_gate_passed") or success_count<4):
        action="WAIT"; plan={}
        reason="Supervisor did not select the sole deterministic plan or agent agreement was insufficient."
    else:
        action=expected_action; plan=plans.get(deterministic_candidate,{})
        reason=decision.get("rationale","")
    # Levels are always populated by Python, never trusted from the LLM.
    entry=plan.get("entry"); stop=plan.get("stop"); target=plan.get("target"); rr=plan.get("rr")
    if action in ("BUY","SELL"):
        valid=all(isinstance(x,(int,float)) and math.isfinite(x) for x in (entry,stop,target,rr))
        valid=valid and rr>=float(min_rr)
        valid=valid and ((stop<entry<target) if action=="BUY" else (target<entry<stop))
        if not valid:
            action="WAIT"; entry=stop=target=rr=None
            reason="Risk-engine validation failed; converted to WAIT."
    risk_budget=round(float(account_size)*float(risk_pct)/100,2)
    decision_out={
        "bias":"Bullish" if action=="BUY" else "Bearish" if action=="SELL" else decision.get("bias","Neutral"),
        "action":action,"confidence":int(max(0,min(100,decision.get("confidence",0) or 0))),
        "setup_grade":decision.get("setup_grade","NO TRADE") if action!="WAIT" else "NO TRADE",
        "entry_zone":entry,"stop_loss":stop,"take_profit":target,"reward_risk":rr,
        "risk_budget_usd":risk_budget,"rationale":reason or "No validated trade.",
        "confirmations":decision.get("confirmations",[]),
        "invalidation":decision.get("invalidation","Close beyond the structural invalidation level."),
        "data_gaps":snapshot.get("data_quality",{}).get("gaps",[]),
        "risk_notes":["Position size is not calculated: broker contract size, pip/tick value, account currency, margin and spread are not verified.",
                      "Reference prices are not broker quotes. Reconfirm price, spread, slippage and session liquidity."]}
    return {"supervisor":decision_out,"agents":reports,
        "generated_at":datetime.now(timezone.utc).isoformat(),
        "disclaimer":"Research support only; no guaranteed edge, no automatic orders, and no substitute for backtesting or live broker verification."}
