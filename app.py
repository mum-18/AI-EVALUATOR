import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, timezone
from workflow import (
    fetch_market_data, build_market_snapshot, run_multi_agent_workflow,
    fetch_news, get_groq_models, instrument_catalog
)

st.set_page_config(page_title="AURELIUS | Institutional Research Desk", page_icon="◆", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Manrope',sans-serif;}
.stApp {background:radial-gradient(ellipse at 10% 0%, #122b36 0%, #08131d 40%, #071019 100%); color:#e7f0f4;}
[data-testid="stSidebar"] {background:#0b1822;border-right:1px solid #1d3542;}
h1,h2,h3 {color:#eef7f7; letter-spacing:-.04em;}
.eyebrow {font-family:'DM Mono';font-size:11px;letter-spacing:.18em;color:#63d6bd;text-transform:uppercase;}
.hero {padding:24px 27px;border:1px solid #254451;border-radius:18px;background:linear-gradient(120deg,rgba(22,54,66,.9),rgba(11,25,37,.86));margin-bottom:18px;}
.hero-title {font-size:36px;font-weight:800;letter-spacing:-.06em;color:#f2f8f8;}
.hero-sub {color:#9bb4bf;font-size:13px;margin-top:5px;}
.metric {background:rgba(17,38,50,.78);border:1px solid #25414d;border-radius:14px;padding:15px 17px;min-height:91px;}
.metric-label {font-family:'DM Mono';font-size:10px;color:#8aa6b2;letter-spacing:.13em;text-transform:uppercase;}
.metric-value {font-size:22px;font-weight:800;color:#e9f6f4;margin-top:7px;}
.agent {background:rgba(14,31,42,.8);border:1px solid #223d49;border-radius:12px;padding:13px 15px;margin:7px 0;}
.agent-name {font-weight:800;color:#d9f2ed;}
.agent-body {color:#b5c7ce;font-size:12px;margin-top:6px;}
.stButton>button {background:linear-gradient(90deg,#39b99f,#5ed8b8);color:#06201e;border:0;border-radius:10px;font-weight:800;padding:.65rem 1.1rem;}
.stButton>button:hover {background:#8be6cf;color:#061a1b;}
hr {border-color:#203a46;}
</style>
""", unsafe_allow_html=True)

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

with st.sidebar:
    st.markdown('<div class="eyebrow">AURELIUS / CONTROL ROOM</div>', unsafe_allow_html=True)
    st.markdown("### Desk configuration")
    groq_key = st.text_input("Groq API key", type="password", value=os.getenv("GROQ_API_KEY",""))
    model_options = ["openai/gpt-oss-120b","openai/gpt-oss-20b","llama-3.3-70b-versatile","llama-3.1-8b-instant"]
    model = st.selectbox("Agent model",model_options,index=0)
    if st.button("Refresh available models",use_container_width=True):
        if groq_key:
            try:
                st.session_state.available_models=get_groq_models(groq_key)
                st.success(f"Found {len(st.session_state.available_models)} models.")
            except Exception as exc: st.error(str(exc))
        else: st.warning("Enter the Groq key.")
    if st.session_state.get("available_models"):
        st.caption("API model IDs: "+", ".join(st.session_state.available_models[:15]))
    st.divider()
    catalog=instrument_catalog()
    instrument=st.selectbox("Instrument",list(catalog.keys()),index=0)
    interval=st.selectbox("Execution timeframe",["15m","30m","1h","4h","1d"],index=2)
    lookback=st.selectbox("History window",["1mo","3mo","6mo","1y","2y"],index=2)
    higher_tf=st.selectbox("Higher timeframe",["1d","4h","1h"],index=0)
    risk_pct=st.slider("Risk budget (%)",0.1,1.5,0.5,0.1)
    account_size=st.number_input("Reference account equity (USD)",min_value=100.0,value=10000.0,step=500.0)
    rr_min=st.selectbox("Minimum reward:risk",[1.5,2.0,2.5,3.0],index=2)
    st.divider()
    fred_key=st.text_input("FRED API key (optional)",type="password")
    st.caption("GEX / DIX / COT / order-flow are not included in free candle feeds. Only enter independently sourced readings.")
    gex=st.text_area("Verified GEX notes (optional)",height=60)
    dix=st.text_input("Verified DIX reading (optional)")
    flow=st.text_area("Order-flow / COT / footprint notes (optional)",height=75)
    st.caption("No broker connection. Do not enter broker passwords or API trading secrets.")

st.markdown("""
<div class="hero">
 <div class="eyebrow">MULTI-AGENT INTELLIGENCE / FX • GOLD • COMMODITIES • MACRO</div>
 <div class="hero-title">AURELIUS <span style="color:#55d1b3">RESEARCH DESK</span></div>
 <div class="hero-sub">Independent specialists • Deterministic technical engine • Risk-gated supervisor</div>
</div>
""",unsafe_allow_html=True)

cols=st.columns(4)
for col,label,value in zip(cols,["SPECIALISTS","DATA POLICY","DECISION ENGINE","EXECUTION"],["6 INDEPENDENT AGENTS","SOURCE-AWARE","RULES + AI REVIEW","MANUAL ONLY"]):
    with col:
        st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',unsafe_allow_html=True)

st.write("")
left,right=st.columns([1.55,1])
with left:
    st.markdown("#### Live market workspace")
    if st.button("RUN FULL RESEARCH WORKFLOW",type="primary",use_container_width=True):
        if not groq_key:
            st.error("Enter your Groq API key.")
        else:
            with st.spinner("Downloading price and macro data, auditing freshness, running six specialists in parallel, then validating the supervisor decision..."):
                try:
                    raw=fetch_market_data(catalog[instrument],interval,lookback,higher_tf,fred_api_key=fred_key or None)
                    snapshot=build_market_snapshot(raw,instrument,interval,higher_tf,min_rr=rr_min)
                    news=fetch_news(instrument,max_items=12)
                    extras={"gex":gex or None,"dix":dix or None,"orderflow":flow or None}
                    result=run_multi_agent_workflow(groq_key,model,snapshot,news,extras,risk_pct,account_size,rr_min)
                    st.session_state.analysis_result={"snapshot":snapshot,"result":result,"news":news,"raw":raw}
                except Exception as exc:
                    st.exception(exc)
    pack=st.session_state.analysis_result
    if pack:
        df=pack["raw"]["execution"]
        fig=go.Figure(data=[go.Candlestick(x=df.index,open=df.Open,high=df.High,low=df.Low,close=df.Close,name=instrument)])
        tech=pack["snapshot"]["technical"]
        for key,color in [("ema20","#57d6ba"),("ema50","#e5b85c"),("ema200","#a88ee8")]:
            span=int(key.replace("ema",""))
            series=df.Close.ewm(span=span,adjust=False).mean()
            fig.add_trace(go.Scatter(x=df.index,y=series,name=key.upper(),line=dict(width=1,color=color)))
        fig.update_layout(template="plotly_dark",height=470,margin=dict(l=5,r=5,t=15,b=5),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(8,20,29,.7)",xaxis_rangeslider_visible=False)
        fig.update_xaxes(gridcolor="#1d3541");fig.update_yaxes(gridcolor="#1d3541")
        st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Price source: {pack['snapshot']['data_quality']['price_source']} • Last bar: {tech['data_timestamp']}")
        st.markdown("#### Deterministic technical evidence")
        a,b,c,d=st.columns(4)
        for col,(label,val) in zip([a,b,c,d],[("RSI 14",round(tech["rsi14"],2)),("ATR 14",round(tech["atr14"],5)),("ADX",tech["adx"].get("adx")),("CONFLUENCE",f"{tech['confluence']['long_score']} / {tech['confluence']['short_score']}")]):
            with col: st.metric(label,val)
        st.json({"structure":tech["execution_structure"],"higher_timeframe":tech["higher_timeframe_structure"],
                 "FVG candidates":tech["fvg_candidates"][-5:],"OB candidates":tech["order_block_candidates"][-5:],
                 "liquidity sweeps":tech["liquidity_sweep_candidates"],"dealing range":tech["dealing_range_50"],
                 "candidate plans":tech["candidate_reference_plans"]},expanded=False)
        st.markdown("#### Data quality audit")
        st.json(pack["snapshot"]["data_quality"],expanded=False)
    else:
        st.info("Select your market and timeframe, then run the research workflow. No trade setup is generated until the deterministic data and confluence gates pass.")

with right:
    st.markdown("#### Specialist network")
    roles=[
        ("01 / STRUCTURE","Trend, BOS, CHoCH, multi-timeframe alignment"),
        ("02 / SMC + ICT","Liquidity, FVG, OB, premium / discount"),
        ("03 / MACRO","DXY, yields, VIX, equity and commodity context"),
        ("04 / NEWS","Central-bank and market headlines"),
        ("05 / QUANT RISK","ATR, invalidation, risk budget, R multiple"),
        ("06 / DATA AUDITOR","Freshness, source provenance, missing feeds")
    ]
    for name,desc in roles:
        st.markdown(f'<div class="agent"><div class="agent-name">{name}</div><div class="agent-body">{desc}</div></div>',unsafe_allow_html=True)

st.divider()
st.markdown("#### Supervisor decision")
if pack:
    decision=pack["result"]["supervisor"]
    cols=st.columns(4)
    for col,(label,value) in zip(cols,[("BIAS",decision.get("bias")),("ACTION",decision.get("action")),("CONFIDENCE",decision.get("confidence")),("SETUP GRADE",decision.get("setup_grade"))]):
        with col:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>',unsafe_allow_html=True)
    if decision.get("action") in ("BUY","SELL"):
        cols=st.columns(4)
        for col,(label,value) in zip(cols,[("ENTRY",decision.get("entry_zone")),("STOP LOSS",decision.get("stop_loss")),("TAKE PROFIT",decision.get("take_profit")),("REWARD : RISK",decision.get("reward_risk"))]):
            with col:
                st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value" style="font-size:17px">{value}</div></div>',unsafe_allow_html=True)
    st.write(decision.get("rationale"))
    st.write("**Confirmations:**",decision.get("confirmations",[]))
    st.write("**Invalidation:**",decision.get("invalidation"))
    st.write("**Data gaps:**",decision.get("data_gaps",[]))
    st.write("**Risk notes:**",decision.get("risk_notes",[]))
    for agent in pack["result"]["agents"]:
        with st.expander(f"{agent['agent']} — {agent['status']}"):
            st.write(agent["analysis"])
    with st.expander("News headlines"):
        st.json(pack["news"])
else:
    st.caption("No analysis in this session.")

st.divider()
st.markdown("""
#### Data integrations: what is and is not included

- **Price candles:** Yahoo Finance/yfinance proxies. Not guaranteed real-time, exchange-grade or broker executable.
- **Macro:** Yahoo proxy series plus optional FRED DGS10, DFF, broad trade-weighted USD and VIX series.
- **News:** public RSS headlines. Not a complete real-time newswire or economic calendar.
- **GEX / DIX:** require options analytics / dark-pool data vendors and relevant underlying instruments. Manual notes are context only.
- **COT:** requires CFTC positioning data mapping by futures contract; it is weekly and not an intraday entry trigger.
- **Order flow:** requires exchange/broker depth, trades, footprint or volume-delta feeds. Candle volume is not order flow.
- **Trade sizing:** intentionally not converted to lots/contracts until broker-specific tick value, contract size, account currency, margin and spread are known.
- **Validation:** backtest with point-in-time data, bid/ask spread, commissions, swaps, slippage and out-of-sample walk-forward periods before paper/live use.
""")
st.warning("AI-generated analysis is probabilistic and may be wrong. A BUY/SELL label is not a promise of profit or a recommendation to trade. Verify all prices and risk with your broker.")
st.caption(f"Session: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} • AURELIUS research software")
