"""
Institutional Multi-Agent Trading Intelligence
Streamlit front end for Forex, Gold and commodity research.
Run locally: streamlit run app.py
"""
import os
import json
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from workflow import (
    fetch_market_data, analyse_market, run_multi_agent_workflow,
    get_market_news, validate_and_build_trade_plan, available_models,
)

st.set_page_config(
    page_title="AURUM | Multi-Agent Trading Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: radial-gradient(ellipse at 10% 0%, #152b3b 0%, #0a111b 42%, #080d15 100%); }
section[data-testid="stSidebar"] { background: #0c1723; border-right: 1px solid #233548; }
.block-container { padding-top: 1.4rem; max-width: 1600px; }
.hero { padding: 22px 26px; border: 1px solid #29445a; border-radius: 18px;
        background: linear-gradient(115deg, rgba(22,48,67,.96), rgba(12,22,35,.96)); }
.hero-kicker { color:#6ee7c2; font-size:11px; letter-spacing:2px; font-weight:800; }
.hero-title { color:#f4f8fb; font-size:32px; font-weight:800; margin:5px 0; }
.hero-sub { color:#9eb2c3; font-size:13px; }
.metric-card { background:#101e2c; border:1px solid #263c50; border-radius:13px; padding:15px; }
.metric-label { color:#8da5b8; font-size:11px; text-transform:uppercase; letter-spacing:1px; }
.metric-value { color:#f4f8fb; font-size:23px; font-weight:800; margin-top:5px; }
.agent-card { background:#101e2c; border:1px solid #263c50; border-radius:12px; padding:13px; min-height:112px; }
.agent-name { color:#eaf2f8; font-weight:800; font-size:13px; }
.agent-detail { color:#94aabd; font-size:12px; margin-top:7px; }
.small-note { color:#91a8ba; font-size:11px; }
div[data-testid="stMetric"] { background:#101e2c; border:1px solid #263c50; padding:12px; border-radius:12px; }
.stButton>button { border-radius:10px; font-weight:800; min-height:44px; }
</style>
""", unsafe_allow_html=True)


def _get_secret(name):
    try:
        return st.secrets.get(name, os.getenv(name, ""))
    except Exception:
        return os.getenv(name, "")

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

with st.sidebar:
    st.markdown("## ⚙️ Control Room")
    st.caption("DATA • MODELS • RISK • EXECUTION")
    groq_key = st.text_input(
        "Groq API key", type="password",
        value=_get_secret("GROQ_API_KEY"),
        help="Use Streamlit secrets or Render environment variables in production.",
    )
    model_options = available_models()
    selected_model = st.selectbox(
        "Primary reasoning model",
        model_options,
        index=0,
        help="Models and availability depend on your Groq account. The app falls back to other configured models when possible.",
    )
    st.divider()
    st.markdown("### Market configuration")
    instrument = st.selectbox("Instrument", [
        "XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD",
        "NZDUSD", "USDCHF", "XAGUSD", "WTI", "BRENT", "NATGAS",
    ], index=0)
    timeframe = st.selectbox("Timeframe", ["5m", "15m", "30m", "1h", "4h", "1d"], index=3)
    period = st.selectbox("Historical window", ["5d", "1mo", "3mo", "6mo", "1y"], index=2)
    st.divider()
    st.markdown("### Risk parameters")
    account_balance = st.number_input("Account balance (USD)", min_value=100.0, value=10000.0, step=500.0)
    risk_pct = st.slider("Risk per trade (%)", 0.1, 2.0, 0.5, 0.1)
    rr_target = st.select_slider("Minimum target R:R", options=[1.5, 2.0, 2.5, 3.0, 4.0], value=3.0)
    st.caption("Live spread filtering is disabled because this data feed does not provide broker bid/ask quotes.")
    st.divider()
    st.markdown("### Optional data providers")
    finnhub_key = st.text_input("Finnhub API key (news)", type="password", value=_get_secret("FINNHUB_API_KEY"))
    fred_key = st.text_input("FRED API key (macro data)", type="password", value=_get_secret("FRED_API_KEY"))
    st.caption("Optional keys improve data coverage. Never paste keys into source code or GitHub.")

symbol_map = {
    "XAUUSD": "GC=F", "XAGUSD": "SI=F", "WTI": "CL=F", "BRENT": "BZ=F",
    "NATGAS": "NG=F", "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X", "AUDUSD": "AUDUSD=X", "USDCAD": "CAD=X",
    "NZDUSD": "NZDUSD=X", "USDCHF": "CHF=X",
}
ticker = symbol_map[instrument]

st.markdown("""
<div class="hero">
 <div class="hero-kicker">AURUM INTELLIGENCE • MULTI-AGENT MARKET LAB</div>
 <div class="hero-title">Institutional Trading Intelligence</div>
 <div class="hero-sub">Independent specialist agents • Quantitative validation • Evidence-led trade planning</div>
</div>
""", unsafe_allow_html=True)
st.write("")

col_a, col_b, col_c, col_d = st.columns(4)
with col_a:
    st.metric("Instrument", instrument)
with col_b:
    st.metric("Analysis timeframe", timeframe)
with col_c:
    st.metric("Risk per trade", f"{risk_pct:.1f}%")
with col_d:
    st.metric("Target R:R", f"1:{rr_target:g}")

left, right = st.columns([1.55, 1], gap="large")
with left:
    st.subheader("Market workspace")
    st.caption(f"Market data symbol: {ticker} • Data provider: Yahoo Finance (may be delayed or incomplete)")
    uploaded = st.file_uploader("Optional: upload your own OHLCV CSV", type=["csv"])
    run_button = st.button("🚀 RUN INSTITUTIONAL ANALYSIS", type="primary", use_container_width=True)

with right:
    st.subheader("Agent deployment")
    agents = [
        ("01 · Technical Structure", "Trend, EMA, RSI, ATR, BOS / CHoCH"),
        ("02 · SMC / ICT", "FVG, order-block candidates, liquidity sweeps"),
        ("03 · Institutional Context", "Volume, range, positioning limitations"),
        ("04 · Macro Fundamentals", "Rates, USD, macro drivers"),
        ("05 · News & Sentiment", "Headlines and risk-on / risk-off context"),
        ("06 · Reversal Specialist", "Exhaustion, failed breaks, reversal evidence"),
        ("07 · Risk Manager", "Invalidation, stop, targets, sizing"),
        ("08 · Data Validator", "Freshness, missing fields, evidence quality"),
    ]
    grid = st.columns(2)
    for i, (name, detail) in enumerate(agents):
        with grid[i % 2]:
            st.markdown(f'<div class="agent-card"><div class="agent-name">{name}</div><div class="agent-detail">{detail}</div></div>', unsafe_allow_html=True)

if run_button:
    if not groq_key:
        st.error("Add your Groq API key in the sidebar before running the AI workflow.")
    else:
        try:
            with st.spinner("Loading market data and calculating quantitative features..."):
                if uploaded is not None:
                    raw = pd.read_csv(uploaded)
                    raw.columns = [str(c).strip().lower() for c in raw.columns]
                    required = {"open", "high", "low", "close"}
                    if not required.issubset(raw.columns):
                        raise ValueError("CSV must contain open, high, low and close columns. Volume is optional.")
                    if "volume" not in raw.columns:
                        raw["volume"] = 0
                    if "datetime" in raw.columns:
                        raw["datetime"] = pd.to_datetime(raw["datetime"], errors="coerce")
                        raw = raw.set_index("datetime")
                    elif "date" in raw.columns:
                        raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
                        raw = raw.set_index("date")
                    else:
                        raw.index = pd.RangeIndex(len(raw), name="bar")
                    df = raw[["open", "high", "low", "close", "volume"]].apply(pd.to_numeric, errors="coerce")
                    df = df.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["open", "high", "low", "close"])
                    df = df[(df["open"] > 0) & (df["high"] > 0) & (df["low"] > 0) & (df["close"] > 0)]
                    df = df[df["high"] >= df["low"]]
                    if isinstance(df.index, pd.DatetimeIndex):
                        df = df[~df.index.isna()].sort_index()
                    data_status = "USER UPLOAD • USER-SUPPLIED DATA"
                else:
                    df, data_status = fetch_market_data(ticker, timeframe, period)
                if df is None or len(df) < 40:
                    raise ValueError("Insufficient market history. Select a longer period/timeframe or upload at least 40 OHLCV rows.")
                snapshot = analyse_market(df, instrument, timeframe)
                news = get_market_news(instrument, finnhub_key)
            with st.spinner("Specialist agents are independently analysing the market; supervisor is validating their findings..."):
                agent_reports = run_multi_agent_workflow(
                    groq_key=groq_key, model=selected_model, snapshot=snapshot,
                    news=news, fred_key=fred_key,
                )
                plan = validate_and_build_trade_plan(
                    snapshot=snapshot, agent_reports=agent_reports,
                    balance=account_balance, risk_pct=risk_pct,
                    rr_target=rr_target, instrument=instrument,
                )
                st.session_state.analysis_result = {
                    "df": df, "snapshot": snapshot, "reports": agent_reports,
                    "plan": plan, "news": news, "status": data_status,
                    "instrument": instrument, "timeframe": timeframe,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
        except Exception as exc:
            st.error(f"Analysis could not be completed: {exc}")

result = st.session_state.analysis_result
if result:
    snap = result["snapshot"]
    plan = result["plan"]
    st.divider()
    st.subheader("Market structure & price action")
    chart = go.Figure(data=[go.Candlestick(
        x=result["df"].index, open=result["df"]["open"], high=result["df"]["high"],
        low=result["df"]["low"], close=result["df"]["close"], name=instrument
    )])
    chart.update_layout(
        template="plotly_dark", height=470, margin=dict(l=10,r=10,t=25,b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(10,20,30,0.6)",
        xaxis_rangeslider_visible=False, legend=dict(orientation="h"),
    )
    if snap.get("ema_20") is not None:
        chart.add_trace(go.Scatter(x=result["df"].index, y=snap.get("ema20_series"), name="EMA 20", line=dict(width=1.5)))
        chart.add_trace(go.Scatter(x=result["df"].index, y=snap.get("ema50_series"), name="EMA 50", line=dict(width=1.5)))
    st.plotly_chart(chart, use_container_width=True)
    st.caption(f"Source status: {result['status']} • Retrieved {result['timestamp']} • Yahoo Finance is not an exchange-grade execution feed.")

    st.subheader("Supervisor decision")
    decision = plan.get("decision", "WAIT")
    badge_color = "🟢" if decision == "BUY" else ("🔴" if decision == "SELL" else "🟡")
    st.markdown(f"### {badge_color} {decision}")
    st.write(plan.get("summary", "No validated trade setup."))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Reference price", f"{snap.get('last_close', 0):,.5f}")
    m2.metric("Entry", _fmt(plan.get("entry")))
    m3.metric("Stop loss", _fmt(plan.get("stop_loss")))
    m4.metric("Take profit", _fmt(plan.get("take_profit")))
    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Risk / trade", f"${plan.get('risk_amount', 0):,.2f}")
    m6.metric("Position size", "Broker specs needed")
    m7.metric("Planned R:R", plan.get("rr", "—"))
    m8.metric("Confidence", f"{plan.get('confidence', 0)} / 100")
    votes = plan.get("agent_votes", {})
    st.caption(f"Independent directional votes: {votes.get('bullish', 0)} bullish / {votes.get('bearish', 0)} bearish • Quality reports: {votes.get('available_quality_reports', 0)}")
    st.info(f"**Invalidation:** {plan.get('invalidation', 'Not established')}  \n**Execution status:** {plan.get('execution_status', 'RESEARCH ONLY')}  \n**Position sizing:** {plan.get('position_size', 'Not calculated')}")
    if plan.get("warnings"):
        with st.expander("Risk and data warnings", expanded=True):
            for warning in plan["warnings"]:
                st.warning(warning)

    st.subheader("Independent agent findings")
    reports = result["reports"]
    for key, report in reports.items():
        with st.expander(report.get("agent", key), expanded=(key == "supervisor")):
            st.markdown(report.get("analysis", "No report returned."))
            if report.get("bias"):
                st.caption(f"Agent bias: {report['bias']} • Evidence quality: {report.get('evidence_quality', 'Unrated')}")
            if report.get("limitations"):
                st.caption("Limitations: " + str(report["limitations"]))

    with st.expander("Quantitative diagnostics"):
        clean = {k: v for k, v in snap.items() if not k.endswith("_series")}
        st.json(clean)
    with st.expander("News headlines"):
        if result["news"]:
            for item in result["news"]:
                st.markdown(f"- **{item.get('headline','Headline unavailable')}** — {item.get('source','Unknown source')}")
        else:
            st.caption("No news provider data available. News analysis is limited.")
    st.download_button(
        "⬇️ Download complete analysis (JSON)",
        data=json.dumps({"snapshot": {k:v for k,v in snap.items() if not k.endswith("_series")},
                         "reports": reports, "plan": plan, "news": result["news"]}, indent=2, default=str),
        file_name=f"{result['instrument']}_trading_analysis.json",
        mime="application/json",
    )

st.divider()
st.markdown("""
<div class="small-note">
RESEARCH / DECISION SUPPORT ONLY — No broker connection, live order execution, or guaranteed signal accuracy.
Yahoo Finance data can be delayed, revised, sparse, or unavailable for some instruments and intervals.
SMC / ICT labels are algorithmic approximations, not verified institutional order-flow data.
Validate spreads, contract specifications, tick values, slippage, and position size with your broker before any trade.
</div>
""", unsafe_allow_html=True)

