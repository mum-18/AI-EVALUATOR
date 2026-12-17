"""
MacroPilot AI — Multi-Agent Institutional Trading Intelligence Terminal.
Primary Market: XAUUSD (Gold) | Forex, Commodities, Indices, Bonds & Crypto.
Deployment: Streamlit on Render (GitHub source) | AI: Groq API (openai/gpt-oss-120b).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backtest_engine import run_baseline_backtest
from calendar_engine import analyze_event_reaction, fetch_economic_calendar
from data_engine import (
    INSTRUMENT_MAP,
    RESOURCE_REGISTRY,
    TIMEFRAME_CONFIG,
    build_market_snapshot,
    fetch_ohlcv,
    get_mt5_connection_status,
    get_secret,
)
from gex_engine import fetch_gold_options_gex
from intermarket_engine import compute_intermarket_matrix
from macro_engine import build_macro_dashboard_bundle
from news_engine import fetch_news_bundle
from orderflow_engine import compute_volume_profile, fetch_cftc_cot_gold
from risk_engine import calculate_position_sizing, suggest_atr_levels
from smc_engine import analyze_smc
from workflow import (
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_WHISPER_MODEL,
    FinalTradeDecision,
    run_multi_agent_analysis,
    transcribe_audio_with_whisper,
)

# ---------------------------------------------------------------------------
# Page Config & Institutional Dark Terminal CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="MacroPilot AI — Institutional Trading Terminal",
    page_icon="🟡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
    --bg-main: #070b12;
    --bg-panel: #0e1522;
    --bg-card: #121b2b;
    --border-subtle: rgba(212, 175, 55, 0.22);
    --gold: #d4af37;
    --gold-soft: #f0d77d;
    --emerald: #10b981;
    --crimson: #ef4444;
    --amber: #f59e0b;
    --text-primary: #f1f5f9;
    --text-muted: #94a3b8;
}

.stApp {
    background: radial-gradient(circle at 12% 0%, #131e33 0%, #070b12 45%, #05080d 100%);
    color: var(--text-primary);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

section[data-testid="stSidebar"] {
    background: #0a101b;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}

.mp-hero {
    background: linear-gradient(135deg, rgba(18, 27, 43, 0.96) 0%, rgba(11, 16, 28, 0.98) 60%, rgba(212, 175, 55, 0.12) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
}

.mp-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--gold-soft);
    margin: 0;
}

.mp-subtitle {
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-top: 4px;
}

.mp-kpi {
    background: var(--bg-card);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 12px 14px;
    height: 100%;
}

.mp-kpi-label {
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
}

.mp-kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.22rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-top: 4px;
}

.mp-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    font-family: 'JetBrains Mono', monospace;
    margin-right: 4px;
}
.b-buy { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.45); }
.b-sell { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.45); }
.b-wait { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.45); }
.b-gold { background: rgba(212, 175, 55, 0.16); color: #f0d77d; border: 1px solid rgba(212, 175, 55, 0.42); }
.b-muted { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.30); }

.mp-ticket {
    background: linear-gradient(160deg, rgba(16, 25, 42, 0.98) 0%, rgba(10, 15, 25, 0.98) 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 14px;
}

.mp-agent-card {
    background: #0f1727;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}

div[data-testid="stTabs"] button {
    font-weight: 600;
    font-size: 0.86rem;
}
</style>
""",
    unsafe_allow_html=True,
)


def _badge_html(label: str, kind: str = "muted") -> str:
    return f'<span class="mp-badge b-{kind}">{label}</span>'


def _status_kind(status: str) -> str:
    s = status.upper()
    if s in ("LIVE", "BUY", "BULLISH", "BULLISH_GOLD", "OK"):
        return "buy"
    if s in ("SELL", "BEARISH", "BEARISH_GOLD", "ERROR"):
        return "sell"
    if s in ("DELAYED", "WAIT", "ESTIMATED", "HISTORICAL", "CACHED", "NEUTRAL"):
        return "wait"
    return "muted"


# ---------------------------------------------------------------------------
# Sidebar Controls & Credentials (No Hardcoded Secrets)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🟡 MacroPilot AI Controls")
    instrument_key = st.selectbox(
        "Primary Instrument",
        options=list(INSTRUMENT_MAP.keys()),
        index=0,
    )
    col_tf1, col_tf2 = st.columns(2)
    with col_tf1:
        ltf = st.selectbox("Execution TF", list(TIMEFRAME_CONFIG.keys()), index=1)  # 1h
    with col_tf2:
        htf = st.selectbox("HTF Bias TF", list(TIMEFRAME_CONFIG.keys()), index=3)  # 1d

    st.markdown("---")
    st.markdown("#### Chart Overlays (SMC / ICT)")
    show_ema = st.checkbox("EMA 20 / 50 / 200", value=True)
    show_vwap = st.checkbox("Session VWAP", value=True)
    show_fvg = st.checkbox("Fair Value Gaps (FVG)", value=True)
    show_ob = st.checkbox("Order Blocks & Breakers", value=True)
    show_bos = st.checkbox("BOS / CHoCH / MSS", value=True)
    show_sweeps = st.checkbox("Liquidity Sweeps", value=True)
    show_vp_lines = st.checkbox("POC / VAH / VAL Levels", value=True)
    show_eq = st.checkbox("Dealing Range Equilibrium", value=True)

    st.markdown("---")
    st.markdown("#### Groq AI Configuration")
    env_groq = get_secret("GROQ_API_KEY")
    user_groq_key = st.text_input(
        "Groq API Key (optional override)",
        value="",
        type="password",
        help="Store permanently in Render Env Vars or Streamlit Secrets as GROQ_API_KEY.",
    )
    groq_status_txt = "Configured (Env/Secret)" if env_groq else ("Session Override" if user_groq_key else "Missing (Deterministic Mode)")
    st.caption(f"GROQ_API_KEY: **{groq_status_txt}**")

    primary_model = st.selectbox(
        "Primary Supervisor Model",
        [DEFAULT_PRIMARY_MODEL, "openai/gpt-oss-20b", "llama-3.3-70b-versatile"],
        index=0,
    )
    fallback_model = st.selectbox(
        "Fast Worker / Fallback Model",
        [DEFAULT_FALLBACK_MODEL, DEFAULT_PRIMARY_MODEL, "llama-3.1-8b-instant"],
        index=0,
    )

    st.markdown("---")
    account_balance = st.number_input("Demo Account Balance ($)", min_value=100.0, value=10000.0, step=500.0)
    risk_pct = st.slider("Risk per Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)

    mt5_stat = get_mt5_connection_status()
    st.markdown("#### Execution Bridge")
    st.caption(f"MT5 Mode: **{mt5_stat['mode']}** — {mt5_stat['message']}")

    if st.button("🔄 Refresh All Market Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Load Verified Market Data & Quantitative Engines
# ---------------------------------------------------------------------------

with st.spinner("Loading verified market feeds & quantitative structure..."):
    df_ltf, prov_ltf = fetch_ohlcv(instrument_key, timeframe=ltf)
    df_htf, prov_htf = fetch_ohlcv(instrument_key, timeframe=htf)
    snap_ltf = build_market_snapshot(instrument_key, ltf, df_ltf, prov_ltf)
    smc_ltf = analyze_smc(df_ltf)
    smc_htf = analyze_smc(df_htf)
    macro_bundle = build_macro_dashboard_bundle()
    cal_bundle = fetch_economic_calendar()
    news_bundle = fetch_news_bundle(focus_keyword="gold" if "XAU" in instrument_key else instrument_key.split()[0])
    vp_ltf = compute_volume_profile(df_ltf, market_type=INSTRUMENT_MAP[instrument_key]["market_type"])
    cot_bundle = fetch_cftc_cot_gold()
    gex_bundle = fetch_gold_options_gex()
    inter_bundle = compute_intermarket_matrix()

# Baseline risk preview from ATR
atr_now = (smc_ltf.get("indicators") or {}).get("ATR14") or (snap_ltf.last_price * 0.005 if snap_ltf.last_price else 1.0)
base_dir = "SELL" if smc_htf.get("bias") == "BEARISH" else "BUY"
if snap_ltf.last_price:
    atr_lvls = suggest_atr_levels(snap_ltf.last_price, atr_now, direction=base_dir)
    risk_preview = calculate_position_sizing(
        instrument_key=instrument_key,
        account_balance=account_balance,
        risk_pct=risk_pct,
        entry_price=atr_lvls["entry"],
        stop_loss=atr_lvls["sl"],
        take_profit_1=atr_lvls["tp1"],
        take_profit_2=atr_lvls["tp2"],
        take_profit_3=atr_lvls["tp3"],
        direction=base_dir,
    )
else:
    risk_preview = {"valid": False, "reason": "No live/delayed price available"}


# ---------------------------------------------------------------------------
# Hero Header & Top KPI Ribbon
# ---------------------------------------------------------------------------

utc_now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
st.markdown(
    f"""
<div class="mp-hero">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
    <div>
      <div class="mp-title">MacroPilot AI · Institutional Trading Terminal</div>
      <div class="mp-subtitle">12-Agent Multi-Asset Intelligence · Primary: XAUUSD · Groq ({primary_model}) · Evidence-Gated WAIT Protocol</div>
    </div>
    <div>
      {_badge_html(prov_ltf.status.value, _status_kind(prov_ltf.status.value))}
      {_badge_html(prov_ltf.market_type, "gold")}
      {_badge_html("DEMO ONLY", "wait")}
      {_badge_html(utc_now_str, "muted")}
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5, k6 = st.columns(6)
price_disp = f"{snap_ltf.last_price:,.2f}" if snap_ltf.last_price else "UNAVAILABLE"
chg_disp = f"{snap_ltf.change_pct:+.2f}%" if snap_ltf.change_pct is not None else "—"
chg_color = "#34d399" if (snap_ltf.change_pct or 0) >= 0 else "#f87171"

with k1:
    st.markdown(f'<div class="mp-kpi"><div class="mp-kpi-label">{prov_ltf.symbol_used or instrument_key} ({ltf})</div><div class="mp-kpi-val">{price_disp}</div><div style="font-size:0.78rem;color:{chg_color};font-family:JetBrains Mono,monospace;">{chg_disp}</div></div>', unsafe_allow_html=True)
with k2:
    hb = smc_htf.get("bias", "N/A")
    st.markdown(f'<div class="mp-kpi"><div class="mp-kpi-label">HTF Bias ({htf})</div><div class="mp-kpi-val">{_badge_html(hb, _status_kind(hb))}</div><div style="font-size:0.74rem;color:#94a3b8;">{smc_htf.get("ema_regime", "")}</div></div>', unsafe_allow_html=True)
with k3:
    lb = smc_ltf.get("bias", "N/A")
    st.markdown(f'<div class="mp-kpi"><div class="mp-kpi-label">LTF Structure ({ltf})</div><div class="mp-kpi-val">{_badge_html(lb, _status_kind(lb))}</div><div style="font-size:0.74rem;color:#94a3b8;">Zone: {(smc_ltf.get("dealing_range") or {}).get("zone", "N/A")}</div></div>', unsafe_allow_html=True)
with k4:
    mb = macro_bundle.get("gold_macro_bias", "UNAVAILABLE")
    st.markdown(f'<div class="mp-kpi"><div class="mp-kpi-label">FRED Macro Bias</div><div class="mp-kpi-val">{_badge_html(mb.replace("_GOLD", ""), _status_kind(mb))}</div><div style="font-size:0.74rem;color:#94a3b8;">Score: {macro_bundle.get("gold_macro_score", 0):+d}/100</div></div>', unsafe_allow_html=True)
with k5:
    dfii = (macro_bundle.get("series") or {}).get("DFII10", {})
    ry_val = f"{dfii.get('latest'):.2f}%" if dfii.get("latest") is not None else "N/A"
    ry_d = f"{dfii.get('delta'):+.2f}%" if dfii.get("delta") is not None else ""
    st.markdown(f'<div class="mp-kpi"><div class="mp-kpi-label">US 10Y Real Yield</div><div class="mp-kpi-val">{ry_val}</div><div style="font-size:0.74rem;color:#94a3b8;">Δ {ry_d} (DFII10)</div></div>', unsafe_allow_html=True)
with k6:
    cot_latest = cot_bundle.get("latest") or {}
    cot_net = f"{cot_latest.get('spec_net', 0):+,}" if cot_latest else "N/A"
    st.markdown(f'<div class="mp-kpi"><div class="mp-kpi-label">CFTC COT Spec Net</div><div class="mp-kpi-val">{cot_net}</div><div style="font-size:0.74rem;color:#94a3b8;">Weekly {cot_latest.get("report_date", "N/A")}</div></div>', unsafe_allow_html=True)

if prov_ltf.notes:
    st.caption(f"ℹ️ **Instrument Note:** {prov_ltf.notes}")


# ---------------------------------------------------------------------------
# Plotly Institutional Multi-Pane Chart Builder
# ---------------------------------------------------------------------------

def build_smc_plotly_chart(df: pd.DataFrame, smc: Dict[str, Any], vp: Dict[str, Any], title: str) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.66, 0.17, 0.17],
        subplot_titles=(title, "RSI (14)", "MACD (12, 26, 9)"),
    )
    if df.empty:
        fig.update_layout(template="plotly_dark", height=520, paper_bgcolor="#0b101b", plot_bgcolor="#0b101b")
        return fig

    plot_df = df.tail(140)
    fig.add_trace(
        go.Candlestick(
            x=plot_df.index,
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="OHLC",
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    if show_ema:
        for col_name, color in [("EMA20", "#38bdf8"), ("EMA50", "#f59e0b"), ("EMA200", "#c084fc")]:
            if col_name in plot_df.columns:
                fig.add_trace(
                    go.Scatter(x=plot_df.index, y=plot_df[col_name], mode="lines", name=col_name, line=dict(width=1.4, color=color)),
                    row=1,
                    col=1,
                )

    if show_vwap and "VWAP" in plot_df.columns and plot_df["VWAP"].notna().any():
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df["VWAP"], mode="lines", name="VWAP", line=dict(width=1.5, color="#f0d77d", dash="dot")),
            row=1,
            col=1,
        )

    # Fair Value Gaps
    if show_fvg:
        for fvg in smc.get("fvgs", [])[-6:]:
            color = "rgba(16, 185, 129, 0.14)" if fvg["type"] == "BULL_FVG" else "rgba(239, 68, 68, 0.14)"
            border = "rgba(16, 185, 129, 0.45)" if fvg["type"] == "BULL_FVG" else "rgba(239, 68, 68, 0.45)"
            fig.add_shape(
                type="rect",
                x0=fvg["start_time"],
                x1=plot_df.index[-1],
                y0=fvg["bottom"],
                y1=fvg["top"],
                fillcolor=color,
                line=dict(color=border, width=1),
                row=1,
                col=1,
            )

    # Order Blocks
    if show_ob:
        for ob in smc.get("order_blocks", [])[-5:]:
            is_bull = "BULL" in ob["type"]
            fig.add_shape(
                type="rect",
                x0=ob["time"],
                x1=plot_df.index[-1],
                y0=ob["bottom"],
                y1=ob["top"],
                fillcolor="rgba(56, 189, 248, 0.10)" if is_bull else "rgba(245, 158, 11, 0.10)",
                line=dict(color="#38bdf8" if is_bull else "#f59e0b", width=1, dash="dash"),
                row=1,
                col=1,
            )

    # BOS / CHoCH markers
    if show_bos and smc.get("structure_events"):
        evts = [e for e in smc["structure_events"] if e["time"] >= plot_df.index[0]]
        if evts:
            fig.add_trace(
                go.Scatter(
                    x=[e["time"] for e in evts],
                    y=[e["price"] for e in evts],
                    mode="markers+text",
                    text=[e["label"] for e in evts],
                    textposition="top center",
                    textfont=dict(size=9, color="#f0d77d"),
                    marker=dict(symbol="diamond", size=7, color="#d4af37"),
                    name="BOS/CHoCH",
                ),
                row=1,
                col=1,
            )

    # Liquidity Sweeps
    if show_sweeps and smc.get("sweeps"):
        sw = [s for s in smc["sweeps"] if s["time"] >= plot_df.index[0]]
        if sw:
            fig.add_trace(
                go.Scatter(
                    x=[s["time"] for s in sw],
                    y=[s["price"] for s in sw],
                    mode="markers",
                    marker=dict(symbol="x", size=8, color="#fb7185"),
                    text=[s["label"] for s in sw],
                    name="Liquidity Sweep",
                ),
                row=1,
                col=1,
            )

    # POC / VAH / VAL
    if show_vp_lines and vp.get("poc"):
        fig.add_hline(y=vp["poc"], line_dash="solid", line_color="#d4af37", line_width=1.2, annotation_text="POC", row=1, col=1)
        fig.add_hline(y=vp["vah"], line_dash="dot", line_color="#94a3b8", line_width=1.0, annotation_text="VAH", row=1, col=1)
        fig.add_hline(y=vp["val"], line_dash="dot", line_color="#94a3b8", line_width=1.0, annotation_text="VAL", row=1, col=1)

    # Equilibrium
    if show_eq and (smc.get("dealing_range") or {}).get("equilibrium"):
        eq_val = smc["dealing_range"]["equilibrium"]
        fig.add_hline(y=eq_val, line_dash="dashdot", line_color="rgba(192,132,252,0.55)", line_width=1.0, annotation_text="EQ 50%", row=1, col=1)

    # RSI & MACD
    if "RSI14" in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["RSI14"], mode="lines", name="RSI14", line=dict(color="#38bdf8", width=1.4)), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="rgba(239,68,68,0.5)", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="rgba(16,185,129,0.5)", row=2, col=1)

    if "MACD" in plot_df.columns:
        hist_colors = ["#10b981" if v >= 0 else "#ef4444" for v in plot_df["MACD_HIST"].fillna(0)]
        fig.add_trace(go.Bar(x=plot_df.index, y=plot_df["MACD_HIST"], name="MACD Hist", marker_color=hist_colors), row=3, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["MACD"], mode="lines", name="MACD", line=dict(color="#f0d77d", width=1.2)), row=3, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["MACD_SIGNAL"], mode="lines", name="Signal", line=dict(color="#94a3b8", width=1.1)), row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=740,
        margin=dict(l=12, r=12, t=36, b=16),
        paper_bgcolor="#0b101b",
        plot_bgcolor="#0b101b",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.08)")
    return fig


# ---------------------------------------------------------------------------
# Main Workspace Tabs
# ---------------------------------------------------------------------------

tab_chart, tab_agents, tab_macro, tab_orderflow, tab_news, tab_risk, tab_registry = st.tabs(
    [
        "📊 SMC & Chart Terminal",
        "🧠 12-Agent Supervisor",
        "🌐 Macro & Intermarket",
        "📦 Order Flow, COT & GEX",
        "📰 Calendar & News",
        "🛡️ Risk, Backtest & Voice",
        "📋 Source Registry",
    ]
)

# --- TAB 1: CHART TERMINAL ---
with tab_chart:
    smc_df = smc_ltf.get("df", df_ltf)
    fig = build_smc_plotly_chart(smc_df, smc_ltf, vp_ltf, f"{instrument_key} — {ltf} Institutional SMC/ICT View")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Active Unmitigated FVGs**")
        if smc_ltf.get("fvgs"):
            st.dataframe(pd.DataFrame(smc_ltf["fvgs"])[["type", "bottom", "top", "mid"]], use_container_width=True, hide_index=True)
        else:
            st.caption("No active unmitigated FVGs in recent window.")
    with c2:
        st.markdown("**Order Blocks / Breakers**")
        if smc_ltf.get("order_blocks"):
            st.dataframe(pd.DataFrame(smc_ltf["order_blocks"])[["type", "bottom", "top", "broken"]], use_container_width=True, hide_index=True)
        else:
            st.caption("No recent Order Blocks detected.")
    with c3:
        st.markdown("**Key Structure Levels**")
        kl = smc_ltf.get("key_levels", {})
        dr = smc_ltf.get("dealing_range", {})
        idm = smc_ltf.get("inducement")
        st.write(f"- Resistance: `{kl.get('nearest_resistance', 'N/A')}`")
        st.write(f"- Support: `{kl.get('nearest_support', 'N/A')}`")
        st.write(f"- Equilibrium (50%): `{dr.get('equilibrium', 'N/A')}` ({dr.get('zone', 'N/A')})")
        st.write(f"- Inducement: `{idm['price'] if idm else 'None'}` ({idm['side'] if idm else 'N/A'})")
    with c4:
        st.markdown("**Recent Liquidity Sweeps**")
        if smc_ltf.get("sweeps"):
            st.dataframe(pd.DataFrame(smc_ltf["sweeps"])[["label", "level_swept", "price"]].tail(5), use_container_width=True, hide_index=True)
        else:
            st.caption("No recent stop-hunt sweeps detected.")

# --- TAB 2: 12-AGENT SUPERVISOR ---
with tab_agents:
    st.markdown("### Multi-Agent Institutional Analysis & CTO Trade Ticket")
    st.caption(
        "Each of the 11 specialist agents analyzes its verified data silo independently, followed by Agent 12 (Chief Trading Officer / Supervisor). "
        "If data is missing, stale, or contradictory, the Supervisor enforces a **WAIT** recommendation."
    )

    voice_ctx = st.session_state.get("whisper_transcript", "")
    if voice_ctx:
        st.info(f"🎙️ Active Voice Briefing Context attached: {voice_ctx[:220]}")

    run_btn = st.button("🚀 Run 12-Agent Institutional Analysis", type="primary", use_container_width=True)

    if run_btn:
        prog_bar = st.progress(0.0, text="Initializing multi-agent desk...")

        def _upd(pct: float, msg: str) -> None:
            prog_bar.progress(min(max(pct, 0.0), 1.0), text=msg)

        context_pack = {
            "snapshot": snap_ltf.model_dump(),
            "smc_htf": {k: v for k, v in smc_htf.items() if k != "df"},
            "smc_ltf": {k: v for k, v in smc_ltf.items() if k != "df"},
            "macro": {
                **{k: v for k, v in macro_bundle.items() if k != "series"},
                "series": {sk: {fk: fv for fk, fv in sv.items() if fk != "history"} for sk, sv in macro_bundle["series"].items()},
            },
            "calendar": cal_bundle,
            "news": news_bundle,
            "volume_profile": {k: v for k, v in vp_ltf.items() if k not in ("profile_df", "estimated_cvd_series")},
            "cot": cot_bundle,
            "gex": gex_bundle,
            "intermarket": {k: v for k, v in inter_bundle.items() if k != "matrix"},
            "risk_preview": risk_preview,
        }

        decision = run_multi_agent_analysis(
            context=context_pack,
            api_key_override=user_groq_key,
            primary_model=primary_model,
            fallback_model=fallback_model,
            voice_note_context=voice_ctx,
            progress_callback=_upd,
        )
        prog_bar.empty()
        st.session_state["last_decision"] = decision

    dec: FinalTradeDecision | None = st.session_state.get("last_decision")
    if dec:
        rec_kind = _status_kind(dec.recommendation)
        st.markdown(
            f"""
<div class="mp-ticket">
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
    <div>
      <span style="font-size:0.75rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.08em;">Agent 12 · Chief Trading Officer Decision</span>
      <div style="font-size:1.55rem;font-weight:700;margin-top:2px;">{_badge_html(dec.recommendation, rec_kind)} {dec.instrument}</div>
    </div>
    <div style="text-align:right;">
      <div style="font-family:JetBrains Mono,monospace;font-size:1.15rem;font-weight:700;color:#f0d77d;">Confidence: {dec.confidence_pct}%</div>
      <div style="font-size:0.74rem;color:#94a3b8;">Model: {dec.model_used} · {dec.timestamp_utc}</div>
    </div>
  </div>
  <hr style="border-color:rgba(148,163,184,0.16);margin:12px 0;">
  <p style="font-size:0.9rem;color:#e2e8f0;margin-bottom:0;">{dec.decision_rationale}</p>
</div>
""",
            unsafe_allow_html=True,
        )

        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Entry Zone", dec.entry_zone)
        t2.metric("Stop Loss", f"{dec.stop_loss:.2f}" if dec.stop_loss else "N/A")
        t3.metric("TP1", f"{dec.take_profit_1:.2f}" if dec.take_profit_1 else "N/A")
        t4.metric("TP2 / TP3", f"{dec.take_profit_2 or '—'} / {dec.take_profit_3 or '—'}")
        t5.metric("Risk / Reward", dec.risk_reward_ratio)

        sc1, sc2 = st.columns(2)
        with sc1:
            st.success(f"**Bullish Scenario:** {dec.bullish_scenario}")
        with sc2:
            st.error(f"**Bearish Scenario:** {dec.bearish_scenario}")

        with st.expander("Full 19-Point Institutional Assessment Breakdown", expanded=False):
            st.write(f"- **Data Status:** {dec.data_status_summary}")
            st.write(f"- **HTF Trend:** {dec.htf_trend}")
            st.write(f"- **LTF Structure:** {dec.ltf_structure}")
            st.write(f"- **Macro Bias:** {dec.macro_bias}")
            st.write(f"- **Economic Event Risk:** {dec.event_risk}")
            st.write(f"- **News / Geopolitical Risk:** {dec.news_geopolitical_risk}")
            st.write(f"- **Liquidity & Positioning:** {dec.liquidity_positioning}")
            st.write(f"- **Order Flow Confirmation:** {dec.orderflow_confirmation}")
            st.write(f"- **Options & GEX Confirmation:** {dec.options_gex_confirmation}")
            st.write(f"- **Key Support / Resistance:** `{dec.key_support}` / `{dec.key_resistance}`")
            st.write(f"- **Invalidation Level:** `{dec.invalidation_level}`")

        st.markdown("#### Independent Specialist Agent Outputs (Agents 1–11)")
        for ag in dec.agent_reports:
            with st.expander(f"Agent {ag.agent_id}: {ag.agent_name} — [{ag.stance}] · Conf {ag.confidence_pct}% · Data: {ag.data_status}"):
                st.caption(f"Role: {ag.role} | Model: `{ag.model_used}`")
                st.write(ag.raw_summary)
                if ag.key_findings:
                    st.markdown("**Key Findings:**")
                    for f_item in ag.key_findings:
                        st.write(f"- {f_item}")
                if ag.risks_or_gaps:
                    st.markdown("**Risks / Data Gaps:**")
                    for g_item in ag.risks_or_gaps:
                        st.write(f"- ⚠️ {g_item}")
    else:
        st.info("Click **Run 12-Agent Institutional Analysis** above to execute all specialist agents and synthesize a Supervisor decision.")

# --- TAB 3: MACRO & INTERMARKET ---
with tab_macro:
    st.markdown("### Official Macroeconomic Series (FRED + US Treasury Fiscal Data)")
    m_cols = st.columns(3)
    for idx, (sid, sdata) in enumerate(macro_bundle["series"].items()):
        with m_cols[idx % 3]:
            val = f"{sdata['latest']:.3f}" if sdata["latest"] is not None else "UNAVAILABLE"
            dlt = f"{sdata['delta']:+.3f}" if sdata["delta"] is not None else None
            st.metric(f"{sid} — {sdata['name']}", val, delta=dlt)
            st.caption(f"Status: {sdata['provenance'].get('status')} | Date: {sdata['provenance'].get('data_timestamp')} | Source: {sdata['provenance'].get('source_name')}")

    if macro_bundle.get("drivers"):
        st.markdown("**Quantitative Macro Drivers for Gold:**")
        for d in macro_bundle["drivers"]:
            st.write(f"- {d}")

    treas = macro_bundle.get("treasury", {})
    if treas.get("debt_to_penny"):
        debt = treas["debt_to_penny"]
        st.info(f"🏛️ **US Public Debt (Fiscal Data API, {debt['record_date']}):** ${debt['total_public_debt_usd']:,.0f}")

    st.markdown("### Intermarket Rolling Return Correlations")
    mat = inter_bundle.get("matrix", pd.DataFrame())
    if not mat.empty:
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=mat.values,
                x=list(mat.columns),
                y=list(mat.index),
                zmin=-1,
                zmax=1,
                colorscale="RdYlGn",
                text=mat.values,
                texttemplate="%{text:.2f}",
            )
        )
        fig_hm.update_layout(template="plotly_dark", height=440, paper_bgcolor="#0b101b", plot_bgcolor="#0b101b")
        st.plotly_chart(fig_hm, use_container_width=True)
        for rn in inter_bundle.get("regime_notes", []):
            st.write(f"- {rn}")
    else:
        st.warning("Intermarket correlation matrix unavailable.")

# --- TAB 4: ORDER FLOW, COT & GEX ---
with tab_orderflow:
    st.markdown("### Volume Profile & Order Flow Reality Check")
    if vp_ltf.get("profile_df") is not None and not vp_ltf["profile_df"].empty:
        pdf = vp_ltf["profile_df"]
        col_vp1, col_vp2 = st.columns([2, 1])
        with col_vp1:
            fig_vp = go.Figure(go.Bar(x=pdf["volume"], y=pdf["price"], orientation="h", marker_color="#d4af37", name="Volume"))
            fig_vp.add_hline(y=vp_ltf["poc"], line_color="#10b981", annotation_text=f"POC {vp_ltf['poc']}")
            fig_vp.update_layout(template="plotly_dark", height=360, title="Volume Profile (Proxy Bar Volume)", paper_bgcolor="#0b101b", plot_bgcolor="#0b101b")
            st.plotly_chart(fig_vp, use_container_width=True)
        with col_vp2:
            st.metric("POC", vp_ltf["poc"])
            st.metric("VAH (70%)", vp_ltf["vah"])
            st.metric("VAL (70%)", vp_ltf["val"])
            st.warning(f"⚠️ **Caveat:** {vp_ltf.get('caveat')}")
            st.caption(f"CVD Status: {vp_ltf.get('cvd_status')}")
            st.caption(f"DOM / Footprint: {vp_ltf.get('orderbook_footprint')}")
    else:
        st.warning(vp_ltf.get("reason", "Volume Profile unavailable for this instrument."))

    st.markdown("### Official CFTC Commitments of Traders — COMEX Gold Futures (Weekly)")
    if cot_bundle.get("rows"):
        cot_df = pd.DataFrame(cot_bundle["rows"]).sort_values("report_date")
        fig_cot = go.Figure()
        fig_cot.add_trace(go.Bar(x=cot_df["report_date"], y=cot_df["spec_net"], name="Non-Commercial (Large Specs) Net", marker_color="#10b981"))
        fig_cot.add_trace(go.Bar(x=cot_df["report_date"], y=cot_df["comm_net"], name="Commercial Hedgers Net", marker_color="#ef4444"))
        fig_cot.update_layout(template="plotly_dark", barmode="group", height=340, paper_bgcolor="#0b101b", plot_bgcolor="#0b101b")
        st.plotly_chart(fig_cot, use_container_width=True)
        st.caption(f"Source: {cot_bundle['provenance']['source_name']} | Status: {cot_bundle['provenance']['status']} | {cot_bundle['provenance']['delay_info']}")
    else:
        st.warning("CFTC COT data currently unavailable.")

    st.markdown("### Options & Gamma Exposure (GEX) Transparency")
    st.warning(f"**COMEX Gold Options (OG) GEX Status:** `{gex_bundle['comex_gold_gex_status']}` — {gex_bundle['reason']}")
    if gex_bundle.get("gld_etf_oi_proxy"):
        st.json(gex_bundle["gld_etf_oi_proxy"])

# --- TAB 5: CALENDAR & NEWS ---
with tab_news:
    st.markdown("### Economic Calendar & Release Reaction Analyzer")
    if cal_bundle.get("events"):
        st.dataframe(pd.DataFrame(cal_bundle["events"]), use_container_width=True, hide_index=True)
    else:
        st.info(cal_bundle["provenance"].get("validation_result", "Calendar API unavailable."))
        st.markdown("**Official / Manual Reference Calendars (ToS Compliant):**")
        for ref in cal_bundle.get("reference_links", []):
            st.markdown(f"- [{ref['name']}]({ref['url']}) ({ref['type']})")

    st.markdown("#### Before/After Release Reaction Analyzer")
    ev_ts_in = st.text_input("Event Timestamp (UTC ISO, e.g. 2026-12-10T13:30:00Z)", value="")
    ev_nm_in = st.text_input("Event Name", value="US CPI Release")
    if st.button("Measure Price Reaction") and ev_ts_in:
        react = analyze_event_reaction(df_ltf, ev_ts_in, ev_nm_in)
        st.json(react)

    st.markdown("### Financial & Geopolitical News Feed (Fed RSS + Finnhub + GDELT)")
    if news_bundle.get("articles"):
        for art in news_bundle["articles"][:18]:
            sev_kind = "sell" if art["severity"] == "HIGH" else ("wait" if art["severity"] == "MEDIUM" else "muted")
            imp_kind = "buy" if "BULL" in art["gold_impact"] else ("sell" if "BEAR" in art["gold_impact"] else "muted")
            st.markdown(
                f"{_badge_html(art['severity'], sev_kind)} {_badge_html(art['gold_impact'], imp_kind)} "
                f"**[{art['title']}]({art['url']})**  \n"
                f"<span style='font-size:0.76rem;color:#94a3b8;'>{art['source']} · {art['provider']} · {art['published']}</span>",
                unsafe_allow_html=True,
            )
    else:
        st.warning("No news headlines returned at this moment.")

# --- TAB 6: RISK, BACKTEST & VOICE ---
with tab_risk:
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.markdown("### Institutional Position Size Calculator")
        default_e = float(snap_ltf.last_price or 2650.0)
        rc_dir = st.selectbox("Direction", ["BUY", "SELL"], index=0 if base_dir == "BUY" else 1)
        rc_entry = st.number_input("Entry Price", value=round(default_e, 2))
        rc_sl = st.number_input("Stop Loss", value=round(default_e - atr_now * 1.5 if rc_dir == "BUY" else default_e + atr_now * 1.5, 2))
        rc_tp1 = st.number_input("Take Profit 1", value=round(default_e + atr_now * 2.5 if rc_dir == "BUY" else default_e - atr_now * 2.5, 2))
        sizing = calculate_position_sizing(instrument_key, account_balance, risk_pct, rc_entry, rc_sl, rc_tp1, direction=rc_dir)
        if sizing.get("valid"):
            st.success(f"Suggested Lot Size: **{sizing['suggested_lots']} lots** | Risk: **${sizing['risk_usd']:,.2f}** | R:R: **1:{sizing['rr_tp1']}**")
            for w in sizing.get("guardrail_warnings", []):
                st.warning(w)
            st.json(sizing["mt5_demo_order_preview"])
        else:
            st.error(sizing.get("reason"))

    with col_r2:
        st.markdown("### Voice Macro Briefing (Groq Whisper Large V3 Turbo)")
        st.caption(f"Upload an audio trading note (.wav, .mp3, .m4a) to transcribe via `{DEFAULT_WHISPER_MODEL}` and attach to the 12-Agent Supervisor.")
        audio_file = st.file_uploader("Upload Audio Note", type=["wav", "mp3", "m4a", "ogg"])
        if audio_file and st.button("Transcribe Audio Briefing"):
            with st.spinner("Transcribing with Groq Whisper..."):
                res = transcribe_audio_with_whisper(audio_file.read(), filename=audio_file.name, api_key_override=user_groq_key)
                if res.get("ok"):
                    st.session_state["whisper_transcript"] = res["text"]
                    st.success(f"Transcribed ({res['model']}):")
                    st.write(res["text"])
                else:
                    st.error(res.get("error"))

    st.markdown("### Vectorized Strategy Backtest Lab (EMA + RSI No-Lookahead)")
    bt_col1, bt_col2, bt_col3 = st.columns(3)
    with bt_col1:
        bt_fast = st.number_input("Fast EMA", 5, 50, 20)
    with bt_col2:
        bt_slow = st.number_input("Slow EMA", 15, 200, 50)
    with bt_col3:
        bt_fee = st.number_input("Fee/Slippage (bps)", 0.0, 20.0, 2.0)

    bt_res = run_baseline_backtest(df_ltf, initial_capital=account_balance, fee_bps=bt_fee, fast_ema=bt_fast, slow_ema=bt_slow)
    if bt_res.get("status") == "OK":
        bm = bt_res["metrics"]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Strategy Return", f"{bm['total_return_pct']:+.2f}%")
        m2.metric("Buy & Hold", f"{bm['buy_hold_return_pct']:+.2f}%")
        m3.metric("Max Drawdown", f"{bm['max_drawdown_pct']:.2f}%")
        m4.metric("Sharpe (approx)", f"{bm['sharpe_approx']:.2f}")
        m5.metric("Profit Factor", f"{bm['profit_factor']:.2f}")
        cdf = bt_res["curve_df"]
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(x=cdf.index, y=cdf["equity"], name="Strategy Equity", line=dict(color="#10b981", width=2)))
        fig_eq.add_trace(go.Scatter(x=cdf.index, y=cdf["bh_equity"], name="Buy & Hold", line=dict(color="#94a3b8", dash="dash")))
        fig_eq.update_layout(template="plotly_dark", height=320, paper_bgcolor="#0b101b", plot_bgcolor="#0b101b")
        st.plotly_chart(fig_eq, use_container_width=True)
        st.caption(bt_res["caveat"])
    else:
        st.warning(bt_res.get("reason", "Insufficient bars for backtest."))

# --- TAB 7: SOURCE REGISTRY & PROVENANCE ---
with tab_registry:
    st.markdown("### Active Session Data Provenance")
    prov_rows = [
        prov_ltf.model_dump(),
        prov_htf.model_dump(),
        cal_bundle["provenance"],
        news_bundle["provenance"],
        cot_bundle["provenance"],
        gex_bundle["provenance"],
        inter_bundle["provenance"],
        macro_bundle["treasury"]["provenance"],
    ]
    st.dataframe(pd.DataFrame(prov_rows)[["source_name", "instrument", "market_type", "status", "data_timestamp", "delay_info", "reliability", "validation_result"]], use_container_width=True, hide_index=True)

    st.markdown("### Audited Resource Registry (Free APIs vs Manual UI Only)")
    st.dataframe(pd.DataFrame(RESOURCE_REGISTRY), use_container_width=True, hide_index=True)
