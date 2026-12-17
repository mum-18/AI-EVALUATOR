import html, os, time
import pandas as pd, plotly.graph_objects as go, streamlit as st
import workflow as wf

st.set_page_config(page_title="MacroPilot AI", page_icon="🧭", layout="wide")
GOLD, UP, DOWN, INK, PANEL = "#E8B84A", "#35C9A5", "#FF6F61", "#07161C", "#0F252E"
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;800&family=IBM+Plex+Sans:wght@400;600&display=swap');
.stApp{{background:radial-gradient(circle at 80% -10%,#1b3a40,{INK} 55%);color:#E9F1EE;font-family:'IBM Plex Sans',sans-serif}}
h1,h2,h3{{font-family:'Bricolage Grotesque',sans-serif!important}}
[data-testid="stSidebar"]{{background:{PANEL}}}
.call{{border-radius:24px 4px 24px 4px;padding:22px 28px;background:{PANEL};border-left:10px solid var(--c)}}
.call b{{font:800 3.2rem 'Bricolage Grotesque';color:var(--c)}}
.seat{{display:grid;grid-template-columns:70px 1fr 120px;gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid #ffffff14}}
.bar{{height:8px;background:#ffffff14;position:relative;border-radius:4px}} .bar i{{position:absolute;top:0;height:8px;border-radius:4px}}
</style>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Desk settings")
    market = st.selectbox("Market", list(wf.MARKETS))
    tf = st.selectbox("Entry timeframe", ["15m", "1h", "4h"], index=1)
    cfg = dict(balance=st.number_input("Account balance (USD)", 100.0, value=10000.0),
               risk=st.number_input("Risk per trade %", .1, 5.0, .5),
               max_daily=st.number_input("Max daily loss %", .5, 10.0, 2.0),
               daily_loss=st.number_input("Loss taken today %", 0.0, 20.0, 0.0),
               rr=st.number_input("Reward to risk", 2.0, 6.0, 2.0),
               max_open=3, open=st.number_input("Open positions", 0, 10, 0))
    auto = st.toggle("Analyse each new candle", True)
    go_btn = st.button("Run the desk", type="primary", use_container_width=True)

st.title("MacroPilot AI")
st.caption("A multi-agent SMC and ICT desk for gold, oil and forex. Decision support only: it places no orders and no signal is guaranteed.")
if not os.getenv("GROQ_API_KEY"):
    st.error("Add GROQ_API_KEY in Render under Environment, then redeploy."); st.stop()

key = (market, tf, tuple(cfg.values()), int(time.time() // (wf.TF_MIN[tf] * 60)))
if go_btn or (auto and st.session_state.get("key") != key):
    st.session_state.key = key
    old = st.session_state.get("r")
    if old and (old["market"], old["tf"]) != (market, tf):
        del st.session_state["r"]
    try:
        with st.spinner("The agents are reading the market…"):
            st.session_state.r = wf.run(market, tf, cfg)
            st.session_state.setdefault("log", []).append({k: st.session_state.r[k] for k in ("time", "market", "tf", "verdict", "price")} | (st.session_state.r["plan"] or {}))
    except Exception as e:
        st.error(f"The run failed: {e}")
r = st.session_state.get("r")
if not r:
    st.info("Choose a market, set your risk, then press Run the desk."); st.stop()

color = {"BUY": UP, "SELL": DOWN}.get(r["verdict"], GOLD)
st.markdown(f'<div class="call" style="--c:{color}"><b>{r["verdict"]}</b><br>{r["market"]} on {r["tf"]}, price {r["price"]:.5g}, '
            f'desk score {r["score"]:+.2f}<br><small>{r["source"]}, last candle {r["time"]}</small></div>', unsafe_allow_html=True)
for g in r["gates"]:
    st.warning(g)
p = r["plan"]
if p:
    if r["verdict"] == "WAIT":
        st.caption("Draft levels for study only. The desk has not approved this trade.")
    for col, (label, key) in zip(st.columns(4), [(f"{p['order']} entry", "entry"), ("Stop loss", "sl"), ("Take profit 1", "tp1"), ("Take profit 2", "tp")]):
        col.metric(label, f"{p[key]:.5g}")
    st.write(f"Size {p['lots']} lots ({p['zone']} zone). If stopped: −{p['loss_usd']} USD. At final target: +{p['profit_usd']} USD. {p['protect']} Figures exclude spread and slippage.")

st.subheader(f"Setup grade {r['grade']}: {sum(map(bool, r['checks'].values()))} of {len(r['checks'])} checks pass")
left, right = st.columns([3, 2])
left.markdown("\n".join(f"- {x}" for x in r["story"]))
right.markdown("\n".join(f"- {'✅' if v else '❌'} {k}" for k, v in r["checks"].items()))
chart, desk, intel, journal, radar = st.tabs(["Chart", "Agent desk", "News and test", "Monitor and journal", "Market radar"])
with chart:
    d = r["df"]
    fig = go.Figure(go.Candlestick(x=d.index, open=d.open, high=d.high, low=d.low, close=d.close,
                                   increasing_line_color=UP, decreasing_line_color=DOWN, name=r["market"]))
    for z in r["zones"][-12:]:
        fig.add_shape(type="rect", x0=max(z["start"], d.index[0]), x1=d.index[-1], y0=z["lo"], y1=z["hi"],
                      fillcolor=UP if z["side"] == 1 else DOWN, opacity=.14, line_width=0,
                      label=dict(text=z["kind"], textposition="top right", font=dict(size=10)))
    for k in r["marks"]:
        if k["x1"] >= d.index[0]:
            fig.add_shape(type="line", x0=max(k["x0"], d.index[0]), x1=k["x1"], y0=k["level"], y1=k["level"],
                          line=dict(color=UP if k["side"] == 1 else DOWN, dash="dot"),
                          label=dict(text=k["label"], textposition="end", font=dict(size=11)))
    fig.add_hline(y=r["eq"], line_color="#8aa", line_width=1, annotation_text="Equilibrium", annotation_position="bottom left")
    for key, c in (("entry", GOLD), ("sl", DOWN), ("tp", UP)) if p else []:
        fig.add_hline(y=p[key], line_color=c, line_dash="dash", annotation_text=key.upper())
    for src, keys in ((r["of"], ("poc", "vah", "val")), (r["gex"], ("call_wall", "put_wall", "gamma_flip"))):
        for k in keys:
            if src.get(k):
                fig.add_hline(y=src[k], line_width=1, line_dash="dot", line_color="#B89CFF" if "p" == k[0] or k[0] == "v" else "#6EC1FF",
                              annotation_text=k.replace("_", " ").upper(), annotation_position="top left")
    fig.update_layout(height=560, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL, font_color="#E9F1EE",
                      xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Shaded areas are untouched order blocks, fair value gaps, and supply or demand zones.")
with desk:
    for name, role, vote, weight, note in r["agents"]:
        v = float(vote)
        st.markdown(f'<div class="seat"><b>{name}</b><div>{role}<br><small>{html.escape(str(note))}</small></div>'
                    f'<div class="bar"><i style="left:{50 + min(v, 0) * 50}%;width:{abs(v) * 50}%;background:{UP if v > 0 else DOWN}"></i></div></div>', unsafe_allow_html=True)
    for x in r["reviews"]:
        st.subheader(f"{x['agent']}: {x['verdict']}")
        st.text(f"{x['reason']}\n({x['model']})")
with intel:
    st.subheader("Structure-entry test on recent candles")
    b = r["backtest"]
    for col, (k, v) in zip(st.columns(3), b.items()):
        col.metric(k.replace("_", " "), v)
    st.caption("A simplified check of BOS/CHoCH entries, not proof that the full system is profitable.")
    st.subheader("High-impact events")
    st.dataframe(pd.DataFrame(r["calendar"] or []), use_container_width=True)
    st.subheader("Headlines")
    for n in r["news"]:
        st.text("• " + n)
with intel:
    st.subheader("Order flow and volume profile (estimated)")
    st.json({k: v for k, v in r["of"].items() if k != "cvd"})
    if r["of"].get("cvd"): st.line_chart(r["of"]["cvd"])
    st.subheader("Gamma estimate (ETF options, not COMEX; not used in the vote)")
    st.json(r["gex"])
    st.subheader("Data source status")
    st.dataframe(pd.DataFrame(r["sources"]), use_container_width=True, hide_index=True)
with journal:
    @st.fragment(run_every=60)
    def monitor():
        try:
            d, _ = wf.candles(r["market"], r["tf"])
            now = float(d.close.iat[-1])
            st.metric("Latest price", f"{now:.5g}", f"{now - r['price']:+.5g} since analysis")
            if p and r["verdict"] != "WAIT":
                s = 1 if r["verdict"] == "BUY" else -1
                if (now - p["sl"]) * s <= 0: st.error("Price is beyond the stop.")
                elif (now - p["tp1"]) * s >= 0: st.success("TP1 area reached. Check your fill, then protect the trade.")
        except Exception as e:
            st.warning(f"Price refresh failed: {e}")
    monitor()
    rows = st.session_state.get("log", [])
    for row in rows:
        if row["verdict"] != "WAIT" and row.get("result") not in ("Stopped", "Target hit"):
            try: row["result"] = wf.outcome(row, wf.candles(row["market"], row["tf"])[0])
            except Exception: row["result"] = "Unchecked"
    log = pd.DataFrame(rows)
    done = [x.get("result") for x in rows if x.get("result") in ("Stopped", "Target hit")]
    if done:
        st.metric("Closed signals that hit target", f"{done.count('Target hit')} of {len(done)}")
    st.dataframe(log, use_container_width=True)
    st.download_button("Download journal", log.to_csv(index=False), "journal.csv")

with radar:
    @st.cache_data(ttl=300, show_spinner="Scanning markets…")
    def scan(t): return wf.scan(t)
    st.dataframe(pd.DataFrame(scan(tf)), use_container_width=True, hide_index=True)

if auto:
    @st.fragment(run_every=60)
    def watch():
        if int(time.time() // (wf.TF_MIN[tf] * 60)) != st.session_state.key[-1]:
            st.rerun()
    watch()

st.subheader("Ask the head of desk")
audio = st.audio_input("Speak your question")
q = st.chat_input("Or type it")
try:
    if audio and audio.file_id != st.session_state.get("heard"):
        st.session_state.heard = audio.file_id
        q = q or wf.client().audio.transcriptions.create(model="whisper-large-v3-turbo", file=("q.wav", audio.getvalue())).text
    if q:
        ctx = {k: r[k] for k in ("market", "tf", "price", "verdict", "plan", "gates", "reviews")}
        a, _ = wf.ask(["openai/gpt-oss-20b", "openai/gpt-oss-120b"], "Answer the trader from this report only. Return key answer.", {"question": q, "report": ctx})
        st.session_state.qa = (q, a.get("answer", ""))
except Exception as e:
    st.error(f"The desk could not answer: {e}")
if "qa" in st.session_state:
    st.text(f"You: {st.session_state.qa[0]}\nDesk: {st.session_state.qa[1]}")
