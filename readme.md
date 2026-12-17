# MacroPilot AI — Multi-Agent Institutional Trading Intelligence Terminal

Modular Streamlit + Groq API (`openai/gpt-oss-120b` primary, `openai/gpt-oss-20b` fallback, `whisper-large-v3-turbo` audio briefing) trading intelligence platform focused on **XAUUSD (Gold)**, Forex, commodities, indices, bonds, and crypto.

## Files Included (Upload to GitHub Repository Root)
- `app.py` — Dark-terminal Streamlit UI with 7 workspace tabs
- `workflow.py` — 12-agent supervisor orchestrator (Groq API + deterministic fallback)
- `data_engine.py` — Market data layer (`Twelve Data` optional + `yfinance` fallback), provenance schemas, resource registry, MT5 demo check
- `macro_engine.py` — Official FRED API/CSV + US Treasury Fiscal Data API
- `calendar_engine.py` — Finnhub Economic Calendar API + before/after event reaction analyzer
- `news_engine.py` — Federal Reserve Official RSS + Finnhub News + GDELT 2.0 Doc API
- `smc_engine.py` — EMA/VWAP/RSI/MACD/ATR + quantitative BOS, CHoCH, MSS, FVG, OB, Breaker, Liquidity Sweeps, IDM, Premium/Discount
- `orderflow_engine.py` — Volume Profile (POC/VAH/VAL), estimated CVD caveat, official CFTC Socrata COT API
- `gex_engine.py` — Transparent COMEX Gold Options GEX status + GLD ETF OI proxy (never substitutes SPX GEX)
- `intermarket_engine.py` — Rolling return correlation matrix vs Gold
- `risk_engine.py` — Position sizing, ATR SL/TP ladder, guardrails, MT5 demo preview payload
- `backtest_engine.py` — Vectorized no-lookahead EMA + RSI backtester
- `requirements.txt` — Render-safe Linux Python dependencies (`MetaTrader5` excluded because Render is Linux)
- `render.yaml` — Optional Render blueprint

## Deploy on Render (via GitHub UI)
1. Create a new GitHub repository and upload all files above via **Add file → Upload files**.
2. On [Render](https://www.google.com/search?q=https%3A%2F%2Frender.com), click **New → Web Service** and connect your GitHub repository.
3. Build command:
   ```bash
   pip install -r requirements.txt
   ```
4. Start command:
   ```bash
   streamlit run app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true
   ```
5. Add Environment Variables in Render:
   - `GROQ_API_KEY` *(required for 12-agent LLM reasoning & Whisper)*
   - `FRED_API_KEY` *(optional — public CSV fallback works without key)*
   - `FINNHUB_API_KEY` *(optional — enables economic calendar & forex wire news)*
   - `TWELVEDATA_API_KEY` *(optional — enables Spot XAU/USD low-latency feed)*
