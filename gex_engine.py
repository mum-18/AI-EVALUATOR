"""Gamma estimate from GLD/SLV ETF options. This is NOT COMEX gold options GEX."""
import datetime as dt
import numpy as np, pandas as pd, yfinance as yf

ETF = {"XAUUSD": "GLD", "XAGUSD": "SLV"}

def exposure(s, k, t, iv, oi, sign):
    d1 = (np.log(s / k) + .5 * iv**2 * t) / (iv * np.sqrt(t))
    gamma = np.exp(-d1**2 / 2) / np.sqrt(2 * np.pi) / (s * iv * np.sqrt(t))
    return sign * gamma * oi * 100 * s * s * .01  # USD per 1% move

def analyse(market, spot):
    if market not in ETF:
        return dict(status="UNAVAILABLE", reason="No free options source connected for this market")
    try:
        tk = yf.Ticker(ETF[market]); s = float(tk.history(period="5d").Close.iat[-1]); rows = []
        for exp in tk.options[:5]:
            chain = tk.option_chain(exp)
            t = max((dt.date.fromisoformat(exp) - dt.date.today()).days, 1) / 365
            for frame, sign in ((chain.calls, 1), (chain.puts, -1)):
                rows.append(frame[["strike", "openInterest", "impliedVolatility"]].assign(t=t, sign=sign))
        o = pd.concat(rows).dropna(); o = o[(o.impliedVolatility > .01) & (o.openInterest > 0)]
        k, t, iv, oi, sign = (o[c].to_numpy(float) for c in ["strike", "t", "impliedVolatility", "openInterest", "sign"])
        g = pd.DataFrame(dict(k=k, sign=sign, g=exposure(s, k, t, iv, oi, sign)))
        grid = np.linspace(.9 * s, 1.1 * s, 81)
        total = np.array([exposure(x, k, t, iv, oi, sign).sum() for x in grid])
        flips = grid[1:][np.sign(total[1:]) != np.sign(total[:-1])]
        ratio = spot / s
        wall = lambda side: float(g[g.sign == side].groupby("k").g.sum().abs().idxmax() * ratio)
        return dict(status="ESTIMATED", source=f"{ETF[market]} options via Yahoo (delayed)", net_gex_usd=float(g.g.sum()),
                    call_wall=wall(1), put_wall=wall(-1),
                    gamma_flip=float(flips[np.abs(flips - s).argmin()] * ratio) if len(flips) else None,
                    assumption="Dealers long calls, short puts (a convention, not observed)")
    except Exception as e:
        return dict(status="UNAVAILABLE", reason=str(e))
