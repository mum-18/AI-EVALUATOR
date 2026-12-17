"""Volume profile and ESTIMATED delta from CME futures bars. Not footprint or order-book data."""
import numpy as np, yfinance as yf

FUT = {"XAUUSD": ("GC=F", False), "XAGUSD": ("SI=F", False), "WTI Oil": ("CL=F", False), "EURUSD": ("6E=F", False),
       "GBPUSD": ("6B=F", False), "USDJPY": ("6J=F", True), "AUDUSD": ("6A=F", False), "USDCAD": ("6C=F", True)}

def profile(d, bins=48):
    """POC and 70% value area, binning each bar's volume at its typical price."""
    hist, edges = np.histogram((d.High + d.Low + d.Close) / 3, bins=bins, weights=d.Volume)
    poc = lo = hi = int(hist.argmax())
    while hist[lo:hi + 1].sum() < .7 * hist.sum():
        if hi + 1 < bins and (lo == 0 or hist[hi + 1] >= hist[lo - 1]): hi += 1
        else: lo -= 1
    return dict(poc=float((edges[poc] + edges[poc + 1]) / 2), val=float(edges[lo]), vah=float(edges[hi + 1]))

def analyse(market, spot):
    sym, inverse = FUT[market]
    try:
        d = yf.Ticker(sym).history(period="5d", interval="15m").dropna()
        d = d[d.Volume > 0].copy()
        if len(d) < 30: raise ValueError("not enough futures volume")
        if inverse:
            h, l = 1 / d.Low, 1 / d.High
            d["High"], d["Low"], d["Close"] = h, l, 1 / d.Close
        k = spot / d.Close.iat[-1]  # rescale futures levels onto the analysed price
        for c in ("High", "Low", "Close"): d[c] *= k
        delta = d.Volume * ((2 * d.Close - d.High - d.Low) / (d.High - d.Low).replace(0, np.nan)).fillna(0)
        last = delta.tail(32)
        return dict(status="ESTIMATED", source=f"Yahoo {sym} 15m, rescaled", time=str(d.index[-1]),
                    delta_ratio=float(last.sum() / d.Volume.tail(32).sum()), cvd=delta.cumsum().tail(150).tolist(), **profile(d))
    except Exception as e:
        return dict(status="UNAVAILABLE", source=sym, reason=str(e))
