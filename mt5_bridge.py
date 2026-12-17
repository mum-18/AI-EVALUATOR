"""Run on a Windows PC with MT5 logged in to a DEMO account. Dry run unless --execute.
python mt5_bridge.py --market XAUUSD --symbol XAUUSD --tf 1h --execute"""
import argparse, datetime as dt, logging, math, time
import MetaTrader5 as mt5
import workflow as wf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler("bot.log")])
MAGIC = 260101
ap = argparse.ArgumentParser()
ap.add_argument("--market", default="XAUUSD"); ap.add_argument("--symbol", default="XAUUSD")
ap.add_argument("--tf", default="1h", choices=["15m", "1h", "4h"]); ap.add_argument("--risk", type=float, default=.5)
ap.add_argument("--max-daily", type=float, default=2.0); ap.add_argument("--execute", action="store_true")
a = ap.parse_args()

def cycle():
    acc = mt5.account_info()
    if acc is None or acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise SystemExit("Refusing to run: this is not a connected demo account.")
    start = dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    deals = mt5.history_deals_get(start, dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)) or []
    pnl = sum(d.profit + d.commission + d.swap for d in deals if d.type in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL))
    pnl += acc.profit  # include floating loss
    busy = (mt5.positions_get(symbol=a.symbol) or ()) + (mt5.orders_get(symbol=a.symbol) or ())
    cfg = dict(balance=acc.balance, risk=a.risk, max_daily=a.max_daily, rr=2.0, max_open=3,
               daily_loss=max(-pnl, 0) / acc.balance * 100, open=len(mt5.positions_get() or ()))
    r = wf.run(a.market, a.tf, cfg)
    logging.info("%s score=%+.2f grade=%s %s", r["verdict"], r["score"], r["grade"], r["gates"])
    if r["verdict"] == "WAIT" or r["grade"] == "C" or busy: return
    p, side = r["plan"], 1 if r["verdict"] == "BUY" else -1
    info, tick = mt5.symbol_info(a.symbol), mt5.symbol_info_tick(a.symbol)
    now = tick.ask if side == 1 else tick.bid
    market = p["order"] == "Market"
    # Keep distances, anchor to the broker price (handles futures vs spot gap)
    entry = now if market else now + (p["entry"] - r["price"])
    if not market and (now - entry) * side <= 0: return logging.info("Limit price already passed")
    sl = entry - side * abs(p["entry"] - p["sl"]); tp = entry + side * abs(p["tp"] - p["entry"])
    kind = mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL
    loss = mt5.order_calc_profit(kind, a.symbol, 1.0, entry, sl)
    if not loss: return logging.error("Cannot price the risk: %s", mt5.last_error())
    lots = math.floor(acc.balance * a.risk / 100 / abs(loss) / info.volume_step) * info.volume_step
    if lots < info.volume_min: return logging.info("Risk too small for minimum lot")
    if not market: kind = mt5.ORDER_TYPE_BUY_LIMIT if side == 1 else mt5.ORDER_TYPE_SELL_LIMIT
    fill = mt5.ORDER_FILLING_RETURN
    if market: fill = mt5.ORDER_FILLING_FOK if info.filling_mode & 1 else mt5.ORDER_FILLING_IOC if info.filling_mode & 2 else fill
    req = dict(action=mt5.TRADE_ACTION_DEAL if market else mt5.TRADE_ACTION_PENDING, symbol=a.symbol,
               volume=round(min(lots, info.volume_max), 2), type=kind, price=round(entry, info.digits),
               sl=round(sl, info.digits), tp=round(tp, info.digits), deviation=20, magic=MAGIC,
               type_time=mt5.ORDER_TIME_DAY, type_filling=fill, comment="MacroPilot demo")
    if not a.execute: return logging.info("DRY RUN %s", req)
    res = mt5.order_send(req)
    logging.info("Order result: %s", res.comment if res else mt5.last_error())

if not mt5.initialize() or not mt5.symbol_select(a.symbol, True):
    raise SystemExit(f"MT5 setup failed: {mt5.last_error()}")
done = None
while True:
    bucket = int(time.time() // (wf.TF_MIN[a.tf] * 60))
    if bucket != done:
        done = bucket
        try: cycle()
        except Exception: logging.exception("Cycle failed")
    time.sleep(30)
