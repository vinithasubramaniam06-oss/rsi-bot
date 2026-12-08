#!/usr/bin/env python3
"""
INTRADAY RSI Divergence ALERT BOT  —  Nifty 50, 5-min or 15-min candles
=======================================================================
Runs during market hours (9:15 - 3:30). After every candle closes it checks all stocks and
sends a Telegram alert when an intraday trade is CONFIRMED:  BUY or SELL (short), entry,
stop loss, target, quantity, and the time to exit by.

Needs, in the SAME folder:  rsi_divergence_scanner.py  and  divergence_alert_bot.py
(it uses the Telegram token, chat id and CAPITAL you already put in divergence_alert_bot.py)

Commands:
    python intraday_divergence_bot.py --backtest            # test the rules on the last 60 days (5-min)
    python intraday_divergence_bot.py --backtest --tf 15m   # same with 15-min candles
    python intraday_divergence_bot.py                       # live: runs until 3:30 PM, alerts on Telegram
    python intraday_divergence_bot.py --tf 15m              # live on 15-min candles
    python intraday_divergence_bot.py --backtest --indices  # back-test NIFTY, BANKNIFTY, SENSEX
    python intraday_divergence_bot.py --tf 15m --stocks-only    # live, stocks only  (run_intraday.bat)
    python intraday_divergence_bot.py --tf 5m --indices-only    # live, indices only (run_index.bat)
    python intraday_divergence_bot.py --tf 5m --start 12:25 --until 15:31   # one session only (GitHub)

THE EXACT RULES (same idea as the daily bot, scaled down to one trading day)
 Setup   : RSI divergence between two swing points on the SAME day.
           Regular bullish / bearish: RSI must be under 40 / over 60.
 Trend   : with TREND_FILTER on, BUY only when price is above the 50-candle EMA,
           SELL only when it is below (trade with the trend).
 Trigger : BUY  = a candle CLOSES above the small high between the two lows.
           SELL = a candle CLOSES below the small low between the two highs.
           Must happen within 12 candles, else the setup expires.
 Cancel  : price closes beyond the second swing point first.
 Entry   : at the next candle (the alert shows the trigger price).
 Stop    : 0.1% beyond the second swing point.  Trades with a stop wider than 1.5% are skipped.
 Target  : 2 x risk.  No new trades after 2:45 PM.  Exit everything by 3:15 PM.
 Size    : quantity so that the stop loses only RISK_PCT % of capital.

Short selling is only allowed intraday (MIS) or in F&O. Not investment advice.
Paper-trade first. The back-test includes an estimate of brokerage + taxes.
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta

import pandas as pd

import divergence_alert_bot as daily            # Telegram + capital settings
from rsi_divergence_scanner import NIFTY50, find_divergences

# ============================ INTRADAY SETTINGS ============================
TIMEFRAME = "5m"           # "5m" or "15m"  (or pass --tf 15m)
TRADE_KINDS = ["Hidden bullish"]            # for stocks (the back-test winner on 15m)
INDICES = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "SENSEX": "^BSESN"}
INDEX_TRADE_KINDS = ["Hidden bearish", "Hidden bullish"]  # indices: the 5m back-test winners
ALL_KINDS = ["Regular bullish", "Regular bearish", "Hidden bullish", "Hidden bearish"]
TREND_FILTER = True        # BUY only above the EMA, SELL only below it
TREND_EMA = 50
RISK_PCT = 0.5             # % of capital risked per intraday trade
REWARD_RISK = 2.0
STOP_BUFFER_PCT = 0.1
MAX_STOP_PCT = 1.5
SETUP_VALID_BARS = 12
PIVOT_LEFT, PIVOT_RIGHT = 5, 3
MIN_GAP, MAX_GAP = 5, 40
NO_NEW_AFTER = "14:45"
SQUARE_OFF = "15:15"
COST_PCT = 0.06            # estimated brokerage + STT + charges for a round trip, % of trade value
SYMBOLS = NIFTY50
# ==========================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
IST = "Asia/Kolkata"
MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}


def hm(ts):
    return ts.strftime("%H:%M")


# ----------------------------------------------------------------------------- data
def download_all(tf, period, names=None):
    """One batch download. names: list of stock symbols and/or index names. Returns {name: DataFrame} in IST."""
    import yfinance as yf
    names = names or SYMBOLS
    tickers = [INDICES.get(s, s + ".NS") for s in names]
    raw = yf.download(tickers, period=period, interval=tf, group_by="ticker",
                      auto_adjust=False, progress=False, threads=True)
    out = {}
    for s, t in zip(names, tickers):
        try:
            df = raw[t][["Open", "High", "Low", "Close"]].dropna()
        except Exception:  # noqa
            continue
        if df.empty:
            continue
        idx = pd.to_datetime(df.index)
        df.index = idx.tz_localize("UTC").tz_convert(IST) if idx.tz is None else idx.tz_convert(IST)
        out[s] = df
    return out


def drop_unfinished(df, tf):
    """Yahoo includes the candle that is still forming — remove it."""
    now = pd.Timestamp.now(tz=IST)
    if len(df) and df.index[-1] + timedelta(minutes=MINUTES[tf]) > now:
        return df.iloc[:-1]
    return df


# ----------------------------------------------------------------------------- rules
def plan_trades(df, kinds=None):
    """All intraday trade setups in df with their outcome so far."""
    divs, rsi = find_divergences(df, 14, PIVOT_LEFT, PIVOT_RIGHT, MIN_GAP, MAX_GAP, use_zone=False)
    H, L, C = df["High"].values, df["Low"].values, df["Close"].values
    ema = df["Close"].ewm(span=TREND_EMA, adjust=False).mean().values
    days = df.index.date
    times = [hm(t) for t in df.index]
    last = len(df) - 1
    plans = []
    for d in divs:
        k = d["kind"]
        if k not in (kinds or TRADE_KINDS):
            continue
        a, b, conf = d["i1"], d["i2"], d["confirm"]
        if days[a] != days[b] or days[conf] != days[b]:
            continue  # both swings and the confirmation must be on the same day
        bull = "bullish" in k
        if k == "Regular bullish" and min(d["r1"], d["r2"]) > 40:
            continue
        if k == "Regular bearish" and max(d["r1"], d["r2"]) < 60:
            continue
        if TREND_FILTER and ((bull and C[conf] < ema[conf]) or (not bull and C[conf] > ema[conf])):
            continue
        trigger = H[a:b + 1].max() if bull else L[a:b + 1].min()
        stop = L[b] * (1 - STOP_BUFFER_PCT / 100) if bull else H[b] * (1 + STOP_BUFFER_PCT / 100)
        p = dict(d, side="BUY" if bull else "SELL", trigger=trigger, stop=stop,
                 status="waiting", trig_bar=None)
        for j in range(conf, min(conf + SETUP_VALID_BARS, last) + 1):
            if days[j] != days[b] or times[j] > NO_NEW_AFTER:
                p["status"] = "expired"
                break
            if (bull and C[j] < L[b]) or (not bull and C[j] > H[b]):
                p["status"] = "cancelled"
                break
            if (bull and C[j] > trigger) or (not bull and C[j] < trigger):
                p["status"], p["trig_bar"] = "triggered", j
                break
        else:
            if last - conf >= SETUP_VALID_BARS:
                p["status"] = "expired"
        if p["status"] == "triggered":
            entry = C[p["trig_bar"]]
            risk = abs(entry - stop)
            p["entry"], p["stop_pct"] = entry, 100 * risk / entry
            p["target"] = entry + REWARD_RISK * risk if bull else entry - REWARD_RISK * risk
            p["qty"] = int(min(daily.CAPITAL * RISK_PCT / 100 / risk, daily.CAPITAL / entry)) if risk else 0
            if p["stop_pct"] > MAX_STOP_PCT:
                p["status"] = "skipped"
        plans.append(p)
    return plans


def simulate(df, p):
    """Enter at next candle's open; stop / target / square-off at SQUARE_OFF. Returns R after costs."""
    O, H, L, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    e = p["trig_bar"] + 1
    if e >= len(df) or df.index[e].date() != df.index[p["trig_bar"]].date():
        return None
    bull, entry, stop = p["side"] == "BUY", O[e], p["stop"]
    risk = (entry - stop) if bull else (stop - entry)
    if risk <= 0:
        return None
    target = entry + REWARD_RISK * risk if bull else entry - REWARD_RISK * risk
    cost_r = entry * COST_PCT / 100 / risk
    day = df.index[e].date()
    j = e
    while j < len(df) and df.index[j].date() == day:
        if (bull and L[j] <= stop) or (not bull and H[j] >= stop):
            return -1.0 - cost_r
        if (bull and H[j] >= target) or (not bull and L[j] <= target):
            return REWARD_RISK - cost_r
        if hm(df.index[j]) >= SQUARE_OFF:
            break
        j += 1
    j = min(j, len(df) - 1)
    move = (C[j] - entry) if bull else (entry - C[j])
    return move / risk - cost_r


# ----------------------------------------------------------------------------- back-test
def backtest(tf, indices=False):
    names = list(INDICES) if indices else SYMBOLS
    print(f"Downloading 60 days of {tf} candles for {len(names)} {'indices' if indices else 'stocks'} ...")
    data = download_all(tf, "60d", names)
    if not data:
        print("No data downloaded. Check your internet connection.")
        return
    rows = []
    global TREND_FILTER
    for flt in (True, False):
        TREND_FILTER = flt
        for sym, df in data.items():
            for p in plan_trades(df, ALL_KINDS):
                if p["status"] == "triggered":
                    r = simulate(df, p)
                    if r is not None:
                        rows.append(dict(symbol=sym, kind=p["kind"], trend_filter=flt,
                                         time=p_time(df, p), R=r))
    TREND_FILTER = True
    if not rows:
        print("No finished trades in the last 60 days.")
        return
    t = pd.DataFrame(rows)
    tag = "_indices" if indices else ""
    t.to_csv(os.path.join(HERE, f"intraday_backtest_{tf}{tag}.csv"), index=False)
    days = len({d for df in data.values() for d in df.index.date})
    print(f"\n=== Intraday back-test{' (INDICES)' if indices else ''}: {tf} candles, last {days} trading days, costs of {COST_PCT}% included ===")
    print(f"{'Signal':<17}{'Trend filter':<14}{'Trades':>7}{'Win %':>8}{'Avg R':>8}{'Total R':>9}   Rupees*")
    for (kind, flt), g in t.groupby(["kind", "trend_filter"], sort=False):
        rup = g.R.sum() * daily.CAPITAL * RISK_PCT / 100
        print(f"{kind:<17}{'ON' if flt else 'off':<14}{len(g):>7}{100 * (g.R > 0).mean():>7.0f}%"
              f"{g.R.mean():>+8.2f}{g.R.sum():>+9.1f}   ₹{rup:>9,.0f}")
    print(f"\n* with ₹{daily.CAPITAL:,} capital and {RISK_PCT}% risk per trade. 1R = the amount risked.")
    if indices:
        print("Only 3 indices x 60 days: trade counts are small, so treat every row with caution.")
        print("Put the signal names you want in INDEX_TRADE_KINDS at the top of this file.")
    else:
        print("Keep only the rows with a POSITIVE Avg R and at least ~30 trades: put those signal names")
        print("in TRADE_KINDS (and TREND_FILTER on/off) at the top of this file.")
    print(f"All trades saved to intraday_backtest_{tf}{tag}.csv")


def p_time(df, p):
    return df.index[p["trig_bar"]].strftime("%Y-%m-%d %H:%M")


# ----------------------------------------------------------------------------- live
def live(tf, stocks=True, indices=True, start="09:15", until="15:31"):
    global TRADE_KINDS, INDEX_TRADE_KINDS
    if not stocks:
        TRADE_KINDS = []
    if not indices:
        INDEX_TRADE_KINDS = []
    step = MINUTES[tf]
    sent_file = os.path.join(HERE, f"intraday_sent_{tf}{'' if stocks else '_idx'}{'' if indices else '_stk'}.json")
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        sent = json.load(open(sent_file))
        sent = set(sent.get(today, []))
    except Exception:  # noqa
        sent = set()
    first_session = start <= "09:15"
    last_session = until >= "15:30"
    if first_session:
        daily.telegram(f"⏱ Intraday divergence bot started ({tf} candles).\n"
                       f"Stocks ({len(SYMBOLS)}): {', '.join(TRADE_KINDS) or 'off'}\n"
                       f"Indices ({', '.join(INDICES)}): {', '.join(INDEX_TRADE_KINDS) or 'off'}\n"
                       f"Trend filter {'ON' if TREND_FILTER else 'off'}.")
    print(f"Session {start} - {until} ({tf})", flush=True)
    total = 0
    while True:
        now = datetime.now()
        if now.strftime("%H:%M") >= until:
            break
        if now.strftime("%H:%M") < max(start, "09:15"):
            time.sleep(30)
            continue
        # wait until 20 seconds after the next candle closes
        mins = now.hour * 60 + now.minute
        nxt = (mins // step + 1) * step
        wake = now.replace(hour=nxt // 60, minute=nxt % 60, second=20, microsecond=0)
        if wake.strftime("%H:%M") > until:
            break  # the next candle belongs to the next session
        time.sleep(max(1, (wake - datetime.now()).total_seconds()))
        try:
            names = (SYMBOLS if TRADE_KINDS else []) + (list(INDICES) if INDEX_TRADE_KINDS else [])
            data = download_all(tf, "5d", names)
        except Exception as e:  # noqa
            print("download error:", e)
            continue
        found = 0
        for sym, df in data.items():
            df = drop_unfinished(df, tf)
            if len(df) < 60:
                continue
            last = len(df) - 1
            is_index = sym in INDICES
            for p in plan_trades(df, INDEX_TRADE_KINDS if is_index else TRADE_KINDS):
                if p["status"] != "triggered" or p["trig_bar"] != last:
                    continue
                key = f"{sym}|{p_time(df, p)}|{p['side']}"
                if key in sent:
                    continue
                bull = p["side"] == "BUY"
                if is_index:
                    pts = abs(p["entry"] - p["stop"])
                    msg = (f"{'🟢 BUY' if bull else '🔴 SELL'} INDEX — {sym}  [{tf}]\n"
                           f"{p['kind']} divergence, triggered at {hm(df.index[last])}\n\n"
                           f"Entry : {p['entry']:.1f}  (index level now)\n"
                           f"Stop  : {p['stop']:.1f}  ({pts:.1f} points)\n"
                           f"Target: {p['target']:.1f}  ({REWARD_RISK * pts:.1f} points)\n"
                           f"Trade it with futures / options / ETF using your own lot size.\n"
                           f"Exit by {SQUARE_OFF} if neither is hit.\n"
                           f"RSI {p['r1']:.1f} → {p['r2']:.1f}")
                else:
                    msg = (f"{'🟢 BUY' if bull else '🔴 SELL (short)'} INTRADAY — {sym}  [{tf}]\n"
                           f"{p['kind']} divergence, triggered at {hm(df.index[last])}\n\n"
                           f"Entry : ₹{p['entry']:.2f}  (now, near this price)\n"
                           f"Stop  : ₹{p['stop']:.2f}  ({p['stop_pct']:.2f}% away)\n"
                           f"Target: ₹{p['target']:.2f}  ({REWARD_RISK:g}x risk)\n"
                           f"Qty   : {p['qty']}  (risk ≈ ₹{p['qty'] * abs(p['entry'] - p['stop']):,.0f})\n"
                           f"Exit by {SQUARE_OFF} if neither is hit.\n"
                           f"RSI {p['r1']:.1f} → {p['r2']:.1f}")
                print("\n" + msg)
                daily.telegram(msg)
                sent.add(key)
                found += 1
        total += found
        json.dump({today: sorted(sent)}, open(sent_file, "w"))
        print(f"{datetime.now():%H:%M:%S}  checked {len(data)} stocks, {found} new alert(s)", flush=True)
    if last_session:
        daily.telegram(f"🏁 Intraday bot ({tf}) finished for today.")


if __name__ == "__main__":
    tf = TIMEFRAME
    if "--tf" in sys.argv:
        tf = sys.argv[sys.argv.index("--tf") + 1]
    if tf not in MINUTES:
        sys.exit("Use --tf 5m or --tf 15m")
    if "--backtest" in sys.argv:
        backtest(tf, indices="--indices" in sys.argv)
    else:
        arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
        live(tf, stocks="--indices-only" not in sys.argv, indices="--stocks-only" not in sys.argv,
             start=arg("--start", "09:15"), until=arg("--until", "15:31"))
