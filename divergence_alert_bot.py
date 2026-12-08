#!/usr/bin/env python3
"""
RSI Divergence ALERT BOT  —  Nifty 50
=====================================
Runs once a day after market close. When a divergence trade is CONFIRMED it sends you a
Telegram message with:  BUY/SELL, entry, stop loss, target, quantity.

Needs rsi_divergence_scanner.py in the SAME folder.

Commands (type in the black window, in the folder where these files are):
    python divergence_alert_bot.py --chatid      # step 1 of setup: shows your Telegram chat id
    python divergence_alert_bot.py --test        # sends a test message to your phone
    python divergence_alert_bot.py               # the daily scan (Task Scheduler runs this)
    python divergence_alert_bot.py --backtest    # how these exact rules did in the past

THE EXACT RULES
---------------
BUY (regular bullish divergence)
 1. Setup  : price makes a lower low, RSI makes a higher low (RSI under 40), confirmed 5 candles later.
 2. Trigger: a daily CLOSE above the "small high" = highest high between the two lows.
             Must happen within 15 candles of the setup, else the setup expires.
 3. Cancel : if price CLOSES below the second low before the trigger, the setup is dead.
 4. Entry  : next morning, near the trigger day's close (the alert shows this price).
 5. Stop   : 0.5% below the second low.
 6. Target : 2 x risk above entry  (risk = entry - stop).   Exit anyway after 30 candles.
 7. Size   : quantity so that hitting the stop loses only RISK_PCT % of your capital.
SELL / SHORT (regular bearish) is the mirror image, but OFF by default because on Nifty 50
it failed more often than it worked. Turn it on with TRADE_BEARISH = True (needs F&O/intraday).

Not investment advice. Test with --backtest and with paper trades before using real money.
"""
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime

import pandas as pd

from rsi_divergence_scanner import NIFTY50, find_divergences, load_yahoo

# ============================ YOUR SETTINGS (edit these) ============================
# On GitHub these come from the repository Secrets (never paste your real token into a public file).
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "PASTE_YOUR_BOT_TOKEN_HERE")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "PASTE_YOUR_CHAT_ID_HERE")
CAPITAL = 100000          # your trading capital in rupees
RISK_PCT = 1.0            # % of capital you can lose on one trade (1% is a common rule)
REWARD_RISK = 2.0         # target = 2 x risk
STOP_BUFFER_PCT = 0.5     # stop goes this % beyond the second pivot
SETUP_VALID_BARS = 15     # trigger must happen within this many candles after the setup
MAX_HOLD_BARS = 30        # back-test: exit after this many candles if no stop/target
MAX_STOP_PCT = 10.0       # skip trades whose stop is more than this % away from entry
TRADE_BEARISH = False     # True = also send SHORT alerts (regular bearish)
SYMBOLS = NIFTY50         # or e.g. ["RELIANCE", "TATAPOWER", "IRCTC"]
# ====================================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
SENT_FILE = os.path.join(HERE, "sent_alerts.json")


# ----------------------------------------------------------------------------- telegram
def telegram(text):
    if "PASTE" in TELEGRAM_TOKEN or "PASTE" in str(TELEGRAM_CHAT_ID):
        print("\n[Telegram not set up yet — message would be:]\n" + text)
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text}).encode()
    try:
        with urllib.request.urlopen(url, data=data, timeout=20) as r:
            ok = json.load(r).get("ok")
        print("Telegram: sent" if ok else "Telegram: FAILED")
        return ok
    except Exception as e:  # noqa
        print("Telegram error:", e)
        return False


def show_chat_id():
    if "PASTE" in TELEGRAM_TOKEN:
        print("First paste your bot token into TELEGRAM_TOKEN at the top of this file.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates"
    with urllib.request.urlopen(url, timeout=20) as r:
        res = json.load(r).get("result", [])
    ids = {(m.get("message") or {}).get("chat", {}).get("id") for m in res} - {None}
    if ids:
        for i in ids:
            print("Your chat id is:", i)
        print("Paste it into TELEGRAM_CHAT_ID at the top of this file.")
    else:
        print("No messages found. Open your bot in Telegram, send it 'hi', then run this again.")


# ----------------------------------------------------------------------------- trade logic
def plan_trades(df, divs):
    """Turn each divergence into a trade plan and work out what happened to it.
    status: waiting / triggered / cancelled / expired"""
    H, L, C = df["High"].values, df["Low"].values, df["Close"].values
    last = len(df) - 1
    plans = []
    for d in divs:
        bull = d["kind"] == "Regular bullish"
        if not bull and not (d["kind"] == "Regular bearish" and TRADE_BEARISH):
            continue
        a, b, conf = d["i1"], d["i2"], d["confirm"]
        if bull:
            trigger = H[a:b + 1].max()
            stop = L[b] * (1 - STOP_BUFFER_PCT / 100)
        else:
            trigger = L[a:b + 1].min()
            stop = H[b] * (1 + STOP_BUFFER_PCT / 100)
        p = dict(d, side="BUY" if bull else "SELL", trigger=trigger, stop=stop,
                 status="waiting", trig_bar=None)
        for j in range(conf, min(conf + SETUP_VALID_BARS, last) + 1):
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
            p["entry"] = entry
            p["target"] = entry + REWARD_RISK * risk if bull else entry - REWARD_RISK * risk
            p["stop_pct"] = 100 * risk / entry
            p["qty"] = int(min(CAPITAL * RISK_PCT / 100 / risk, CAPITAL / entry)) if risk > 0 else 0
            if p["stop_pct"] > MAX_STOP_PCT:
                p["status"] = "skipped (stop too wide)"
        plans.append(p)
    return plans


def simulate(df, p):
    """Back-test one triggered trade: enter next day's open, then stop / target / time exit."""
    O, H, L, C = (df[c].values for c in ("Open", "High", "Low", "Close"))
    e = p["trig_bar"] + 1
    if e >= len(df):
        return None
    entry, bull = O[e], p["side"] == "BUY"
    stop = p["stop"]
    risk = (entry - stop) if bull else (stop - entry)
    if risk <= 0:  # gapped past the stop
        return None
    target = entry + REWARD_RISK * risk if bull else entry - REWARD_RISK * risk
    for j in range(e, min(e + MAX_HOLD_BARS, len(df))):
        hit_stop = L[j] <= stop if bull else H[j] >= stop
        hit_tgt = H[j] >= target if bull else L[j] <= target
        if hit_stop:  # assume the worst when both happen on the same candle
            return -1.0
        if hit_tgt:
            return REWARD_RISK
    j = min(e + MAX_HOLD_BARS, len(df)) - 1
    if j == len(df) - 1 and j - e < MAX_HOLD_BARS - 1:
        return None  # still open
    return ((C[j] - entry) if bull else (entry - C[j])) / risk


# ----------------------------------------------------------------------------- runs
def load(sym, period):
    df = load_yahoo(sym, ".NS", period, "1d")
    if df is None or len(df) < 60:
        return None
    return df


def daily_scan():
    try:
        sent = set(json.load(open(SENT_FILE)))
    except Exception:  # noqa
        sent = set()
    alerts, watch, today = [], [], None
    for n, sym in enumerate(SYMBOLS, 1):
        print(f"\r[{n}/{len(SYMBOLS)}] {sym:<12}", end="", flush=True)
        try:
            df = load(sym, "1y")
        except Exception:  # noqa
            df = None
        if df is None:
            continue
        today = df.index[-1]
        divs, _ = find_divergences(df)
        last = len(df) - 1
        for p in plan_trades(df, divs):
            key = f"{sym}|{df.index[p['i2']].date()}|{p['side']}"
            if p["status"] == "triggered" and p["trig_bar"] >= last - 1 and key not in sent:
                alerts.append((sym, df, p, key))
            elif p["status"] == "waiting":
                watch.append((sym, df, p))
    print("\r" + " " * 40 + "\r", end="")

    day = today.strftime("%d %b %Y") if today is not None else datetime.now().strftime("%d %b %Y")
    for sym, df, p, key in alerts:
        bull = p["side"] == "BUY"
        msg = (f"{'🟢 BUY' if bull else '🔴 SELL (short)'} ALERT — {sym}\n"
               f"RSI {'bullish' if bull else 'bearish'} divergence confirmed ({day})\n\n"
               f"Entry : ₹{p['entry']:.2f}  (tomorrow's open, near this price)\n"
               f"Stop  : ₹{p['stop']:.2f}  ({p['stop_pct']:.1f}% away)\n"
               f"Target: ₹{p['target']:.2f}  ({REWARD_RISK:g}x risk)\n"
               f"Qty   : {p['qty']}  (risk ≈ ₹{p['qty'] * abs(p['entry'] - p['stop']):,.0f})\n\n"
               f"Pivots: {df.index[p['i1']].date()} → {df.index[p['i2']].date()}, "
               f"RSI {p['r1']:.1f} → {p['r2']:.1f}\n"
               f"If tomorrow opens beyond the target or the stop, skip this trade.")
        print("\n" + msg)
        telegram(msg)
        sent.add(key)
    json.dump(sorted(sent), open(SENT_FILE, "w"))

    lines = [f"📊 Divergence scan {day}: {len(alerts)} new trade alert(s)."]
    if watch:
        lines.append("\nOn watch (setup found, waiting for trigger):")
        for sym, df, p in sorted(watch, key=lambda w: w[0]):
            word = "close above" if p["side"] == "BUY" else "close below"
            lines.append(f"• {sym} {p['side']}: needs a {word} ₹{p['trigger']:.2f}, "
                         f"cancel if close {'below' if p['side'] == 'BUY' else 'above'} "
                         f"₹{(df['Low'] if p['side'] == 'BUY' else df['High']).iloc[p['i2']]:.2f}")
    summary = "\n".join(lines)
    print("\n" + summary)
    telegram(summary)


def backtest():
    rows = []
    for n, sym in enumerate(SYMBOLS, 1):
        print(f"\r[{n}/{len(SYMBOLS)}] {sym:<12}", end="", flush=True)
        try:
            df = load(sym, "5y")
        except Exception:  # noqa
            df = None
        if df is None:
            continue
        divs, _ = find_divergences(df)
        for p in plan_trades(df, divs):
            if p["status"] == "triggered":
                r = simulate(df, p)
                if r is not None:
                    rows.append(dict(symbol=sym, side=p["side"], date=df.index[p["trig_bar"]].date(), R=r))
    print("\r" + " " * 40 + "\r", end="")
    if not rows:
        print("No finished trades.")
        return
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(HERE, "backtest_trades.csv"), index=False)
    print(f"=== Back-test, last 5 years, these exact rules (1R = the amount you risk per trade) ===")
    for side, g in t.groupby("side"):
        wins = (g.R > 0).mean() * 100
        print(f"{side}: {len(g)} trades | winners {wins:.0f}% | average {g.R.mean():+.2f}R per trade | "
              f"total {g.R.sum():+.1f}R")
        rupees = g.R.sum() * CAPITAL * RISK_PCT / 100
        print(f"      with ₹{CAPITAL:,} capital and {RISK_PCT}% risk per trade ≈ ₹{rupees:,.0f} total "
              f"(before brokerage and taxes)")
    print("Every trade is saved in backtest_trades.csv")
    print("Positive average R = the rules made money in the past. That does not guarantee the future.")


if __name__ == "__main__":
    if "--chatid" in sys.argv:
        show_chat_id()
    elif "--test" in sys.argv:
        telegram("✅ Test message from your RSI Divergence bot. Alerts will come here.")
    elif "--backtest" in sys.argv:
        backtest()
    else:
        daily_scan()
