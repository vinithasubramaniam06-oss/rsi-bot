#!/usr/bin/env python3
"""
RSI Divergence Scanner — Nifty 50 (or any stocks)
=================================================

Finds the four RSI divergences on daily (or other) candles:

  Regular bullish : price makes a LOWER low,  RSI makes a HIGHER low  -> possible reversal up
  Hidden bullish  : price makes a HIGHER low, RSI makes a LOWER low   -> uptrend continuation
  Regular bearish : price makes a HIGHER high, RSI makes a LOWER high -> possible reversal down
  Hidden bearish  : price makes a LOWER high,  RSI makes a HIGHER high -> downtrend continuation

It also back-tests every past signal (average return and hit-rate N bars later),
so you can see whether divergences have actually worked on each stock.

Install once:
    pip install yfinance pandas

Examples:
    python rsi_divergence_scanner.py                       # Nifty 50, daily, last 2 years
    python rsi_divergence_scanner.py --fresh 5             # only signals confirmed in the last 5 bars
    python rsi_divergence_scanner.py --symbols TATAPOWER IRCTC ZYDUSLIFE
    python rsi_divergence_scanner.py --symbols AAPL MSFT --suffix ""      # US stocks
    python rsi_divergence_scanner.py --interval 1wk --period 5y          # weekly
    python rsi_divergence_scanner.py --save-data data                     # also save OHLC CSVs for the Lab page
    python rsi_divergence_scanner.py --csv mystock.csv                    # scan your own CSV (Date,Open,High,Low,Close)

Not investment advice. Divergences are early warnings, not entry signals on their own.
"""
import argparse
import os
import sys

import pandas as pd

# Nifty 50 constituents as of 30 Sep 2026 (BSE replaced WIPRO). Check niftyindices.com after each
# March / September review and edit this list if it has changed.
NIFTY50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK", "BAJAJ-AUTO", "BAJFINANCE",
    "BAJAJFINSV", "BEL", "BHARTIARTL", "BSE", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT", "ETERNAL",
    "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE", "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO",
    "INFY", "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT", "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND",
    "NTPC", "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN", "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM",
    "TMPV", "TATASTEEL", "TCS", "TECHM", "TITAN", "TRENT", "ULTRACEMCO",
]

KINDS = ["Regular bullish", "Hidden bullish", "Regular bearish", "Hidden bearish"]


# ----------------------------------------------------------------------------- core maths
def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI with Wilder's smoothing — the same RSI as TradingView, Zerodha Kite and most brokers."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - 100 / (1 + rs)
    rsi[avg_loss == 0] = 100
    return rsi


def pivots(values, left: int, right: int, kind: str):
    """Indices i where values[i] is the lowest ('low') / highest ('high') of the window [i-left, i+right].
    A pivot is only known `right` bars later — that is when the signal is 'confirmed'."""
    out = []
    n = len(values)
    for i in range(left, n - right):
        window = values[i - left:i + right + 1]
        v = values[i]
        if kind == "low" and v == min(window) and list(window).index(v) == left:
            out.append(i)
        if kind == "high" and v == max(window) and list(window).index(v) == left:
            out.append(i)
    return out


def find_divergences(df: pd.DataFrame, rsi_period=14, left=5, right=5, min_gap=5, max_gap=60,
                     use_zone=True, bull_zone=40, bear_zone=60, kinds=KINDS):
    """Return a list of dicts, one per divergence. Price pivots use Low for bottoms and High for tops."""
    r = rsi_wilder(df["Close"], rsi_period).values
    lows, highs = df["Low"].values, df["High"].values
    out = []

    def scan(piv, price, side):
        for a, b in zip(piv, piv[1:]):
            gap = b - a
            if gap < min_gap or gap > max_gap or pd.isna(r[a]) or pd.isna(r[b]):
                continue
            p1, p2, r1, r2 = price[a], price[b], r[a], r[b]
            kind = None
            if side == "low":
                if p2 < p1 and r2 > r1:
                    kind = "Regular bullish"
                elif p2 > p1 and r2 < r1:
                    kind = "Hidden bullish"
                if use_zone and kind and min(r1, r2) > bull_zone:
                    kind = None
            else:
                if p2 > p1 and r2 < r1:
                    kind = "Regular bearish"
                elif p2 < p1 and r2 > r1:
                    kind = "Hidden bearish"
                if use_zone and kind and max(r1, r2) < bear_zone:
                    kind = None
            if kind and kind in kinds:
                out.append(dict(kind=kind, i1=a, i2=b, confirm=min(b + right, len(df) - 1),
                                p1=p1, p2=p2, r1=r1, r2=r2, strength=abs(r2 - r1)))

    scan(pivots(lows, left, right, "low"), lows, "low")
    scan(pivots(highs, left, right, "high"), highs, "high")
    out.sort(key=lambda d: d["confirm"])
    return out, r


def forward_returns(df, divs, horizons=(5, 10, 20)):
    """For each signal, % change in Close from the confirmation bar to N bars later (sign-adjusted:
    positive = the divergence 'worked' — up for bullish, down for bearish)."""
    c = df["Close"].values
    for d in divs:
        bull = "bullish" in d["kind"]
        for h in horizons:
            j = d["confirm"] + h
            if j < len(c):
                ch = (c[j] / c[d["confirm"]] - 1) * 100
                d[f"ret{h}"] = ch
                d[f"win{h}"] = (ch > 0) if bull else (ch < 0)
            else:
                d[f"ret{h}"] = None
                d[f"win{h}"] = None
    return divs


# ----------------------------------------------------------------------------- data
def load_yahoo(symbol, suffix, period, interval):
    import yfinance as yf
    t = symbol + suffix
    df = yf.download(t, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None) if df.index.tz is not None else pd.to_datetime(df.index)
    return df


def load_csv(path):
    df = pd.read_csv(path)
    df.columns = [c.strip().title() for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c in ("Prev. Close", "Adj Close")])
    date_col = next(c for c in df.columns if c.lower() in ("date", "datetime", "time", "timestamp"))
    raw = df[date_col].astype(str).str.strip()
    iso = raw.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").all()  # 2026-12-01 vs 01-12-2026 / 01-Dec-2026
    df[date_col] = pd.to_datetime(raw, dayfirst=not iso, format="mixed", errors="coerce")
    df = df.set_index(date_col).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    if "Open" not in df.columns:
        df["Open"] = df["Close"]
    for c in ("Open", "High", "Low", "Close"):
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce")
    return df.dropna(subset=["High", "Low", "Close"])


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="RSI divergence scanner for Nifty 50 / any stocks")
    ap.add_argument("--symbols", nargs="*", help="NSE symbols (default: Nifty 50)")
    ap.add_argument("--suffix", default=".NS", help='Yahoo suffix: .NS (NSE), .BO (BSE), "" for US')
    ap.add_argument("--csv", nargs="*", help="Scan your own CSV files instead of downloading")
    ap.add_argument("--period", default="2y")
    ap.add_argument("--interval", default="1d", help="1d, 1wk, 1h ...")
    ap.add_argument("--rsi", type=int, default=14)
    ap.add_argument("--left", type=int, default=5, help="bars left of a pivot")
    ap.add_argument("--right", type=int, default=5, help="bars right of a pivot (confirmation delay)")
    ap.add_argument("--min-gap", type=int, default=5)
    ap.add_argument("--max-gap", type=int, default=60)
    ap.add_argument("--no-zone", action="store_true", help="don't require RSI < 40 for bullish / > 60 for bearish")
    ap.add_argument("--regular-only", action="store_true")
    ap.add_argument("--fresh", type=int, default=10, help="show signals confirmed in the last N bars")
    ap.add_argument("--out", default="rsi_divergences.csv")
    ap.add_argument("--save-data", metavar="DIR", help="save each stock's OHLC CSV here (load them into the Lab)")
    a = ap.parse_args()

    kinds = KINDS[::2] if a.regular_only else KINDS
    jobs = []
    if a.csv:
        jobs = [(os.path.splitext(os.path.basename(p))[0], p) for p in a.csv]
    else:
        jobs = [(s.upper(), None) for s in (a.symbols or NIFTY50)]

    if a.save_data:
        os.makedirs(a.save_data, exist_ok=True)

    fresh_rows, all_rows, stats = [], [], []
    for n, (sym, path) in enumerate(jobs, 1):
        print(f"\r[{n}/{len(jobs)}] {sym:<14}", end="", flush=True)
        try:
            df = load_csv(path) if path else load_yahoo(sym, a.suffix, a.period, a.interval)
        except Exception as e:  # noqa
            print(f"  skipped ({e})")
            continue
        if df is None or len(df) < a.rsi + a.left + a.right + 10:
            print("  skipped (no / too little data)")
            continue
        if a.save_data:
            df.to_csv(os.path.join(a.save_data, f"{sym}.csv"), index_label="Date")

        divs, rsi = find_divergences(df, a.rsi, a.left, a.right, a.min_gap, a.max_gap,
                                     not a.no_zone, kinds=kinds)
        forward_returns(df, divs)
        last = len(df) - 1
        for d in divs:
            row = dict(symbol=sym, kind=d["kind"],
                       pivot1=df.index[d["i1"]].date(), pivot2=df.index[d["i2"]].date(),
                       confirmed=df.index[d["confirm"]].date(), bars_ago=last - d["confirm"],
                       price1=round(d["p1"], 2), price2=round(d["p2"], 2),
                       rsi1=round(d["r1"], 1), rsi2=round(d["r2"], 1), strength=round(d["strength"], 1),
                       ret5=d["ret5"], ret10=d["ret10"], ret20=d["ret20"])
            all_rows.append(row)
            if last - d["confirm"] <= a.fresh:
                fresh_rows.append(dict(row, last_close=round(df["Close"].iloc[-1], 2),
                                       rsi_now=round(rsi[-1], 1)))
        done = [d for d in divs if d["win10"] is not None]
        if done:
            stats.append(dict(symbol=sym, signals=len(done),
                              hit10=100 * sum(d["win10"] for d in done) / len(done)))
    print("\r" + " " * 40 + "\r", end="")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    if fresh_rows:
        f = pd.DataFrame(fresh_rows).sort_values(["bars_ago", "strength"], ascending=[True, False])
        print(f"\n=== FRESH divergences (confirmed in the last {a.fresh} bars) ===")
        print(f[["symbol", "kind", "pivot1", "pivot2", "confirmed", "bars_ago", "price1", "price2",
                 "rsi1", "rsi2", "strength", "last_close", "rsi_now"]].to_string(index=False))
    else:
        print(f"\nNo divergences confirmed in the last {a.fresh} bars.")

    if all_rows:
        h = pd.DataFrame(all_rows)
        h.to_csv(a.out, index=False)
        print(f"\n=== Back-test of every past signal (10-bar move in the signal's direction) ===")
        for k in kinds:
            sub = h[(h.kind == k) & h.ret10.notna()]
            if len(sub):
                bull = "bullish" in k
                win = (sub.ret10 > 0) if bull else (sub.ret10 < 0)
                print(f"  {k:<16} signals {len(sub):>4}   hit-rate {100 * win.mean():5.1f}%   "
                      f"avg 10-bar move {sub.ret10.mean():+6.2f}%   avg 20-bar {sub.ret20.dropna().mean():+6.2f}%")
        print(f"\nAll {len(h)} signals saved to {a.out}")
    if a.save_data:
        print(f"OHLC files saved to {a.save_data}/ — drop them into the RSI Divergence Lab page.")


if __name__ == "__main__":
    main()
