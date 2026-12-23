import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

SYMBOLS = ["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START = "2010-01-01"
END = "2026-12-23"
INITIAL = 100_000.0
MAX_POS = 3

frames = {}
for symbol in SYMBOLS:
    print(f"Downloading {symbol}...", flush=True)
    df = bp.Ticker(symbol).history(start="2008-01-01", end=END, interval="1d", actions=True)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {symbol}")
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.columns = [str(c).strip().lower() for c in df.columns]
    needed = ["open","high","low","close"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"{symbol}: missing columns {missing}")
    frames[symbol] = df

dates = frames[SYMBOLS[0]].index
for symbol in SYMBOLS[1:]:
    dates = dates.intersection(frames[symbol].index)
dates = dates.sort_values()
dates = dates[(dates >= pd.Timestamp(START)) & (dates <= pd.Timestamp(END))]
if len(dates) < 500:
    raise RuntimeError(f"Too few common sessions: {len(dates)}")

def matrix(field, fill_close=False):
    result = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
    for symbol in SYMBOLS:
        d = frames[symbol].reindex(dates)
        result[symbol] = pd.to_numeric(d[field], errors="coerce")
        if fill_close and field in ("open","high","low"):
            result[symbol] = result[symbol].fillna(pd.to_numeric(d["close"], errors="coerce"))
    return result

O = matrix("open", True)
C = matrix("close")
valid = C.notna().all(axis=1) & O.notna().all(axis=1)
O, C = O.loc[valid], C.loc[valid]
dates = C.index
T, N = C.shape
print(f"DATA: {N} symbols | {T} common sessions | {dates[0].date()} - {dates[-1].date()}", flush=True)

C_np = C.to_numpy(float)
O_np = O.to_numpy(float)

def make_signal(fast_len, slow_len):
    fast = C.rolling(fast_len, min_periods=fast_len).mean()
    slow = C.rolling(slow_len, min_periods=slow_len).mean()
    entry = ((fast > slow) & (fast.shift(1) <= slow.shift(1))).fillna(False).to_numpy(bool)
    exit_ = ((fast < slow) & (fast.shift(1) >= slow.shift(1))).fillna(False).to_numpy(bool)
    strength = ((fast - slow) / C).replace([np.inf,-np.inf], np.nan).fillna(-999).to_numpy(float)
    return entry, exit_, strength

def run_engine(entry, exit_, strength, cost=0.0, start=0, end=None):
    if end is None: end = T
    cash = INITIAL
    positions = {}
    nav, trades, pos_counts = [], [], []
    exposure = 0
    for t in range(start, end):
        exited = set()
        if t > start:
            for j in list(positions):
                qty, buy_price, buy_day, pending = positions[j]
                pending = pending or bool(exit_[t-1,j])
                price = O_np[t,j]
                if pending and np.isfinite(price) and price > 0:
                    cash += qty * price * (1-cost)
                    trades.append({"symbol":SYMBOLS[j],"buy_date":str(dates[buy_day].date()),"sell_date":str(dates[t].date()),"return_pct":(price/buy_price-1)*100,"sessions":t-buy_day,"status":"closed"})
                    del positions[j]
                    exited.add(j)
                else:
                    positions[j][3] = pending
            equity_open = cash
            for j,(qty,buy_price,buy_day,pending) in positions.items():
                p = O_np[t,j]
                if not np.isfinite(p) or p <= 0: p = C_np[t-1,j]
                if np.isfinite(p) and p > 0: equity_open += qty*p
            slots = MAX_POS-len(positions)
            if slots > 0:
                candidates = [j for j in range(N) if j not in positions and j not in exited and entry[t-1,j] and np.isfinite(O_np[t,j]) and O_np[t,j] > 0]
                candidates.sort(key=lambda j: strength[t-1,j], reverse=True)
                for j in candidates[:slots]:
                    target = equity_open/MAX_POS
                    allocation = min(cash,target)
                    if allocation > 0:
                        price = O_np[t,j]
                        qty = allocation*(1-cost)/price
                        cash -= allocation
                        positions[j] = [qty,price,t,False]
        equity = cash
        for j,(qty,buy_price,buy_day,pending) in positions.items():
            p = C_np[t,j]
            if not np.isfinite(p) or p <= 0:
                if t > 0: p = C_np[t-1,j]
            if np.isfinite(p) and p > 0: equity += qty*p
        nav.append(equity)
        pos_counts.append(len(positions))
        if positions: exposure += 1
    for j,(qty,buy_price,buy_day,pending) in positions.items():
        p = C_np[end-1,j]
        if np.isfinite(p) and p > 0:
            trades.append({"symbol":SYMBOLS[j],"buy_date":str(dates[buy_day].date()),"sell_date":str(dates[end-1].date()),"return_pct":(p/buy_price-1)*100,"sessions":end-1-buy_day,"status":"open_marked_to_close"})
    nav = pd.Series(nav,index=dates[start:end],dtype=float)
    daily = nav.pct_change().dropna()
    years = max((nav.index[-1]-nav.index[0]).days/365.25,1/365.25)
    dd = (nav/nav.cummax()-1).min()*100
    vol = daily.std()*np.sqrt(252)*100 if len(daily)>1 else np.nan
    sharpe = daily.mean()/daily.std()*np.sqrt(252) if len(daily)>1 and daily.std()>0 else np.nan
    metrics = {
      "final_capital":float(nav.iloc[-1]),
      "cagr_pct":float(((nav.iloc[-1]/INITIAL)**(1/years)-1)*100),
      "max_drawdown_pct":float(dd),
      "sharpe":float(sharpe),
      "volatility_pct":float(vol),
      "trades_including_open_mark":len(trades),
      "win_rate_pct":float(np.mean([x["return_pct"]>0 for x in trades])*100) if trades else np.nan,
      "exposure_pct":float(exposure/len(nav)*100),
      "avg_positions":float(np.mean(pos_counts))
    }
    return metrics,nav,trades

rows = []
for fast,slow in [(18,150),(15,150),(20,150)]:
    entry,exit_,strength = make_signal(fast,slow)
    for cost in [0.0,0.0015]:
        m,nav,trades = run_engine(entry,exit_,strength,cost)
        rows.append({"strategy":f"SMA {fast}/{slow}","one_way_cost_pct":cost*100,**m})
        if cost == 0:
            for label,lo,hi in [("2010-2015","2010-01-01","2015-12-31"),("2016-2020","2016-01-01","2020-12-31"),("2021-2026","2021-01-01",END)]:
                a = int(dates.searchsorted(pd.Timestamp(lo)))
                b = int(dates.searchsorted(pd.Timestamp(hi),side="right"))
                if b-a > 2:
                    pm,_,_ = run_engine(entry,exit_,strength,0.0,a,b)
                    rows.append({"strategy":f"SMA {fast}/{slow} [{label}]","one_way_cost_pct":0.0,**pm})

results = pd.DataFrame(rows)
results.to_csv("sma_validation_results.csv",index=False)
print("\n=== VALIDATION RESULTS ===")
print(results.to_string(index=False))
print("\nCSV written: sma_validation_results.csv")
