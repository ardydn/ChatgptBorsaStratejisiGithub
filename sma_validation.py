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


# ---------------- WALK-FORWARD OUT-OF-SAMPLE VALIDATION ----------------
# Parameter grid mirrors the previously tested 72 SMA combinations.
# Parameters are selected only on each training window and evaluated on
# the immediately following untouched test window.
fast_list = [8, 10, 12, 15, 18, 20, 22, 25]
slow_list = [100, 125, 135, 145, 150, 155, 165, 175, 200]
grid = [(f, s) for f in fast_list for s in slow_list if f < s]
assert len(grid) == 72, f"Expected 72 SMA combinations, got {len(grid)}"

walk_rows = []
folds = [
    ("Train 2010-2015 / Test 2016-2020", "2016-01-01", "2021-01-01"),
    ("Train 2010-2020 / Test 2021-2026", "2021-01-01", END),
]

signal_cache = {}
for fast, slow in grid:
    signal_cache[(fast, slow)] = make_signal(fast, slow)

fixed_signal = signal_cache[(18, 150)]

for fold_name, test_start, test_end in folds:
    test_a = int(dates.searchsorted(pd.Timestamp(test_start)))
    test_b = int(dates.searchsorted(pd.Timestamp(test_end), side="right"))
    if test_b - test_a < 100:
        continue

    # Training window ends immediately before the test window.
    train_a = 0
    train_b = test_a
    candidates = []
    for (fast, slow), (entry, exit_, strength) in signal_cache.items():
        train_metrics, _, _ = run_engine(entry, exit_, strength, 0.0, train_a, train_b)
        candidates.append({
            "fast": fast, "slow": slow,
            "train_cagr_pct": train_metrics["cagr_pct"],
            "train_max_drawdown_pct": train_metrics["max_drawdown_pct"],
            "train_sharpe": train_metrics["sharpe"],
            "entry": entry, "exit": exit_, "strength": strength
        })

    # Select strictly on training CAGR; test data is not used for selection.
    best = max(candidates, key=lambda x: x["train_cagr_pct"])
    test_metrics, _, _ = run_engine(
        best["entry"], best["exit"], best["strength"], 0.0, test_a, test_b
    )
    walk_rows.append({
        "fold": fold_name,
        "model": "Train-selected 72-grid winner",
        "selected_sma": f'{best["fast"]}/{best["slow"]}',
        "train_cagr_pct": best["train_cagr_pct"],
        "train_max_drawdown_pct": best["train_max_drawdown_pct"],
        "train_sharpe": best["train_sharpe"],
        **{f"test_{k}": v for k, v in test_metrics.items()}
    })

    fixed_metrics, _, _ = run_engine(
        fixed_signal[0], fixed_signal[1], fixed_signal[2], 0.0, test_a, test_b
    )
    fixed_train, _, _ = run_engine(
        fixed_signal[0], fixed_signal[1], fixed_signal[2], 0.0, train_a, train_b
    )
    walk_rows.append({
        "fold": fold_name,
        "model": "Fixed SMA 18/150",
        "selected_sma": "18/150",
        "train_cagr_pct": fixed_train["cagr_pct"],
        "train_max_drawdown_pct": fixed_train["max_drawdown_pct"],
        "train_sharpe": fixed_train["sharpe"],
        **{f"test_{k}": v for k, v in fixed_metrics.items()}
    })

walkforward = pd.DataFrame(walk_rows)
walkforward.to_csv("sma_walkforward_results.csv", index=False)
print("\\n=== WALK-FORWARD OUT-OF-SAMPLE RESULTS ===")
print(walkforward.to_string(index=False))
print("\\nWalk-forward CSV written: sma_walkforward_results.csv")

results = pd.DataFrame(rows)
results.to_csv("sma_validation_results.csv",index=False)
print("\n=== VALIDATION RESULTS ===")
print(results.to_string(index=False))
print("\nCSV written: sma_validation_results.csv")


# ---------------- ATR-BASED POSITION SIZING EXPERIMENT ----------------
# Hypothesis: inverse-volatility sizing may reduce concentration/drawdown
# without changing SMA 18/150 entry/exit signals or max position count.
H = matrix("high")
L = matrix("low")
prev_c = C.shift(1)
tr = pd.DataFrame(
    np.maximum.reduce([
        (H-L).to_numpy(float),
        (H-prev_c).abs().to_numpy(float),
        (L-prev_c).abs().to_numpy(float)
    ]),
    index=dates, columns=SYMBOLS
)
atr_pct = (tr.rolling(20, min_periods=20).mean() / C).replace([np.inf,-np.inf],np.nan)

def run_atr_sized(entry, exit_, strength, cost=0.0015, start=0, end=None):
    if end is None: end=T
    cash=INITIAL
    positions={}
    nav=[]; counts=[]; exposure=0; trades=[]
    for t in range(start,end):
        if t>start:
            for j in list(positions):
                p=positions[j]
                p["pending"] = p["pending"] or bool(exit_[t-1,j])
                op=O_np[t,j]
                if p["pending"] and np.isfinite(op) and op>0:
                    cash += p["qty"]*op*(1-cost)
                    trades.append((op/p["buy"]-1)*100)
                    del positions[j]
            equity_open=cash
            for j,p in positions.items():
                op=O_np[t,j]
                if not np.isfinite(op) or op<=0: op=C_np[t-1,j]
                if np.isfinite(op) and op>0: equity_open += p["qty"]*op
            slots=MAX_POS-len(positions)
            if slots>0:
                candidates=[j for j in range(N) if j not in positions and entry[t-1,j] and np.isfinite(O_np[t,j]) and O_np[t,j]>0]
                candidates.sort(key=lambda j:strength[t-1,j],reverse=True)
                for j in candidates[:slots]:
                    vol=atr_pct.iloc[t-1,j]
                    all_vol=atr_pct.iloc[t-1].replace(0,np.nan).dropna()
                    med=float(all_vol.median()) if len(all_vol) else np.nan
                    rel=(med/float(vol)) if np.isfinite(vol) and vol>0 and np.isfinite(med) else 1.0
                    # Conservative bounded inverse-volatility tilt: 0.5x–1.5x equal weight.
                    tilt=float(np.clip(rel,0.5,1.5))
                    allocation=min(cash,equity_open/MAX_POS*tilt)
                    if allocation>0:
                        op=O_np[t,j]
                        qty=allocation*(1-cost)/op
                        cash-=allocation
                        positions[j]={"qty":qty,"buy":op,"pending":False}
        equity=cash
        for j,p in positions.items():
            cl=C_np[t,j]
            if not np.isfinite(cl) or cl<=0: cl=C_np[t-1,j] if t>0 else np.nan
            if np.isfinite(cl) and cl>0: equity+=p["qty"]*cl
        nav.append(equity); counts.append(len(positions))
        if positions: exposure+=1
    s=pd.Series(nav,index=dates[start:end],dtype=float)
    d=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    dd=(s/s.cummax()-1).min()*100
    vol=d.std()*np.sqrt(252)*100 if len(d)>1 else np.nan
    sh=d.mean()/d.std()*np.sqrt(252) if len(d)>1 and d.std()>0 else np.nan
    m={"final_capital":float(s.iloc[-1]),"cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
       "max_drawdown_pct":float(dd),"sharpe":float(sh),"volatility_pct":float(vol),
       "closed_trades":len(trades),"win_rate_pct":float(np.mean(np.array(trades)>0)*100) if trades else np.nan,
       "exposure_pct":float(exposure/len(s)*100),"avg_positions":float(np.mean(counts))}
    return m,s

sma18_entry,sma18_exit,sma18_strength=make_signal(18,150)
atr_rows=[]
for label, cost in [("No cost",0.0),("0.15% one-way",0.0015)]:
    for model in ["Equal weight baseline","ATR inverse-vol sizing"]:
        if model=="Equal weight baseline":
            m,_,_=run_engine(sma18_entry,sma18_exit,sma18_strength,cost)
        else:
            m,_=run_atr_sized(sma18_entry,sma18_exit,sma18_strength,cost)
        atr_rows.append({"cost_case":label,"model":model,**m})
atr_results=pd.DataFrame(atr_rows)
atr_results.to_csv("atr_sizing_results.csv",index=False)
print("\\n=== ATR POSITION SIZING EXPERIMENT ===")
print(atr_results.to_string(index=False))
