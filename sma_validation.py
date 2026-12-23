import warnings
# SMA/VWMA research execution marker: ensure workflow runs this revision.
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


# ---------------- FAIR PORTFOLIO COMPARISON: ORIGINAL M1/M2 vs SMA18/150 ----------------
# Original rules are ported from notebook cells 02-03 without changing thresholds:
# RSI14 crosses up 30; M1 bullish candle + volume > SMA20; M2 next session;
# M2 high below M1 close+2*ATR14 and M2 close below upper BB(20,2);
# place M2-close limit for 3 sessions; cancel if ATR target trades first or
# upper BB falls to/below limit; exit at min(ATR target, current upper BB).
# Portfolio adaptation: shared 100k, max 3 positions, one-third equity per slot.
# All signals use completed daily bars; fills use subsequent daily OHLC only.

H = matrix("high")
L = matrix("low")
V = matrix("volume") if "volume" in frames[SYMBOLS[0]].columns else pd.DataFrame(
    {s: pd.to_numeric(frames[s].reindex(dates)["volume"], errors="coerce") for s in SYMBOLS},
    index=dates
)
H_np, L_np, V_np = H.to_numpy(float), L.to_numpy(float), V.to_numpy(float)

def wilder(series, period):
    return series.ewm(alpha=1/period, min_periods=period, adjust=False).mean()

def original_signal_arrays():
    rsi = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
    atr = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
    volma = V.rolling(20, min_periods=20).mean()
    bbmid = C.rolling(20, min_periods=20).mean()
    bbstd = C.rolling(20, min_periods=20).std(ddof=0)
    bbup = bbmid + 2.0*bbstd
    m1 = np.zeros((T,N), dtype=bool)
    target = np.full((T,N), np.nan)
    strength = np.full((T,N), -np.inf)
    for j,sym in enumerate(SYMBOLS):
        close = C[sym]
        delta = close.diff()
        gain = wilder(delta.clip(lower=0),14)
        loss = wilder(-delta.clip(upper=0),14)
        rs = gain/loss.replace(0,np.nan)
        rr = 100-100/(1+rs)
        rr = rr.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
        prevclose = close.shift(1)
        tr = pd.concat([(H[sym]-L[sym]),(H[sym]-prevclose).abs(),(L[sym]-prevclose).abs()],axis=1).max(axis=1)
        aa = wilder(tr,14)
        rsi[sym], atr[sym] = rr,aa
        cross = (rr.shift(1)<30)&(rr>=30)
        m1[:,j] = (cross & (C[sym]>=O[sym]) & (V[sym]>volma[sym]) & aa.notna()).fillna(False).to_numpy(bool)
        target[:,j] = (close+2.0*aa).to_numpy(float)
        strength[:,j] = ((V[sym]/volma[sym]) + (rr-30.0)/100.0).to_numpy(float)
    return m1,target,bbup.to_numpy(float),strength

ORIG_M1, ORIG_TARGET, BB_UP, ORIG_STRENGTH = original_signal_arrays()

def run_original_portfolio(cost=0.0015, start=0, end=None):
    if end is None: end=T
    cash=float(INITIAL); positions={}; pending={}
    nav=[]; trade_rows=[]; counts=[]; exposure=0
    for t in range(start,end):
        # 1) Existing positions: exit checks use today's completed OHLC.
        for j in list(positions):
            p=positions[j]
            if t>p["entry_i"] and np.isfinite(BB_UP[t,j]):
                level=min(p["target"],BB_UP[t,j])
                exit_price=None
                if O_np[t,j]>=level: exit_price=O_np[t,j]
                elif H_np[t,j]>=level: exit_price=level
                if exit_price is not None:
                    cash += p["qty"]*exit_price*(1-cost)
                    trade_rows.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                        "exit_date":str(dates[t].date()),"return_pct":(exit_price/p["buy"]-1)*100,
                        "holding_days":t-p["entry_i"],"status":"closed"})
                    del positions[j]
        # 2) Pending orders: cancellation checks precede fill, as original notebook.
        filled_today=[]
        for j in list(pending):
            q=pending[j]
            q["age"] += 1
            if H_np[t,j]>=q["target"]:
                del pending[j]; continue
            if np.isfinite(BB_UP[t,j]) and BB_UP[t,j]<=q["limit"]:
                del pending[j]; continue
            fill=None
            if O_np[t,j]<=q["limit"]: fill=O_np[t,j]
            elif L_np[t,j]<=q["limit"]: fill=q["limit"]
            if fill is not None:
                filled_today.append((j,fill,q))
                del pending[j]
            elif q["age"]>=3:
                del pending[j]
        # 3) Allocate to fills, respecting 3 concurrent slots.
        for j,fill,q in sorted(filled_today,key=lambda x:x[2]["strength"],reverse=True):
            if j in positions or len(positions)>=MAX_POS: continue
            equity_now=cash+sum(x["qty"]*C_np[t,k] for k,x in positions.items() if np.isfinite(C_np[t,k]))
            allocation=min(cash,equity_now/MAX_POS)
            if allocation<=0: continue
            qty=allocation*(1-cost)/fill
            cash-=allocation
            positions[j]={"qty":qty,"buy":fill,"entry_i":t,"target":q["target"],
                          "m1_i":q["m1_i"],"m2_i":q["m2_i"]}
        # 4) M1 signals at today's close create an M2 check for next session.
        # M2 is evaluated now only from the immediately preceding day's M1.
        # If no order is already pending for this symbol, evaluate M2.
        for j in range(N):
            if j in positions or j in pending: continue
            if t>start and ORIG_M1[t-1,j]:
                tgt=ORIG_TARGET[t-1,j]
                if np.isfinite(tgt) and H_np[t,j]<tgt and np.isfinite(BB_UP[t,j]) and C_np[t,j]<BB_UP[t,j]:
                    pending[j]={"limit":C_np[t,j],"target":tgt,"age":0,"m1_i":t-1,"m2_i":t,"strength":ORIG_STRENGTH[t-1,j]}
        # 5) Mark portfolio to market at close.
        equity=cash
        for j,p in positions.items():
            mark=C_np[t,j]
            if np.isfinite(mark) and mark>0: equity+=p["qty"]*mark
        nav.append(equity); counts.append(len(positions))
        if positions: exposure+=1
    # Open positions marked to final close, not force-sold.
    for j,p in positions.items():
        last=C_np[end-1,j]
        if np.isfinite(last) and last>0:
            trade_rows.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                "exit_date":str(dates[end-1].date()),"return_pct":(last/p["buy"]-1)*100,
                "holding_days":end-1-p["entry_i"],"status":"open_marked"})
    s=pd.Series(nav,index=dates[start:end],dtype=float)
    d=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    dd=(s/s.cummax()-1).min()*100
    sh=d.mean()/d.std()*np.sqrt(252) if len(d)>1 and d.std()>0 else np.nan
    downside=d[d<0].std()
    so=d.mean()/downside*np.sqrt(252) if len(d)>1 and downside>0 else np.nan
    m={"final_capital":float(s.iloc[-1]),"cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
       "max_drawdown_pct":float(dd),"sharpe":float(sh),"sortino":float(so),
       "trades":len(trade_rows),"closed_trades":sum(x["status"]=="closed" for x in trade_rows),
       "win_rate_pct":float(np.mean([x["return_pct"]>0 for x in trade_rows])*100) if trade_rows else np.nan,
       "exposure_pct":float(exposure/len(s)*100),"avg_positions":float(np.mean(counts)),
       "pending_at_end":len(pending)}
    return m,s,trade_rows

def run_buyhold_portfolio(cost=0.0015,start=0,end=None):
    if end is None: end=T
    cash=INITIAL
    first=O_np[start]
    valid=[j for j in range(N) if np.isfinite(first[j]) and first[j]>0]
    alloc=INITIAL/len(valid)
    pos={j:alloc*(1-cost)/first[j] for j in valid}
    cash-=alloc*len(valid)
    vals=[]
    for t in range(start,end):
        equity=cash
        for j,q in pos.items():
            px=C_np[t,j]
            if np.isfinite(px) and px>0: equity+=q*px
        vals.append(equity)
    s=pd.Series(vals,index=dates[start:end],dtype=float)
    d=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    m={"final_capital":float(s.iloc[-1]),"cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
       "max_drawdown_pct":float((s/s.cummax()-1).min()*100),
       "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan,
       "sortino":float(d.mean()/d[d<0].std()*np.sqrt(252)) if len(d)>1 and d[d<0].std()>0 else np.nan,
       "trades":len(valid),"closed_trades":0,"win_rate_pct":np.nan,"exposure_pct":100.0,
       "avg_positions":float(len(valid)),"pending_at_end":0}
    return m,s

# Full sample and chronological subperiods. SMA and original system use same
# shared capital, three slots, 0.15% one-way transaction cost and daily marks.
sma_e,sma_x,sma_strength=make_signal(18,150)
periods=[("Full 2010-2026","2010-01-01",END),
         ("2010-2015","2010-01-01","2016-01-01"),
         ("2016-2020","2016-01-01","2021-01-01"),
         ("2021-2026","2021-01-01",END)]
fair_rows=[]
for label,lo,hi in periods:
    a=int(dates.searchsorted(pd.Timestamp(lo)))
    b=int(dates.searchsorted(pd.Timestamp(hi),side="left"))
    if b-a<30: continue
    om,onav,otr=run_original_portfolio(0.0015,a,b)
    sm,snav,strades=run_engine(sma_e,sma_x,sma_strength,0.0015,a,b)
    sd=snav.pct_change().dropna()
    sm["sortino"]=float(sd.mean()/sd[sd<0].std()*np.sqrt(252)) if len(sd)>1 and sd[sd<0].std()>0 else np.nan
    sm["trades"]=len(strades)
    sm["closed_trades"]=sum(x.get("status")=="closed" for x in strades)
    bm,bnav=run_buyhold_portfolio(0.0015,a,b)
    for model,metrics in [("Original RSI-M1-M2",om),("SMA 18/150",sm),("Equal-weight buy&hold",bm)]:
        fair_rows.append({"period":label,"model":model,**metrics})
fair_df=pd.DataFrame(fair_rows)
fair_df.to_csv("fair_strategy_comparison.csv",index=False)
print("\n=== FAIR PORTFOLIO COMPARISON (0.15% ONE-WAY COST) ===")
print(fair_df.to_string(index=False))
print("\nCSV written: fair_strategy_comparison.csv")

# Re-run fair comparison after fixing pending-order strength metadata.


# ---------------- NEW FAMILY: DAILY TREND-PULLBACK RECLAIM ----------------
# Distinct from the previously tested SMA crossovers and RSI oversold systems.
# Entry: established rising long trend + intermediate trend + pullback toward
# EMA20 in recent sessions + bullish reclaim. Exits are close-confirmed and
# filled at the next open, so no same-bar look-ahead.
ema10=C.ewm(span=10,adjust=False,min_periods=10).mean()
ema20=C.ewm(span=20,adjust=False,min_periods=20).mean()
ema50=C.ewm(span=50,adjust=False,min_periods=50).mean()
sma150=C.rolling(150,min_periods=150).mean()
trend_up=(C>sma150)&(sma150>sma150.shift(20))&(ema20>ema50)
recent_touch=(L.rolling(5,min_periods=1).min()<=ema20*1.015)
rsi14=pd.DataFrame(index=dates,columns=SYMBOLS,dtype=float)
for _j,_sym in enumerate(SYMBOLS):
    _delta=C[_sym].diff()
    _gain=wilder(_delta.clip(lower=0),14)
    _loss=wilder(-_delta.clip(upper=0),14)
    _rs=_gain/_loss.replace(0,np.nan)
    rsi14[_sym]=(100-100/(1+_rs)).mask((_loss==0)&(_gain>0),100).mask((_gain==0)&(_loss>0),0)

pullback_rows=[]
pullback_trade_rows=[]
for rsi_floor in [35,40,45]:
    # Close crosses back above EMA20 after a recent EMA20-area pullback.
    reclaim=(C>ema20)&(C.shift(1)<=ema20.shift(1))&recent_touch&trend_up&(rsi14>=rsi_floor)
    entry=reclaim.fillna(False).to_numpy(bool)
    for exit_mode in ["EMA20_close","EMA50_close","EMA20_or_RSI45"]:
        if exit_mode=="EMA20_close":
            exit_signal=(C<ema20).fillna(False).to_numpy(bool)
        elif exit_mode=="EMA50_close":
            exit_signal=(C<ema50).fillna(False).to_numpy(bool)
        else:
            exit_signal=((C<ema20)|(rsi14<45)).fillna(False).to_numpy(bool)
        strength=((C-sma150)/C).replace([np.inf,-np.inf],np.nan).fillna(-999).to_numpy(float)
        met,nav,trades=run_engine(entry,exit_signal,strength,0.0015)
        closed=[x for x in trades if x.get("status")=="closed"]
        durations=[x["sessions"] for x in closed]
        rets=[x["return_pct"] for x in closed]
        met.update({
            "avg_closed_holding_sessions":float(np.mean(durations)) if durations else np.nan,
            "median_closed_holding_sessions":float(np.median(durations)) if durations else np.nan,
            "p90_closed_holding_sessions":float(np.percentile(durations,90)) if durations else np.nan,
            "avg_closed_trade_return_pct":float(np.mean(rets)) if rets else np.nan,
            "profit_factor":float(sum(x for x in rets if x>0)/abs(sum(x for x in rets if x<0))) if any(x<0 for x in rets) else np.nan,
            "closed_trades_only":len(closed)
        })
        pullback_rows.append({"strategy":f"TrendPullback RSI>={rsi_floor} / {exit_mode}",**met})
        for x in trades:
            pullback_trade_rows.append({"strategy":f"TrendPullback RSI>={rsi_floor} / {exit_mode}",**x})
pullback_df=pd.DataFrame(pullback_rows).sort_values(["sharpe","cagr_pct"],ascending=False)
pullback_df.to_csv("daily_trend_pullback_results.csv",index=False)
pd.DataFrame(pullback_trade_rows).to_csv("daily_trend_pullback_trades.csv",index=False)
print("\\n=== NEW DAILY TREND-PULLBACK FAMILY (0.15% ONE-WAY COST) ===")
print(pullback_df.to_string(index=False))
print("\\nCSV written: daily_trend_pullback_results.csv and daily_trend_pullback_trades.csv")


# ---------------- ORIGINAL STRATEGY: M1 / M2 ABLATION ----------------
# Test whether the one-day M2 wait/filter adds value, and isolate each M2
# eligibility condition. M1 itself remains identical in every variant.
# M1: RSI14 crosses above 30, bullish/flat candle, volume > SMA20, ATR valid.
# M2 baseline: next day's High < M1 ATR target AND Close < upper BB.
# Extra diagnostics: M2 bullish candle and M2 volume confirmation are tested
# separately; they were NOT part of the original notebook's M2 definition.
VOL_MA20 = V.rolling(20, min_periods=20).mean().to_numpy(float)

def run_m1_m2_ablation(mode, cost=0.0015, start=0, end=None):
    if end is None: end=T
    cash=float(INITIAL); positions={}; pending={}
    nav=[]; counts=[]; exposure=0; trades=[]
    m1_count=0; m2_seen=0; m2_pass=0; order_count=0
    for t in range(start,end):
        # Existing positions: close-confirmed target exit, executable today.
        for j in list(positions):
            p=positions[j]
            if t>p["entry_i"] and np.isfinite(BB_UP[t,j]):
                level=min(p["target"],BB_UP[t,j])
                px=None
                if O_np[t,j]>=level: px=O_np[t,j]
                elif H_np[t,j]>=level: px=level
                if px is not None:
                    cash += p["qty"]*px*(1-cost)
                    trades.append({"symbol":SYMBOLS[j],"entry_i":p["entry_i"],
                        "exit_i":t,"return_pct":(px/p["buy"]*(1-cost)/(1+cost)-1)*100,
                        "sessions":t-p["entry_i"],"status":"closed"})
                    del positions[j]
        # Pending limit orders: same cancellation/fill priority for all variants.
        fills=[]
        for j in list(pending):
            q=pending[j]; q["age"] += 1
            if H_np[t,j]>=q["target"]:
                del pending[j]; continue
            if np.isfinite(BB_UP[t,j]) and BB_UP[t,j]<=q["limit"]:
                del pending[j]; continue
            px=None
            if O_np[t,j]<=q["limit"]: px=O_np[t,j]
            elif L_np[t,j]<=q["limit"]: px=q["limit"]
            if px is not None:
                fills.append((j,px,q))
                del pending[j]
            elif q["age"]>=3:
                del pending[j]
        # Match the original engine: when several orders fill together,
        # allocate scarce slots by M1 signal strength, not ticker order.
        for j,px,q in sorted(fills,key=lambda x:x[2]["strength"],reverse=True):
            if j in positions or len(positions)>=MAX_POS: continue
            equity=cash+sum(x["qty"]*C_np[t,k] for k,x in positions.items()
                            if np.isfinite(C_np[t,k]))
            alloc=min(cash,equity/MAX_POS)
            if alloc>0:
                qty=alloc*(1-cost)/px
                cash-=alloc
                positions[j]={"qty":qty,"buy":px,"entry_i":t,"target":q["target"]}
        # New signals/orders at today's close. All variants use completed bars.
        for j in range(N):
            if j in positions or j in pending: continue
            if mode=="M1_ONLY":
                if ORIG_M1[t,j]:
                    m1_count+=1; order_count+=1
                    pending[j]={"limit":C_np[t,j],"target":ORIG_TARGET[t,j],"age":0,"strength":ORIG_STRENGTH[t,j]}
                continue
            if t<=start or not ORIG_M1[t-1,j]: continue
            m1_count+=1; m2_seen+=1
            atr_ok=H_np[t,j] < ORIG_TARGET[t-1,j]
            bb_ok=np.isfinite(BB_UP[t,j]) and C_np[t,j] < BB_UP[t,j]
            green_ok=C_np[t,j]>=O_np[t,j]
            vol_ok=np.isfinite(VOL_MA20[t,j]) and V_np[t,j]>VOL_MA20[t,j]
            if mode in ("M1_M2_BASE","M2_NO_ATR","M2_NO_BB","M2_NONE","M2_GREEN","M2_VOLUME"):
                pass
            if mode=="M1_M2_BASE": accepted=atr_ok and bb_ok
            elif mode=="M2_NO_ATR": accepted=bb_ok
            elif mode=="M2_NO_BB": accepted=atr_ok
            elif mode=="M2_NONE": accepted=True
            elif mode=="M2_GREEN": accepted=atr_ok and bb_ok and green_ok
            elif mode=="M2_VOLUME": accepted=atr_ok and bb_ok and vol_ok
            else: raise ValueError("Unknown ablation mode: "+mode)
            if accepted:
                m2_pass+=1; order_count+=1
                pending[j]={"limit":C_np[t,j],"target":ORIG_TARGET[t-1,j],"age":0,"strength":ORIG_STRENGTH[t-1,j]}
        equity=cash
        for j,p in positions.items():
            px=C_np[t,j]
            if np.isfinite(px) and px>0: equity+=p["qty"]*px
        nav.append(equity); counts.append(len(positions))
        if positions: exposure+=1
    s=pd.Series(nav,index=dates[start:end],dtype=float)
    daily=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    closed=[x for x in trades if x["status"]=="closed"]
    rets=[x["return_pct"] for x in closed]
    losses=sum(x for x in rets if x<0)
    metrics={
        "final_capital":float(s.iloc[-1]),
        "cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
        "max_drawdown_pct":float((s/s.cummax()-1).min()*100),
        "sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if len(daily)>1 and daily.std()>0 else np.nan,
        "closed_trades":len(closed),
        "win_rate_pct":float(np.mean(np.array(rets)>0)*100) if rets else np.nan,
        "profit_factor":float(sum(x for x in rets if x>0)/abs(losses)) if losses<0 else np.nan,
        "avg_holding_sessions":float(np.mean([x["sessions"] for x in closed])) if closed else np.nan,
        "median_holding_sessions":float(np.median([x["sessions"] for x in closed])) if closed else np.nan,
        "exposure_pct":float(exposure/len(s)*100),
        "avg_positions":float(np.mean(counts)),
        "m1_events":m1_count,"m2_checks":m2_seen,"m2_passes":m2_pass,
        "orders_created":order_count,"pending_at_end":len(pending)
    }
    return metrics,s,closed

ablation_modes=[
    ("M1 only (no M2 wait)","M1_ONLY"),
    ("Original M1 + M2","M1_M2_BASE"),
    ("M1 + M2 without ATR ceiling","M2_NO_ATR"),
    ("M1 + M2 without Bollinger filter","M2_NO_BB"),
    ("M1 + unconditional next-day M2","M2_NONE"),
    ("M1 + M2 plus bullish candle","M2_GREEN"),
    ("M1 + M2 plus volume confirmation","M2_VOLUME")
]
ablation_rows=[]
ablation_trades=[]
for label,mode in ablation_modes:
    met,nav,trades=run_m1_m2_ablation(mode,0.0015)
    ablation_rows.append({"variant":label,"mode":mode,**met})
    for tr in trades:
        ablation_trades.append({"variant":label,"symbol":tr["symbol"],
            "entry_date":str(dates[tr["entry_i"]].date()),
            "exit_date":str(dates[tr["exit_i"]].date()),
            **{k:v for k,v in tr.items() if k not in ("symbol","entry_i","exit_i")}})
ablation_df=pd.DataFrame(ablation_rows).sort_values(["sharpe","cagr_pct"],ascending=False)
ablation_df.to_csv("m1_m2_ablation_results.csv",index=False)
pd.DataFrame(ablation_trades).to_csv("m1_m2_ablation_trades.csv",index=False)
print("\\n=== M1/M2 ABLATION (0.15% ONE-WAY COST) ===")
print(ablation_df.to_string(index=False))
print("\\nCSV written: m1_m2_ablation_results.csv and m1_m2_ablation_trades.csv")


# ---------------- M1/M2 ROBUSTNESS BY CHRONOLOGICAL SUBPERIOD ----------------
# No parameter tuning: compare the two primary variants in fixed time slices.
m1m2_period_rows=[]
for period_name,lo,hi in [
    ("2010-2015","2010-01-01","2016-01-01"),
    ("2016-2020","2016-01-01","2021-01-01"),
    ("2021-2026","2021-01-01",END)
]:
    a=int(dates.searchsorted(pd.Timestamp(lo)))
    b=int(dates.searchsorted(pd.Timestamp(hi),side="left"))
    for label,mode in [
        ("M1 only (no M2 wait)","M1_ONLY"),
        ("Original M1 + M2","M1_M2_BASE")
    ]:
        met,_,_=run_m1_m2_ablation(mode,0.0015,a,b)
        m1m2_period_rows.append({"period":period_name,"strategy":label,**met})
    # Common benchmark on identical dates, cost, and portfolio capacity.
    sm,_,st=run_engine(sma_e,sma_x,sma_strength,0.0015,a,b)
    sm["closed_trades"]=sum(x.get("status")=="closed" for x in st)
    m1m2_period_rows.append({"period":period_name,"strategy":"SMA 18/150",**sm})
    bm,_=run_buyhold_portfolio(0.0015,a,b)
    m1m2_period_rows.append({"period":period_name,"strategy":"Equal-weight buy&hold",**bm})
m1m2_period_df=pd.DataFrame(m1m2_period_rows)
m1m2_period_df.to_csv("m1_m2_subperiod_results.csv",index=False)
print("\\n=== M1/M2 FIXED SUBPERIOD ROBUSTNESS ===")
print(m1m2_period_df.to_string(index=False))
print("\\nCSV written: m1_m2_subperiod_results.csv")


# ---------------- SMA 18/150: EXIT-RULE RESEARCH ----------------
# Keep the exact SMA18/150 entry signal. Change ONLY the exit rule.
# Signal is confirmed on close and executed at the following session open,
# using run_engine's existing no-lookahead execution convention.
sma18_line=C.rolling(18,min_periods=18).mean()
sma50_line=C.rolling(50,min_periods=50).mean()
ema20_line=C.ewm(span=20,adjust=False,min_periods=20).mean()
bb_mid_line=C.rolling(20,min_periods=20).mean()
_prev_close=C.shift(1)
_trange_exit=pd.DataFrame(np.maximum.reduce([
    (H-L).to_numpy(float),
    (H-_prev_close).abs().to_numpy(float),
    (L-_prev_close).abs().to_numpy(float)
]),index=dates,columns=SYMBOLS)
atr20_line=_trange_exit.rolling(20,min_periods=20).mean()
hh22=H.rolling(22,min_periods=22).max()
exit_rules={
    "Original SMA18 below SMA150": sma_x,
    "Close below SMA18": (C<sma18_line).fillna(False).to_numpy(bool),
    "Close below EMA20": (C<ema20_line).fillna(False).to_numpy(bool),
    "Close below SMA50": (C<sma50_line).fillna(False).to_numpy(bool),
    "Close below BB mid (SMA20)": (C<bb_mid_line).fillna(False).to_numpy(bool),
    "Chandelier 22d high - 3ATR": (C<(hh22-3.0*atr20_line)).fillna(False).to_numpy(bool),
    "Chandelier 22d high - 2.5ATR": (C<(hh22-2.5*atr20_line)).fillna(False).to_numpy(bool),
}
sma_exit_rows=[]
sma_exit_trades=[]
for exit_name,exit_arr in exit_rules.items():
    for cost in [0.0015]:
        met,nav,trades=run_engine(sma_e,exit_arr,sma_strength,cost)
        closed=[x for x in trades if x.get("status")=="closed"]
        durations=[x["sessions"] for x in closed]
        returns=[x["return_pct"] for x in closed]
        met.update({
            "closed_trades":len(closed),
            "avg_closed_holding_sessions":float(np.mean(durations)) if durations else np.nan,
            "median_closed_holding_sessions":float(np.median(durations)) if durations else np.nan,
            "max_closed_holding_sessions":int(max(durations)) if durations else np.nan,
            "closed_win_rate_pct":float(np.mean(np.array(returns)>0)*100) if returns else np.nan,
            "closed_profit_factor":float(sum(x for x in returns if x>0)/abs(sum(x for x in returns if x<0))) if any(x<0 for x in returns) else np.nan
        })
        sma_exit_rows.append({"exit_rule":exit_name,"one_way_cost_pct":cost*100,**met})
        for x in trades:
            sma_exit_trades.append({"exit_rule":exit_name,**x})
sma_exit_df=pd.DataFrame(sma_exit_rows).sort_values(["sharpe","cagr_pct"],ascending=False)
sma_exit_df.to_csv("sma_18_150_exit_comparison.csv",index=False)
pd.DataFrame(sma_exit_trades).to_csv("sma_18_150_exit_trades.csv",index=False)
print("\\n=== SMA 18/150 EXIT-RULE COMPARISON ===")
print(sma_exit_df.to_string(index=False))
print("\\nCSV written: sma_18_150_exit_comparison.csv and sma_18_150_exit_trades.csv")





# ---------------- SMA_VWMA CROSSOVER FAMILY RESEARCH ----------------
# Compare SMA, VWMA and mixed fast/slow averages under identical portfolio rules.
# VWMA = rolling sum(close*volume) / rolling sum(volume). Volume is taken from
# the same adjusted-price history source as OHLC; coverage is reported below.
vol_positive=V.where(V>0)
volume_coverage=float(vol_positive.notna().sum().sum()/max(V.size,1)*100)
volume_zero_pct=float((V.fillna(0)<=0).sum().sum()/max(V.size,1)*100)
print(f"\\nVOLUME COVERAGE: positive observations={volume_coverage:.2f}% | zero/missing={volume_zero_pct:.2f}%")
_ma_cache={}
def get_ma(kind,period):
    key=(kind,period)
    if key in _ma_cache: return _ma_cache[key]
    if kind=="SMA":
        line=C.rolling(period,min_periods=period).mean()
    elif kind=="VWMA":
        numerator=(C*vol_positive).rolling(period,min_periods=period).sum()
        denominator=vol_positive.rolling(period,min_periods=period).sum()
        line=numerator/denominator.replace(0,np.nan)
    else:
        raise ValueError(kind)
    _ma_cache[key]=line
    return line

# Compact, predeclared neighborhood around the user's 18/150 baseline.
fast_periods=[15,18,21]
slow_periods=[125,150,175]
ma_types=["SMA","VWMA"]
bb20_mid=C.rolling(20,min_periods=20).mean()
bb20_std=C.rolling(20,min_periods=20).std(ddof=0)
bb20_up=bb20_mid+2*bb20_std
bb20_lo=bb20_mid-2*bb20_std
sma50_ref=C.rolling(50,min_periods=50).mean()
exit_library={
    "paired_average_cross":None,
    "close_below_SMA50":(C<sma50_ref).fillna(False).to_numpy(bool),
    "BB_lower_close_cross":((C<bb20_lo)&(C.shift(1)>=bb20_lo.shift(1))).fillna(False).to_numpy(bool),
    "BB_upper_close_cross":((C<bb20_up)&(C.shift(1)>=bb20_up.shift(1))).fillna(False).to_numpy(bool),
}
ma_rows=[]; ma_trades=[]; ma_signal_cache={}
for fast_kind in ma_types:
  for slow_kind in ma_types:
    for fast_n in fast_periods:
      for slow_n in slow_periods:
        if fast_n>=slow_n: continue
        fast_line=get_ma(fast_kind,fast_n)
        slow_line=get_ma(slow_kind,slow_n)
        entry_arr=((fast_line>slow_line)&(fast_line.shift(1)<=slow_line.shift(1))).fillna(False).to_numpy(bool)
        paired_exit=((fast_line<slow_line)&(fast_line.shift(1)>=slow_line.shift(1))).fillna(False).to_numpy(bool)
        strength_arr=((fast_line-slow_line)/C).replace([np.inf,-np.inf],np.nan).fillna(-999).to_numpy(float)
        model=f"{fast_kind}{fast_n}/{slow_kind}{slow_n}"
        ma_signal_cache[model]=(entry_arr,paired_exit,strength_arr)
        for exit_name,exit_arr in exit_library.items():
            actual_exit=paired_exit if exit_arr is None else exit_arr
            metrics,nav,trades=run_engine(entry_arr,actual_exit,strength_arr,0.0015)
            closed=[x for x in trades if x.get("status")=="closed"]
            durations=[x["sessions"] for x in closed]
            returns=[x["return_pct"] for x in closed]
            metrics.update({
                "closed_trades":len(closed),
                "avg_holding_sessions":float(np.mean(durations)) if durations else np.nan,
                "median_holding_sessions":float(np.median(durations)) if durations else np.nan,
                "max_holding_sessions":int(max(durations)) if durations else np.nan,
                "closed_win_rate_pct":float(np.mean(np.array(returns)>0)*100) if returns else np.nan,
                "profit_factor":float(sum(x for x in returns if x>0)/abs(sum(x for x in returns if x<0))) if any(x<0 for x in returns) else np.nan
            })
            ma_rows.append({"model":model,"fast_type":fast_kind,"slow_type":slow_kind,
                "fast_period":fast_n,"slow_period":slow_n,"exit_rule":exit_name,
                "one_way_cost_pct":0.15,**metrics})
            for trade in trades:
                ma_trades.append({"model":model,"exit_rule":exit_name,**trade})
ma_df=pd.DataFrame(ma_rows)
ma_df.to_csv("sma_vwma_crossover_results.csv",index=False)
pd.DataFrame(ma_trades).to_csv("sma_vwma_crossover_trades.csv",index=False)
print("\\n=== SMA/VWMA CROSSOVER FAMILY: TOP BY CAGR ===")
print(ma_df.sort_values(["cagr_pct","sharpe"],ascending=False).head(20).to_string(index=False))
print("\\n=== SMA18/150 AND VWMA18/150 COMPARISON ===")
print(ma_df[ma_df["model"].isin(["SMA18/SMA150","VWMA18/VWMA150","VWMA18/SMA150","SMA18/VWMA150"])].sort_values(["model","cagr_pct"],ascending=[True,False]).to_string(index=False))

# Chronological walk-forward: choose on training CAGR, evaluate only on the
# subsequent test period. Include fixed SMA18/SMA150 as a non-optimized anchor.
wf_ma_rows=[]
for fold,train_end,test_start,test_end in [
    ("Train 2010-2015 / Test 2016-2020","2016-01-01","2016-01-01","2021-01-01"),
    ("Train 2010-2020 / Test 2021-2026","2021-01-01","2021-01-01",END)
]:
    train_b=int(dates.searchsorted(pd.Timestamp(train_end)))
    test_a=int(dates.searchsorted(pd.Timestamp(test_start)))
    test_b=int(dates.searchsorted(pd.Timestamp(test_end),side="right"))
    train_candidates=[]
    for model,(ent,paired,strength_arr) in ma_signal_cache.items():
        # Select both MA pair and exit rule using training data only.
        for exit_name,exit_arr in exit_library.items():
            ex=paired if exit_arr is None else exit_arr
            tm,_,_=run_engine(ent,ex,strength_arr,0.0015,0,train_b)
            train_candidates.append((tm["cagr_pct"],model,exit_name,ent,ex,strength_arr,tm))
    best=max(train_candidates,key=lambda z:z[0])
    bm,_,bt=run_engine(best[3],best[4],best[5],0.0015,test_a,test_b)
    wf_ma_rows.append({"fold":fold,"selection":"Train-selected SMA/VWMA family",
        "selected_model":best[1],"selected_exit":best[2],
        "train_cagr_pct":best[0],"test_cagr_pct":bm["cagr_pct"],
        "test_max_drawdown_pct":bm["max_drawdown_pct"],"test_sharpe":bm["sharpe"],
        "test_trades":bm["trades_including_open_mark"]})
    fixed=ma_signal_cache["SMA18/SMA150"]
    fm,_,_=run_engine(fixed[0],fixed[1],fixed[2],0.0015,test_a,test_b)
    wf_ma_rows.append({"fold":fold,"selection":"Fixed SMA18/150 baseline",
        "selected_model":"SMA18/SMA150","selected_exit":"paired_average_cross",
        "train_cagr_pct":np.nan,"test_cagr_pct":fm["cagr_pct"],
        "test_max_drawdown_pct":fm["max_drawdown_pct"],"test_sharpe":fm["sharpe"],
        "test_trades":fm["trades_including_open_mark"]})
wf_ma_df=pd.DataFrame(wf_ma_rows)
wf_ma_df.to_csv("sma_vwma_walkforward_results.csv",index=False)
print("\\n=== SMA/VWMA WALK-FORWARD ===")
print(wf_ma_df.to_string(index=False))
print("\\nCSV written: sma_vwma_crossover_results.csv, sma_vwma_crossover_trades.csv, sma_vwma_walkforward_results.csv")


# ---------------- SMA18/150 BOLLINGER EXIT RESEARCH ----------------
# Keep SMA18/150 entry fixed. Compare distinct Bollinger-based exit signals.
# All close/high signals are confirmed at t-1 and filled at t open.
bb_mid_exit=C.rolling(20,min_periods=20).mean()
bb_std_exit=C.rolling(20,min_periods=20).std(ddof=0)
bb_upper_exit=bb_mid_exit+2.0*bb_std_exit
bb_lower_exit=bb_mid_exit-2.0*bb_std_exit
bb_upper_touch=(H>=bb_upper_exit).fillna(False).to_numpy(bool)
bb_upper_crossdown=((C<bb_upper_exit)&(C.shift(1)>=bb_upper_exit.shift(1))).fillna(False).to_numpy(bool)
bb_mid_crossdown=((C<bb_mid_exit)&(C.shift(1)>=bb_mid_exit.shift(1))).fillna(False).to_numpy(bool)
bb_lower_crossdown=((C<bb_lower_exit)&(C.shift(1)>=bb_lower_exit.shift(1))).fillna(False).to_numpy(bool)
bb_exit_rules={
    "BB upper band touched (next open exit)":bb_upper_touch,
    "Close crosses below BB upper (20,2)":bb_upper_crossdown,
    "Close crosses below BB middle (20,2)":bb_mid_crossdown,
    "Close crosses below BB lower (20,2)":bb_lower_crossdown,
}
bb_exit_rows=[]; bb_exit_trades=[]
for bb_name,bb_signal in bb_exit_rules.items():
    met,nav,trades=run_engine(sma_e,bb_signal,sma_strength,0.0015)
    closed=[x for x in trades if x.get("status")=="closed"]
    dur=[x["sessions"] for x in closed]
    ret=[x["return_pct"] for x in closed]
    met.update({
        "closed_trades":len(closed),
        "avg_closed_holding_sessions":float(np.mean(dur)) if dur else np.nan,
        "median_closed_holding_sessions":float(np.median(dur)) if dur else np.nan,
        "max_closed_holding_sessions":int(max(dur)) if dur else np.nan,
        "closed_win_rate_pct":float(np.mean(np.array(ret)>0)*100) if ret else np.nan
    })
    bb_exit_rows.append({"exit_rule":bb_name,"one_way_cost_pct":0.15,**met})
    for trade in trades: bb_exit_trades.append({"exit_rule":bb_name,**trade})
bb_exit_df=pd.DataFrame(bb_exit_rows).sort_values(["sharpe","cagr_pct"],ascending=False)
bb_exit_df.to_csv("sma_18_150_bollinger_exit_results.csv",index=False)
pd.DataFrame(bb_exit_trades).to_csv("sma_18_150_bollinger_exit_trades.csv",index=False)
print("\\n=== SMA18/150 BOLLINGER EXIT RESEARCH ===")
print(bb_exit_df.to_string(index=False))
print("\\nCSV written: sma_18_150_bollinger_exit_results.csv and sma_18_150_bollinger_exit_trades.csv")

# ---------------- POSITION-AWARE ATR TRAILING STOP ----------------
# Fixed SMA18/150 entry. Stops are calculated only from information available
# at the prior close, then checked against today's open/low (no look-ahead).
# Stop ratchets upward only. If the market gaps below the stop, fill at open;
# otherwise a touch fills at the stop. SMA50 close signal is also next-open.
def run_sma_atr_trailing(mult, use_sma50=False, cost=0.0015, start=0, end=None):
    if end is None: end=T
    cash=float(INITIAL); positions={}; nav=[]; counts=[]; exposure=0; trades=[]
    for t in range(start,end):
        exited=set()
        if t>start:
            # Exit decisions for positions carried from the previous session.
            for j in list(positions):
                p=positions[j]
                op=O_np[t,j]; lo=L_np[t,j]
                sma_exit=bool((C.iloc[t-1,j] < sma50_line.iloc[t-1,j])) if use_sma50 and pd.notna(sma50_line.iloc[t-1,j]) else False
                stop=p["stop"]
                stop_hit=np.isfinite(op) and np.isfinite(lo) and (op<=stop or lo<=stop)
                if sma_exit or stop_hit:
                    if sma_exit:
                        fill=op if np.isfinite(op) and op>0 else stop
                    elif op<=stop:
                        fill=op
                    else:
                        fill=stop
                    cash += p["qty"]*fill*(1-cost)
                    trades.append({"symbol":SYMBOLS[j],"buy_date":str(dates[p["buy_day"]].date()),
                        "sell_date":str(dates[t].date()),"return_pct":(fill/p["buy"]*(1-cost)/(1+cost)-1)*100,
                        "sessions":t-p["buy_day"],"exit_reason":"SMA50" if sma_exit else "ATR_STOP","status":"closed"})
                    del positions[j]; exited.add(j)
                else:
                    # Today's high and ATR are used only to set tomorrow's stop.
                    h=H_np[t,j]
                    atr=float(atr20_line.iloc[t,j]) if pd.notna(atr20_line.iloc[t,j]) else np.nan
                    if np.isfinite(h): p["highwater"]=max(p["highwater"],h)
                    if np.isfinite(atr) and atr>0:
                        p["stop"]=max(p["stop"],p["highwater"]-mult*atr)
            equity_open=cash
            for j,p in positions.items():
                op=O_np[t,j]
                if not np.isfinite(op) or op<=0: op=C_np[t-1,j]
                if np.isfinite(op) and op>0: equity_open+=p["qty"]*op
            slots=MAX_POS-len(positions)
            if slots>0:
                candidates=[j for j in range(N) if j not in positions and j not in exited
                    and sma_e[t-1,j] and np.isfinite(O_np[t,j]) and O_np[t,j]>0]
                candidates.sort(key=lambda j:sma_strength[t-1,j],reverse=True)
                for j in candidates[:slots]:
                    atr=float(atr20_line.iloc[t-1,j]) if pd.notna(atr20_line.iloc[t-1,j]) else np.nan
                    if not np.isfinite(atr) or atr<=0: continue
                    price=O_np[t,j]
                    allocation=min(cash,equity_open/MAX_POS)
                    if allocation<=0: continue
                    qty=allocation*(1-cost)/price
                    cash-=allocation
                    positions[j]={"qty":qty,"buy":price,"buy_day":t,
                        "highwater":price,"stop":price-mult*atr}
        equity=cash
        for j,p in positions.items():
            px=C_np[t,j]
            if np.isfinite(px) and px>0: equity+=p["qty"]*px
        nav.append(equity); counts.append(len(positions))
        if positions: exposure+=1
    for j,p in positions.items():
        px=C_np[end-1,j]
        if np.isfinite(px) and px>0:
            trades.append({"symbol":SYMBOLS[j],"buy_date":str(dates[p["buy_day"]].date()),
                "sell_date":str(dates[end-1].date()),"return_pct":(px/p["buy"]-1)*100,
                "sessions":end-1-p["buy_day"],"exit_reason":"OPEN","status":"open_marked"})
    s=pd.Series(nav,index=dates[start:end],dtype=float)
    d=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    closed=[x for x in trades if x["status"]=="closed"]
    durations=[x["sessions"] for x in closed]
    rets=[x["return_pct"] for x in closed]
    m={"final_capital":float(s.iloc[-1]),
       "cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
       "max_drawdown_pct":float((s/s.cummax()-1).min()*100),
       "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan,
       "closed_trades":len(closed),
       "closed_win_rate_pct":float(np.mean(np.array(rets)>0)*100) if rets else np.nan,
       "closed_profit_factor":float(sum(x for x in rets if x>0)/abs(sum(x for x in rets if x<0))) if any(x<0 for x in rets) else np.nan,
       "avg_closed_holding_sessions":float(np.mean(durations)) if durations else np.nan,
       "median_closed_holding_sessions":float(np.median(durations)) if durations else np.nan,
       "max_closed_holding_sessions":int(max(durations)) if durations else np.nan,
       "exposure_pct":float(exposure/len(s)*100),"avg_positions":float(np.mean(counts))}
    return m,s,trades

trail_rows=[]; trail_trades=[]
for mult in [2.0,2.5,3.0,3.5]:
    for with_sma50 in [False,True]:
        label=f"ATR trailing {mult:.1f}x" + (" + SMA50 backup" if with_sma50 else "")
        met,nav,trades=run_sma_atr_trailing(mult,with_sma50,0.0015)
        trail_rows.append({"exit_rule":label,"atr_multiple":mult,"sma50_backup":with_sma50,
            "one_way_cost_pct":0.15,**met})
        for trd in trades: trail_trades.append({"exit_rule":label,**trd})
trail_df=pd.DataFrame(trail_rows).sort_values(["sharpe","cagr_pct"],ascending=False)
trail_df.to_csv("sma_18_150_atr_trailing_results.csv",index=False)
pd.DataFrame(trail_trades).to_csv("sma_18_150_atr_trailing_trades.csv",index=False)
print("\n=== SMA18/150 POSITION-AWARE ATR TRAILING ===")
print(trail_df.to_string(index=False))
print("\nCSV written: sma_18_150_atr_trailing_results.csv and sma_18_150_atr_trailing_trades.csv")

# Chronological subperiod check for the leading ATR candidates, fixed parameters.
trail_period_rows=[]
for label,lo,hi in [("2010-2015","2010-01-01","2016-01-01"),
                    ("2016-2020","2016-01-01","2021-01-01"),
                    ("2021-2026","2021-01-01",END)]:
    a=int(dates.searchsorted(pd.Timestamp(lo))); b=int(dates.searchsorted(pd.Timestamp(hi),side="left"))
    for mult,with_sma50 in [(2.5,False),(3.0,False),(2.5,True),(3.0,True)]:
        met,_,_=run_sma_atr_trailing(mult,with_sma50,0.0015,a,b)
        trail_period_rows.append({"period":label,"atr_multiple":mult,"sma50_backup":with_sma50,**met})
trail_period_df=pd.DataFrame(trail_period_rows)
trail_period_df.to_csv("sma_18_150_atr_trailing_subperiods.csv",index=False)
print("\n=== ATR TRAILING CHRONOLOGICAL SUBPERIODS ===")
print(trail_period_df.to_string(index=False))

# ---------------- HYBRID VWMA18/SMA150: BOLLINGER EXIT VALIDATION ----------------
# Fixed VWMA18/SMA150 entry; compare exits on daily data with next-open fills.
vwma18_num=(C*vol_positive).rolling(18,min_periods=18).sum()
vwma18_den=vol_positive.rolling(18,min_periods=18).sum()
vwma18_hybrid=vwma18_num/vwma18_den.replace(0,np.nan)
sma150_hybrid=C.rolling(150,min_periods=150).mean()
hybrid_entry=((vwma18_hybrid>sma150_hybrid)&(vwma18_hybrid.shift(1)<=sma150_hybrid.shift(1))).fillna(False).to_numpy(bool)
hybrid_paired_exit=((vwma18_hybrid<sma150_hybrid)&(vwma18_hybrid.shift(1)>=sma150_hybrid.shift(1))).fillna(False).to_numpy(bool)
hybrid_strength=((vwma18_hybrid-sma150_hybrid)/C).replace([np.inf,-np.inf],np.nan).fillna(-999).to_numpy(float)
hybrid_bb_mid=C.rolling(20,min_periods=20).mean()
hybrid_bb_std=C.rolling(20,min_periods=20).std(ddof=0)
hybrid_bb_up=hybrid_bb_mid+2.0*hybrid_bb_std
hybrid_bb_touch=(H>=hybrid_bb_up).fillna(False).to_numpy(bool)
hybrid_bb_rejection=((H>=hybrid_bb_up)&(C<hybrid_bb_up)).fillna(False).to_numpy(bool)
hybrid_bb_crossdown=((C<hybrid_bb_up)&(C.shift(1)>=hybrid_bb_up.shift(1))).fillna(False).to_numpy(bool)
hybrid_bb_mid_crossdown=((C<hybrid_bb_mid)&(C.shift(1)>=hybrid_bb_mid.shift(1))).fillna(False).to_numpy(bool)
hybrid_exit_library={
 "VWMA18/SMA150 crossover":hybrid_paired_exit,
 "BB20,2 upper touch -> next open":hybrid_bb_touch,
 "BB20,2 upper rejection -> next open":hybrid_bb_rejection,
 "BB20,2 close crosses below upper":hybrid_bb_crossdown,
 "BB20,2 close crosses below middle":hybrid_bb_mid_crossdown,
}
hybrid_bb_rows=[]; hybrid_bb_trade_rows=[]
for exit_label,exit_array in hybrid_exit_library.items():
 mm,nn,tt=run_engine(hybrid_entry,exit_array,hybrid_strength,0.0015)
 closed=[z for z in tt if z.get("status")=="closed"]
 durations=[z["sessions"] for z in closed]; returns=[z["return_pct"] for z in closed]
 mm.update({"closed_trades":len(closed),
  "avg_closed_holding_sessions":float(np.mean(durations)) if durations else np.nan,
  "median_closed_holding_sessions":float(np.median(durations)) if durations else np.nan,
  "max_closed_holding_sessions":int(max(durations)) if durations else np.nan,
  "closed_win_rate_pct":float(np.mean(np.asarray(returns)>0)*100) if returns else np.nan,
  "closed_profit_factor":float(sum(x for x in returns if x>0)/abs(sum(x for x in returns if x<0))) if any(x<0 for x in returns) else np.nan})
 hybrid_bb_rows.append({"entry":"VWMA18/SMA150","exit_rule":exit_label,"one_way_cost_pct":0.15,**mm})
 for z in tt: hybrid_bb_trade_rows.append({"exit_rule":exit_label,**z})
hybrid_bb_df=pd.DataFrame(hybrid_bb_rows).sort_values(["cagr_pct","sharpe"],ascending=False)
hybrid_bb_df.to_csv("hybrid_vwma18_sma150_bollinger_exits.csv",index=False)
pd.DataFrame(hybrid_bb_trade_rows).to_csv("hybrid_vwma18_sma150_bollinger_trades.csv",index=False)
print("\\n=== HYBRID VWMA18/SMA150: BOLLINGER EXIT VALIDATION ===")
print(hybrid_bb_df.to_string(index=False))
hybrid_wf_rows=[]
for period,lo,hi in [("2010-2015","2010-01-01","2016-01-01"),("2016-2020","2016-01-01","2021-01-01"),("2021-2026","2021-01-01",END)]:
 aa=int(dates.searchsorted(pd.Timestamp(lo))); bb=int(dates.searchsorted(pd.Timestamp(hi),side="left"))
 for exit_label,exit_array in hybrid_exit_library.items():
  pm,_,pt=run_engine(hybrid_entry,exit_array,hybrid_strength,0.0015,aa,bb)
  closed=[z for z in pt if z.get("status")=="closed"]
  pm["closed_trades"]=len(closed)
  pm["avg_closed_holding_sessions"]=float(np.mean([z["sessions"] for z in closed])) if closed else np.nan
  hybrid_wf_rows.append({"period":period,"entry":"VWMA18/SMA150","exit_rule":exit_label,**pm})
hybrid_wf_df=pd.DataFrame(hybrid_wf_rows)
hybrid_wf_df.to_csv("hybrid_vwma18_sma150_bollinger_subperiods.csv",index=False)
print("\\n=== HYBRID VWMA18/SMA150: FIXED-PARAMETER SUBPERIODS ===")
print(hybrid_wf_df.to_string(index=False))

# ---------------- BROAD HYBRID PARAMETER ROBUSTNESS RESEARCH ----------------
# Broad, predeclared parameter scan for daily SMA/VWMA crossovers.
# Uses the existing shared-portfolio engine, next-open fills, and zero transaction costs.
# The two chronological test windows are not used for model selection.
fast_grid = list(range(8, 31, 2))       # 8,10,...,30
slow_grid = list(range(90, 221, 10))    # 90,100,...,220
kind_grid = ["SMA", "VWMA"]
broad_grid = [(fk, fn, sk, sn)
              for fk in kind_grid for sk in kind_grid
              for fn in fast_grid for sn in slow_grid if fn < sn]
print(f"\\nBROAD GRID: {len(broad_grid)} parameter combinations", flush=True)

def robust_score(metrics):
    # Risk-adjusted training score; no test-period values enter this formula.
    # Sharpe rewards consistency, CAGR rewards growth, drawdown is penalized.
    return (float(metrics["sharpe"])
            + float(metrics["cagr_pct"])/30.0
            - abs(float(metrics["max_drawdown_pct"]))/40.0)

broad_signals = {}
broad_rows = []
for idx, (fk, fn, sk, sn) in enumerate(broad_grid, 1):
    fast_line = get_ma(fk, fn)
    slow_line = get_ma(sk, sn)
    ent = ((fast_line > slow_line) & (fast_line.shift(1) <= slow_line.shift(1))).fillna(False).to_numpy(bool)
    ex = ((fast_line < slow_line) & (fast_line.shift(1) >= slow_line.shift(1))).fillna(False).to_numpy(bool)
    strength_arr = ((fast_line-slow_line)/C).replace([np.inf,-np.inf],np.nan).fillna(-999).to_numpy(float)
    label = f"{fk}{fn}/{sk}{sn}"
    broad_signals[(fk,fn,sk,sn)] = (ent,ex,strength_arr)
    met, _, trades = run_engine(ent, ex, strength_arr, 0.0)
    closed = [z for z in trades if z.get("status") == "closed"]
    broad_rows.append({
        "model":label,"fast_type":fk,"fast_period":fn,"slow_type":sk,"slow_period":sn,
        "one_way_cost_pct":0.0,"robust_score":robust_score(met),
        "closed_trades":len(closed),**met
    })
    if idx % 100 == 0:
        print(f"BROAD GRID PROGRESS: {idx}/{len(broad_grid)}", flush=True)

broad_df = pd.DataFrame(broad_rows).sort_values(
    ["robust_score","sharpe","cagr_pct"], ascending=False
)
broad_df.to_csv("broad_crossover_parameter_grid.csv", index=False)
print("\\n=== BROAD GRID TOP 25 (RISK-ADJUSTED SCORE) ===")
print(broad_df.head(25).to_string(index=False))

# No transaction-cost sensitivity is run: all research in this section is zero-cost.

# Chronological walk-forward. Training candidates ranked only by the robust score.
# Test runs begin flat with the same starting capital; indicator values retain
# their pre-test warm-up history, while no test-period outcome affects selection.
wf_broad_rows = []
wf_splits = [
    ("Train 2010-2015 / Test 2016-2020","2016-01-01","2021-01-01"),
    ("Train 2010-2020 / Test 2021-2026","2021-01-01",END),
]
hybrid_key = ("VWMA",18,"SMA",150)
fixed_hybrid = broad_signals[hybrid_key]
for fold_name, test_start, test_end in wf_splits:
    test_a = int(dates.searchsorted(pd.Timestamp(test_start)))
    test_b = int(dates.searchsorted(pd.Timestamp(test_end),side="right"))
    train_b = test_a
    train_rank = []
    for key, (ent,ex,strength_arr) in broad_signals.items():
        tm,_,_ = run_engine(ent,ex,strength_arr,0.0,0,train_b)
        train_rank.append((robust_score(tm),key,tm))
    train_rank.sort(key=lambda z:z[0],reverse=True)
    selected = train_rank[0]
    # Also report the best broad-grid candidate's training rank and the fixed hybrid anchor.
    for model_label, key, train_met in [
        ("Training-selected broad-grid winner",selected[1],selected[2]),
        ("Fixed VWMA18/SMA150 baseline",hybrid_key,
         next(z[2] for z in train_rank if z[1] == hybrid_key))
    ]:
        ent,ex,strength_arr = broad_signals[key]
        test_met,_,test_trades = run_engine(ent,ex,strength_arr,0.0,test_a,test_b)
        fk,fn,sk,sn = key
        wf_broad_rows.append({
            "fold":fold_name,"model":model_label,
            "selected_parameters":f"{fk}{fn}/{sk}{sn}",
            "train_robust_score":robust_score(train_met),
            "train_cagr_pct":train_met["cagr_pct"],
            "train_max_drawdown_pct":train_met["max_drawdown_pct"],
            "train_sharpe":train_met["sharpe"],
            "test_one_way_cost_pct":0.0,
            **{f"test_{k}":v for k,v in test_met.items()}
        })
    print(f"WALK-FORWARD COMPLETE: {fold_name} | selected={selected[1]}",flush=True)

wf_broad_df = pd.DataFrame(wf_broad_rows)
wf_broad_df.to_csv("broad_crossover_walkforward.csv",index=False)
print("\\n=== BROAD GRID WALK-FORWARD RESULTS ===")
print(wf_broad_df.to_string(index=False))

# Nearby parameter plateau: count adjacent tested models that retain a reasonable
# fraction of the top model's score. This helps identify isolated parameter peaks.
top = broad_df.iloc[0]
top_score = float(top["robust_score"])
plateau_rows = []
for _, row in broad_df.iterrows():
    same_types = row["fast_type"] == top["fast_type"] and row["slow_type"] == top["slow_type"]
    near = same_types and abs(int(row["fast_period"])-int(top["fast_period"])) <= 4 and abs(int(row["slow_period"])-int(top["slow_period"])) <= 20
    if near:
        plateau_rows.append(row.to_dict())
plateau_df = pd.DataFrame(plateau_rows).sort_values("robust_score",ascending=False)
plateau_df.to_csv("broad_crossover_top_neighborhood.csv",index=False)
print(f"\\nTOP MODEL: {top['model']} | score={top_score:.4f} | same-type nearby models={len(plateau_df)}")
print(plateau_df.head(30).to_string(index=False))



# ---------------- PER-STOCK ROBUSTNESS: TOP CANDIDATES VS HYBRID BASELINE ----------------
# All results in this section are strictly zero-cost (commission/spread/slippage = 0).
# Each stock is tested independently with 100% capital to isolate signal quality;
# this is a diagnostic, not the shared 3-slot portfolio return.
diagnostic_models = {
    "SMA18/SMA140": ("SMA",18,"SMA",140),
    "VWMA18/SMA150": ("VWMA",18,"SMA",150),
    "SMA18/SMA150": ("SMA",18,"SMA",150),
}
diagnostic_periods = [
    ("2010-2015","2010-01-01","2016-01-01"),
    ("2016-2020","2016-01-01","2021-01-01"),
    ("2021-2026","2021-01-01",END),
    ("FULL","2010-01-01",END),
]

def run_single_stock(entry_vec, exit_vec, j, start_i, end_i):
    cash = float(INITIAL)
    qty = 0.0
    buy_price = np.nan
    buy_i = None
    nav_values = []
    trade_list = []
    held_days = 0
    for t in range(start_i, end_i):
        if t > start_i and qty > 0 and bool(exit_vec[t-1]):
            op = O_np[t,j]
            if np.isfinite(op) and op > 0:
                cash = qty * op
                trade_list.append({
                    "symbol":SYMBOLS[j],
                    "buy_date":str(dates[buy_i].date()),
                    "sell_date":str(dates[t].date()),
                    "return_pct":(op/buy_price-1)*100,
                    "sessions":t-buy_i,
                    "status":"closed"
                })
                qty = 0.0
                buy_price = np.nan
                buy_i = None
        if t > start_i and qty == 0 and bool(entry_vec[t-1]):
            op = O_np[t,j]
            if np.isfinite(op) and op > 0:
                buy_price = op
                qty = cash/op
                cash = 0.0
                buy_i = t
        close = C_np[t,j]
        equity = cash + (qty*close if np.isfinite(close) and close > 0 else 0.0)
        nav_values.append(equity)
        if qty > 0:
            held_days += 1
    if qty > 0:
        close = C_np[end_i-1,j]
        if np.isfinite(close) and close > 0:
            trade_list.append({
                "symbol":SYMBOLS[j],
                "buy_date":str(dates[buy_i].date()),
                "sell_date":str(dates[end_i-1].date()),
                "return_pct":(close/buy_price-1)*100,
                "sessions":end_i-1-buy_i,
                "status":"open_marked_to_close"
            })
    nav_series = pd.Series(nav_values,index=dates[start_i:end_i],dtype=float)
    daily_returns = nav_series.pct_change().dropna()
    years = max((nav_series.index[-1]-nav_series.index[0]).days/365.25,1/365.25)
    closed = [x for x in trade_list if x["status"]=="closed"]
    rets = [x["return_pct"] for x in closed]
    durations = [x["sessions"] for x in closed]
    metrics = {
        "final_capital":float(nav_series.iloc[-1]),
        "cagr_pct":float(((nav_series.iloc[-1]/INITIAL)**(1/years)-1)*100),
        "max_drawdown_pct":float((nav_series/nav_series.cummax()-1).min()*100),
        "sharpe":float(daily_returns.mean()/daily_returns.std()*np.sqrt(252))
            if len(daily_returns)>1 and daily_returns.std()>0 else np.nan,
        "closed_trades":len(closed),
        "closed_win_rate_pct":float(np.mean(np.asarray(rets)>0)*100) if rets else np.nan,
        "avg_trade_return_pct":float(np.mean(rets)) if rets else np.nan,
        "median_trade_return_pct":float(np.median(rets)) if rets else np.nan,
        "avg_holding_sessions":float(np.mean(durations)) if durations else np.nan,
        "exposure_pct":float(held_days/len(nav_series)*100)
    }
    return metrics, trade_list

per_stock_rows = []
per_stock_trade_rows = []
for model_name, (fk,fn,sk,sn) in diagnostic_models.items():
    fast_line = get_ma(fk,fn)
    slow_line = get_ma(sk,sn)
    ent = ((fast_line>slow_line)&(fast_line.shift(1)<=slow_line.shift(1))).fillna(False).to_numpy(bool)
    ex = ((fast_line<slow_line)&(fast_line.shift(1)>=slow_line.shift(1))).fillna(False).to_numpy(bool)
    for period_name, period_start, period_end in diagnostic_periods:
        a = int(dates.searchsorted(pd.Timestamp(period_start)))
        b = int(dates.searchsorted(pd.Timestamp(period_end),side="left" if period_end==END else "left"))
        if period_end == END:
            b = int(dates.searchsorted(pd.Timestamp(period_end),side="right"))
        if b-a < 3:
            continue
        for j,symbol in enumerate(SYMBOLS):
            met, trs = run_single_stock(ent[:,j],ex[:,j],j,a,b)
            per_stock_rows.append({
                "model":model_name,"period":period_name,"symbol":symbol,
                "one_way_cost_pct":0.0,**met
            })
            for trd in trs:
                per_stock_trade_rows.append({"model":model_name,"period":period_name,**trd})

per_stock_df = pd.DataFrame(per_stock_rows)
per_stock_df.to_csv("crossover_per_stock_diagnostics.csv",index=False)
pd.DataFrame(per_stock_trade_rows).to_csv("crossover_per_stock_trades.csv",index=False)
print("\\n=== PER-STOCK INDEPENDENT RESULTS (ZERO COST) ===")
print(per_stock_df[per_stock_df["period"]=="FULL"].sort_values(
    ["model","cagr_pct"],ascending=[True,False]).to_string(index=False))
print("\\n=== PER-STOCK PERIOD RESULTS (ZERO COST) ===")
print(per_stock_df[per_stock_df["period"]!="FULL"].groupby(
    ["model","period"]).agg(
        median_stock_cagr=("cagr_pct","median"),
        positive_stock_count=("cagr_pct",lambda x:int((x>0).sum())),
        median_stock_drawdown=("max_drawdown_pct","median"),
        median_stock_sharpe=("sharpe","median"),
        total_closed_trades=("closed_trades","sum")
    ).reset_index().to_string(index=False))

# Shared-portfolio trade attribution for the same models; this retains the
# actual max-3-position selection and allocation logic used in the headline test.
shared_attribution_rows = []
for model_name, key in [
    ("SMA18/SMA140",("SMA",18,"SMA",140)),
    ("VWMA18/SMA150",("VWMA",18,"SMA",150)),
    ("SMA18/SMA150",("SMA",18,"SMA",150)),
]:
    ent,ex,strength_arr = broad_signals[key]
    _,_,trs = run_engine(ent,ex,strength_arr,0.0)
    td = pd.DataFrame(trs)
    if td.empty:
        continue
    for symbol, group in td.groupby("symbol"):
        closed = group[group["status"]=="closed"]
        shared_attribution_rows.append({
            "model":model_name,"symbol":symbol,
            "trades_including_open":len(group),
            "closed_trades":len(closed),
            "closed_win_rate_pct":float((closed["return_pct"]>0).mean()*100) if len(closed) else np.nan,
            "avg_closed_trade_return_pct":float(closed["return_pct"].mean()) if len(closed) else np.nan,
            "median_closed_trade_return_pct":float(closed["return_pct"].median()) if len(closed) else np.nan,
            "avg_holding_sessions":float(closed["sessions"].mean()) if len(closed) else np.nan,
            "total_closed_return_compounded_pct":float(((1+closed["return_pct"]/100).prod()-1)*100) if len(closed) else np.nan
        })
shared_attr_df = pd.DataFrame(shared_attribution_rows)
shared_attr_df.to_csv("crossover_shared_portfolio_stock_attribution.csv",index=False)
print("\\n=== SHARED PORTFOLIO STOCK ATTRIBUTION (ZERO COST) ===")
print(shared_attr_df.to_string(index=False))


# ---------------- LEAVE-ONE-STOCK-OUT CONCENTRATION TEST (ZERO COST) ----------------
# Re-run the shared 3-slot portfolio after removing each symbol in turn.
# This tests whether a headline result depends excessively on one constituent.
loo_rows = []
for model_name, key in [
    ("SMA18/SMA140",("SMA",18,"SMA",140)),
    ("VWMA18/SMA150",("VWMA",18,"SMA",150)),
    ("SMA18/SMA150",("SMA",18,"SMA",150)),
]:
    base_entry,base_exit,base_strength = broad_signals[key]
    for excluded_j, excluded_symbol in enumerate(SYMBOLS):
        ent = base_entry.copy()
        ex = base_exit.copy()
        ent[:,excluded_j] = False
        ex[:,excluded_j] = False
        met,_,_ = run_engine(ent,ex,base_strength,0.0)
        loo_rows.append({
            "model":model_name,
            "excluded_symbol":excluded_symbol,
            "one_way_cost_pct":0.0,
            **met
        })
loo_df = pd.DataFrame(loo_rows)
loo_df.to_csv("crossover_leave_one_stock_out.csv",index=False)
print("\\n=== LEAVE-ONE-STOCK-OUT RESULTS (ZERO COST) ===")
print(loo_df.to_string(index=False))
print("\\n=== LEAVE-ONE-STOCK-OUT SUMMARY ===")
print(loo_df.groupby("model").agg(
    median_cagr=("cagr_pct","median"),
    worst_cagr=("cagr_pct","min"),
    best_cagr=("cagr_pct","max"),
    median_drawdown=("max_drawdown_pct","median"),
    worst_drawdown=("max_drawdown_pct","min"),
    median_sharpe=("sharpe","median"),
    min_final_capital=("final_capital","min")
).to_string())


# ---------------- FIXED-PARAMETER SUBPERIOD COMPARISON (ZERO COST) ----------------
# Unlike training-selected walk-forward winners, these exact parameter sets are
# held fixed across every period to directly compare the two finalists.
fixed_period_rows = []
fixed_period_models = [
    ("SMA18/SMA140",("SMA",18,"SMA",140)),
    ("VWMA18/SMA150",("VWMA",18,"SMA",150)),
    ("SMA18/SMA150",("SMA",18,"SMA",150)),
]
for period_name, lo, hi in [
    ("2010-2015","2010-01-01","2016-01-01"),
    ("2016-2020","2016-01-01","2021-01-01"),
    ("2021-2026","2021-01-01",END),
]:
    a = int(dates.searchsorted(pd.Timestamp(lo)))
    b = int(dates.searchsorted(pd.Timestamp(hi),side="right"))
    for model_name,key in fixed_period_models:
        ent,ex,strength_arr = broad_signals[key]
        met,_,_ = run_engine(ent,ex,strength_arr,0.0,a,b)
        fixed_period_rows.append({
            "period":period_name,"model":model_name,
            "one_way_cost_pct":0.0,**met
        })
fixed_period_df = pd.DataFrame(fixed_period_rows)
fixed_period_df.to_csv("crossover_fixed_parameter_subperiods.csv",index=False)
print("\\n=== FIXED PARAMETER SUBPERIOD COMPARISON (ZERO COST) ===")
print(fixed_period_df.to_string(index=False))


# ---------------- HYBRID VWMA18/SMA150: ATR CHANDELIER EXIT RESEARCH (ZERO COST) ----------------
# Fixed VWMA18/SMA150 entry; trailing stop = highest high since entry - k*ATR20.
# Check yesterday's stop against today's open/low before updating it with today's high.
# All exits use next-session open or stop price; zero commission/spread/slippage.
atr20_hybrid = pd.DataFrame(np.maximum.reduce([
    (H-L).to_numpy(float),(H-C.shift(1)).abs().to_numpy(float),
    (L-C.shift(1)).abs().to_numpy(float)]),index=dates,columns=SYMBOLS
).rolling(20,min_periods=20).mean()
ATR20_H=atr20_hybrid.to_numpy(float)

def run_hybrid_atr_chandelier(mult,start=0,end=None):
    if end is None: end=T
    cash=float(INITIAL); positions={}; nav=[]; counts=[]; exposure=0; trades=[]
    for t in range(start,end):
        exited=set()
        if t>start:
            for j in list(positions):
                p=positions[j]; op=O_np[t,j]; lo=L_np[t,j]; stop=p["stop"]
                if np.isfinite(op) and np.isfinite(lo) and (op<=stop or lo<=stop):
                    fill=op if op<=stop else stop
                    cash+=p["qty"]*fill
                    trades.append({"symbol":SYMBOLS[j],"buy_date":str(dates[p["buy_day"]].date()),
                        "sell_date":str(dates[t].date()),"return_pct":(fill/p["buy"]-1)*100,
                        "sessions":t-p["buy_day"],"exit_reason":"ATR_CHANDELIER","status":"closed"})
                    del positions[j]; exited.add(j)
                else:
                    h=H_np[t,j]; atr=ATR20_H[t,j]
                    if np.isfinite(h): p["highwater"]=max(p["highwater"],h)
                    if np.isfinite(atr) and atr>0: p["stop"]=max(p["stop"],p["highwater"]-mult*atr)
            equity_open=cash
            for j,p in positions.items():
                op=O_np[t,j]
                if not np.isfinite(op) or op<=0: op=C_np[t-1,j]
                if np.isfinite(op) and op>0: equity_open+=p["qty"]*op
            slots=MAX_POS-len(positions)
            if slots>0:
                candidates=[j for j in range(N) if j not in positions and j not in exited
                    and hybrid_entry[t-1,j] and np.isfinite(O_np[t,j]) and O_np[t,j]>0]
                candidates.sort(key=lambda j:hybrid_strength[t-1,j],reverse=True)
                for j in candidates[:slots]:
                    atr=ATR20_H[t-1,j]
                    if not np.isfinite(atr) or atr<=0: continue
                    price=O_np[t,j]; allocation=min(cash,equity_open/MAX_POS)
                    if allocation<=0: continue
                    qty=allocation/price; cash-=allocation
                    positions[j]={"qty":qty,"buy":price,"buy_day":t,"highwater":price,"stop":price-mult*atr}
        equity=cash
        for j,p in positions.items():
            px=C_np[t,j]
            if np.isfinite(px) and px>0: equity+=p["qty"]*px
        nav.append(equity); counts.append(len(positions))
        if positions: exposure+=1
    for j,p in positions.items():
        px=C_np[end-1,j]
        if np.isfinite(px) and px>0:
            trades.append({"symbol":SYMBOLS[j],"buy_date":str(dates[p["buy_day"]].date()),
                "sell_date":str(dates[end-1].date()),"return_pct":(px/p["buy"]-1)*100,
                "sessions":end-1-p["buy_day"],"exit_reason":"OPEN","status":"open_marked"})
    s=pd.Series(nav,index=dates[start:end],dtype=float); d=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    closed=[x for x in trades if x["status"]=="closed"]; rets=[x["return_pct"] for x in closed]
    dur=[x["sessions"] for x in closed]
    m={"final_capital":float(s.iloc[-1]),"cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
       "max_drawdown_pct":float((s/s.cummax()-1).min()*100),
       "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan,
       "closed_trades":len(closed),"closed_win_rate_pct":float(np.mean(np.asarray(rets)>0)*100) if rets else np.nan,
       "avg_closed_holding_sessions":float(np.mean(dur)) if dur else np.nan,
       "exposure_pct":float(exposure/len(s)*100),"avg_positions":float(np.mean(counts))}
    return m,s,trades

hybrid_atr_rows=[]; hybrid_atr_trade_rows=[]
for mult in [2.0,2.5,3.0,3.5,4.0]:
    met,_,trs=run_hybrid_atr_chandelier(mult)
    hybrid_atr_rows.append({"exit_rule":f"ATR20 chandelier {mult:.1f}x","atr_multiple":mult,
        "one_way_cost_pct":0.0,**met})
    hybrid_atr_trade_rows.extend([{"atr_multiple":mult,**z} for z in trs])
bm,_,btrs=run_engine(hybrid_entry,hybrid_paired_exit,hybrid_strength,0.0)
bc=[z for z in btrs if z.get("status")=="closed"]
hybrid_atr_rows.append({"exit_rule":"Original paired crossover","atr_multiple":np.nan,
    "one_way_cost_pct":0.0,**bm,"closed_trades":len(bc),
    "avg_closed_holding_sessions":float(np.mean([z["sessions"] for z in bc])) if bc else np.nan})
hybrid_atr_trade_rows.extend([{"atr_multiple":np.nan,**z} for z in btrs])
hybrid_atr_df=pd.DataFrame(hybrid_atr_rows).sort_values(["sharpe","cagr_pct"],ascending=False)
hybrid_atr_df.to_csv("hybrid_vwma18_sma150_atr_chandelier_zero_cost.csv",index=False)
pd.DataFrame(hybrid_atr_trade_rows).to_csv("hybrid_vwma18_sma150_atr_chandelier_trades_zero_cost.csv",index=False)
print("\\n=== VWMA18/SMA150 ATR CHANDELIER EXITS: ZERO COST ===")
print(hybrid_atr_df.to_string(index=False))

hybrid_atr_period_rows=[]
for period,lo,hi in [("2010-2015","2010-01-01","2016-01-01"),
                     ("2016-2020","2016-01-01","2021-01-01"),("2021-2026","2021-01-01",END)]:
    aa=int(dates.searchsorted(pd.Timestamp(lo))); bb=int(dates.searchsorted(pd.Timestamp(hi),side="right"))
    for mult in [2.5,3.0,3.5]:
        pm,_,_=run_hybrid_atr_chandelier(mult,aa,bb)
        hybrid_atr_period_rows.append({"period":period,"exit_rule":f"ATR20 chandelier {mult:.1f}x","one_way_cost_pct":0.0,**pm})
    pm,_,_=run_engine(hybrid_entry,hybrid_paired_exit,hybrid_strength,0.0,aa,bb)
    hybrid_atr_period_rows.append({"period":period,"exit_rule":"Original paired crossover","one_way_cost_pct":0.0,**pm})
hybrid_atr_period_df=pd.DataFrame(hybrid_atr_period_rows)
hybrid_atr_period_df.to_csv("hybrid_vwma18_sma150_atr_chandelier_subperiods_zero_cost.csv",index=False)
print("\\n=== ATR CHANDELIER SUBPERIODS: ZERO COST ===")
print(hybrid_atr_period_df.to_string(index=False))
