import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

SYMBOLS = ["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START, END = "2010-01-01", "2026-12-23"
TRANCHE = 50000.0

frames = {}
for symbol in SYMBOLS:
    print("Downloading", symbol, flush=True)
    df = bp.Ticker(symbol).history(start="2008-01-01", end=END, interval="1d", actions=True)
    if df is None or df.empty:
        raise RuntimeError("No data for " + symbol)
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for col in ["open","high","low","close","volume"]:
        if col not in df.columns:
            raise RuntimeError(f"{symbol}: missing {col}")
    frames[symbol] = df

dates = frames[SYMBOLS[0]].index
for s in SYMBOLS[1:]:
    dates = dates.intersection(frames[s].index)
dates = dates.sort_values()
dates = dates[(dates >= pd.Timestamp(START)) & (dates <= pd.Timestamp(END))]
def mat(field):
    return pd.DataFrame({s: pd.to_numeric(frames[s].reindex(dates)[field], errors="coerce") for s in SYMBOLS}, index=dates)
O,H,L,C,V = [mat(x) for x in ["open","high","low","close","volume"]]
valid = C.notna().all(axis=1) & O.notna().all(axis=1)
O,H,L,C,V = [x.loc[valid] for x in [O,H,L,C,V]]
dates = C.index
T,N = C.shape
print(f"DATA: {N} symbols | {T} common sessions | {dates[0].date()} - {dates[-1].date()}", flush=True)
On,Hn,Ln,Cn = [x.to_numpy(float) for x in [O,H,L,C]]

def wilder(x,n):
    return x.ewm(alpha=1/n, min_periods=n, adjust=False).mean()

rsi = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
volma = V.rolling(20, min_periods=20).mean()
for s in SYMBOLS:
    d = C[s].diff()
    gain = wilder(d.clip(lower=0),14)
    loss = wilder(-d.clip(upper=0),14)
    rs = gain / loss.replace(0,np.nan)
    rr = 100 - 100/(1+rs)
    rr = rr.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    rsi[s] = rr
signal = ((rsi.shift(1)<30) & (rsi>=30) & (C>=O) & (V>volma)).fillna(False).to_numpy(bool)
volratio = (V/volma).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)

def run(add_levels, total_capital, label):
    # One active averaging-down cycle at a time. The add tranches are reserved cash,
    # not borrowed funds. Main tranche is 50k; each configured add is another 50k.
    cash = float(total_capital)
    pos = None
    pending = []
    nav, trades = [], []
    skipped = 0
    for t in range(T):
        # Previous close signal, today's open execution.
        todays = [q for q in pending if q["signal_i"] == t-1]
        pending = [q for q in pending if q["signal_i"] != t-1]
        if pos is None and todays:
            todays.sort(key=lambda q:q["volume_ratio"], reverse=True)
            q = todays[0]
            j, px = q["j"], On[t,q["j"]]
            if np.isfinite(px) and px > 0 and cash >= TRANCHE:
                cash -= TRANCHE
                pos = {"j":j, "initial_entry":px, "qty":TRANCHE/px,
                       "invested":TRANCHE, "adds_done":0, "entry_i":t,
                       "recovery_needed":False, "recovery_since_i":-1, "last_add_i":-1,
                       "add_fills":[]}
        if pos is not None:
            j = pos["j"]
            op, hi, lo, cl = On[t,j], Hn[t,j], Ln[t,j], Cn[t,j]
            if all(np.isfinite(x) for x in [op,hi,lo,cl]):
                entry = pos["initial_entry"]
                added_today = False
                # Add at the first touch of each pre-defined decline from the
                # original first-entry price. A gap below the level fills at open.
                while pos["adds_done"] < len(add_levels):
                    level = add_levels[pos["adds_done"]]
                    trigger = entry * (1.0-level)
                    if t > pos["entry_i"] and lo <= trigger:
                        tranche = TRANCHE
                        if cash + 1e-9 < tranche:
                            break
                        fill = op if op < trigger else trigger
                        cash -= tranche
                        qty = tranche/fill
                        pos["qty"] += qty
                        pos["invested"] += tranche
                        pos["adds_done"] += 1
                        pos["last_add_i"] = t
                        pos["add_fills"].append({"level_pct":level*100,"fill":fill})
                        added_today = True
                        pos["recovery_needed"] = True
                        pos["recovery_since_i"] = t
                    else:
                        break
                avg_cost = pos["invested"]/pos["qty"]
                # Mark underwater status using the completed close; the return to
                # average cost can only trigger on a later session, never same bar.
                if not added_today and cl < avg_cost and not pos["recovery_needed"]:
                    pos["recovery_needed"] = True
                    pos["recovery_since_i"] = t
                if (not added_today and pos["recovery_needed"] and
                    t > pos["recovery_since_i"] and hi >= avg_cost):
                    fill = op if op >= avg_cost else avg_cost
                    proceeds = pos["qty"]*fill
                    cash += proceeds
                    trades.append({
                        "scenario":label,"symbol":SYMBOLS[j],
                        "entry_date":str(dates[pos["entry_i"]].date()),
                        "exit_date":str(dates[t].date()),
                        "initial_entry":entry,"avg_cost":avg_cost,"exit_price":fill,
                        "adds":pos["adds_done"],
                        "add_levels":";".join(str(x["level_pct"]) for x in pos["add_fills"]),
                        "add_fill_prices":";".join(f'{x["fill"]:.6f}' for x in pos["add_fills"]),
                        "return_on_deployed_pct":(fill/avg_cost-1)*100,
                        "return_on_total_starting_capital_pct":(cash-total_capital)/total_capital*100,
                        "sessions":t-pos["entry_i"],"status":"closed"
                    })
                    pos = None
        # Queue fresh signals at close; one position only, no same-symbol duplicate.
        if pos is None:
            candidates = []
            for j in range(N):
                if signal[t,j]:
                    candidates.append({"j":j,"signal_i":t,"volume_ratio":volratio[t,j]})
            if candidates:
                candidates.sort(key=lambda q:q["volume_ratio"],reverse=True)
                pending.append(candidates[0])
        equity = cash
        if pos is not None:
            equity += pos["qty"]*Cn[t,pos["j"]]
        nav.append(equity)
    if pos is not None:
        j=pos["j"]; mark=Cn[-1,j]; avg=pos["invested"]/pos["qty"]
        trades.append({
            "scenario":label,"symbol":SYMBOLS[j],
            "entry_date":str(dates[pos["entry_i"]].date()),
            "exit_date":str(dates[-1].date()),
            "initial_entry":pos["initial_entry"],"avg_cost":avg,"exit_price":mark,
            "adds":pos["adds_done"],
            "add_levels":";".join(str(x["level_pct"]) for x in pos["add_fills"]),
            "add_fill_prices":";".join(f'{x["fill"]:.6f}' for x in pos["add_fills"]),
            "return_on_deployed_pct":(mark/avg-1)*100,
            "return_on_total_starting_capital_pct":(cash+pos["qty"]*mark-total_capital)/total_capital*100,
            "sessions":T-1-pos["entry_i"],"status":"open_marked"
        })
    s=pd.Series(nav,index=dates,dtype=float)
    daily=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    dd=(s/s.cummax()-1)*100
    closed=[x for x in trades if x["status"]=="closed"]
    summary={
        "scenario":label,"starting_capital":total_capital,
        "main_entry_cash":TRANCHE,"add_levels_pct":";".join(str(x*100) for x in add_levels) or "none",
        "final_equity":float(s.iloc[-1]),
        "total_return_pct":float((s.iloc[-1]/total_capital-1)*100),
        "cagr_pct":float(((s.iloc[-1]/total_capital)**(1/years)-1)*100),
        "max_drawdown_pct":float(dd.min()),
        "sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if len(daily)>1 and daily.std()>0 else np.nan,
        "closed_cycles":len(closed),
        "avg_closed_cycle_sessions":float(np.mean([x["sessions"] for x in closed])) if closed else np.nan,
        "avg_adds_per_closed_cycle":float(np.mean([x["adds"] for x in closed])) if closed else np.nan,
        "one_add_cycles":sum(x["adds"]==1 for x in closed),
        "two_add_cycles":sum(x["adds"]==2 for x in closed),
        "open_at_end":sum(x["status"]=="open_marked" for x in trades),
        "open_position_symbol":pos and SYMBOLS[pos["j"]],
        "open_position_avg_cost":pos and pos["invested"]/pos["qty"],
        "open_position_marked_return_pct":pos and (Cn[-1,pos["j"]]/(pos["invested"]/pos["qty"])-1)*100,
        "commission_pct":0.0,"spread_pct":0.0,"slippage_pct":0.0,
        "portfolio_model":"one active cycle; reserve cash dedicated to adds; all cash released after exit"
    }
    return summary,trades,s

scenarios=[
    ([],100000.0,"NO_ADD_100K"),
    ([0.10],100000.0,"ADD_10_100K"),
    ([],150000.0,"NO_ADD_150K"),
    ([0.10,0.20],150000.0,"ADD_10_20_150K"),
]
summaries,all_trades,subperiods=[],[],[]
for levels,capital,label in scenarios:
    met,trs,equity=run(levels,capital,label)
    summaries.append(met)
    all_trades.extend(trs)
    for period,start,end in [
        ("2010-2015","2010-01-01","2016-01-01"),
        ("2016-2020","2016-01-01","2021-01-01"),
        ("2021-2026","2021-01-01",END)
    ]:
        mask=(equity.index>=pd.Timestamp(start))&(equity.index<=pd.Timestamp(end))
        sub=equity.loc[mask]
        if len(sub)<3: continue
        d=sub.pct_change().dropna()
        yrs=max((sub.index[-1]-sub.index[0]).days/365.25,1/365.25)
        subperiods.append({
            "scenario":label,"period":period,
            "start_equity":float(sub.iloc[0]),"end_equity":float(sub.iloc[-1]),
            "cagr_pct":float(((sub.iloc[-1]/sub.iloc[0])**(1/yrs)-1)*100),
            "max_drawdown_pct":float((sub/sub.cummax()-1).min()*100),
            "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan
        })
    print("COMPLETED",label,flush=True)

pd.DataFrame(summaries).to_csv("averaging_down_summary.csv",index=False)
pd.DataFrame(all_trades).to_csv("averaging_down_trades.csv",index=False)
pd.DataFrame(subperiods).to_csv("averaging_down_subperiods.csv",index=False)
print("\n=== AVERAGING DOWN / BREAKEVEN RESEARCH ===")
print(pd.DataFrame(summaries).to_string(index=False))
