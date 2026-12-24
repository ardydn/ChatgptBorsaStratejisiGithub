import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# Controlled comparison: same entry, same 50k initial tranche, same one-cycle
# portfolio. Before the first add, use the established ATR(3)/10%/entry-recovery
# exit. Once an add fills, switch to full-position weighted-average recovery.
SYMBOLS = ["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START, END = "2010-01-01", "2026-12-23"
TRANCHE = 50000.0
ATR_LEN, ATR_MULT, HARD_STOP = 14, 3.0, 0.10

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
    action_cols = [c for c in df.columns if "split" in c or "dividend" in c]
    print(f"ACTION_COLUMNS {symbol}: {action_cols}", flush=True)

dates = frames[SYMBOLS[0]].index
for sym in SYMBOLS[1:]:
    dates = dates.intersection(frames[sym].index)
dates = dates.sort_values()
dates = dates[(dates >= pd.Timestamp(START)) & (dates <= pd.Timestamp(END))]

def mat(field):
    return pd.DataFrame(
        {sym: pd.to_numeric(frames[sym].reindex(dates)[field], errors="coerce") for sym in SYMBOLS},
        index=dates
    )

O,H,L,C,V = [mat(x) for x in ["open","high","low","close","volume"]]
valid = C.notna().all(axis=1) & O.notna().all(axis=1) & H.notna().all(axis=1) & L.notna().all(axis=1)
O,H,L,C,V = [x.loc[valid] for x in [O,H,L,C,V]]
dates = C.index
T,N = C.shape
print(f"DATA: {N} symbols | {T} common sessions | {dates[0].date()} - {dates[-1].date()}", flush=True)
On,Hn,Ln,Cn = [x.to_numpy(float) for x in [O,H,L,C]]

def wilder(x,n):
    return x.ewm(alpha=1/n, min_periods=n, adjust=False).mean()

rsi = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
atr = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
volma = V.rolling(20, min_periods=20).mean()
for sym in SYMBOLS:
    d = C[sym].diff()
    gain, loss = wilder(d.clip(lower=0),14), wilder(-d.clip(upper=0),14)
    rs = gain / loss.replace(0,np.nan)
    rr = 100 - 100/(1+rs)
    rr = rr.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    rsi[sym] = rr
    tr = pd.concat([H[sym]-L[sym], (H[sym]-C[sym].shift()).abs(),
                    (L[sym]-C[sym].shift()).abs()], axis=1).max(axis=1)
    atr[sym] = wilder(tr, ATR_LEN)

# Agreed entry: RSI14 crosses up through 30, green candle, volume > MA20.
signal = ((rsi.shift(1)<30) & (rsi>=30) & (C>=O) & (V>volma)).fillna(False).to_numpy(bool)
volratio = (V/volma).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)
ATR = atr.to_numpy(float)

def run(add_levels, total_capital, label, fee_per_side=0.0):
    cash = float(total_capital)
    pos, pending = None, []
    nav, trades = [], []
    for t in range(T):
        # Signal from prior close enters at today's open.
        todays = [q for q in pending if q["signal_i"] == t-1]
        pending = [q for q in pending if q["signal_i"] != t-1]
        if pos is None and todays:
            todays.sort(key=lambda q:q["volume_ratio"], reverse=True)
            q = todays[0]
            j, px = q["j"], On[t,q["j"]]
            if np.isfinite(px) and px > 0 and cash >= TRANCHE:
                cash -= TRANCHE
                entry_atr = q["atr"]
                initial_stop = max(px*(1-HARD_STOP), px-ATR_MULT*entry_atr)
                pos = {
                    "j":j, "entry":px, "qty":TRANCHE/(px*(1+fee_per_side)), "invested":TRANCHE,
                    "entry_i":t, "entry_atr":entry_atr, "highwater":px,
                    "stop":initial_stop, "adds_done":0, "add_fills":[],
                    "recovery_needed":False, "recovery_since_i":-1,
                    "mode":"NORMAL"
                }

        if pos is not None:
            j = pos["j"]
            op, hi, lo, cl = On[t,j], Hn[t,j], Ln[t,j], Cn[t,j]
            if all(np.isfinite(x) for x in [op,hi,lo,cl]):
                entry = pos["entry"]
                added_today = False

                # Add levels are measured from the ORIGINAL first entry.
                # If a daily bar crosses multiple levels, process them in order.
                while pos["adds_done"] < len(add_levels) and t > pos["entry_i"]:
                    level_pct = add_levels[pos["adds_done"]]
                    trigger = entry*(1-level_pct)
                    if lo > trigger:
                        break
                    if cash + 1e-8 < TRANCHE:
                        break
                    add_fill = op if op < trigger else trigger
                    cash -= TRANCHE
                    pos["qty"] += TRANCHE/(add_fill*(1+fee_per_side))
                    pos["invested"] += TRANCHE
                    pos["adds_done"] += 1
                    pos["add_fills"].append({"level_pct":level_pct*100,"fill":add_fill})
                    pos["mode"] = "AVERAGE_RECOVERY"
                    pos["recovery_needed"] = True
                    pos["recovery_since_i"] = t
                    added_today = True

                avg_cost = pos["invested"]/(pos["qty"]*(1-fee_per_side))
                fill, reason = None, None

                if pos["adds_done"] > 0:
                    # After any add: sell ALL shares at weighted average cost,
                    # but never on the same daily bar as an add.
                    if (not added_today and t > pos["recovery_since_i"] and hi >= avg_cost):
                        fill = op if op >= avg_cost else avg_cost
                        reason = "WEIGHTED_AVERAGE_RECOVERY"
                else:
                    # No add: retain the baseline ATR(3) trailing stop and 10% hard stop.
                    stop_hit = lo <= pos["stop"]
                    recovery_hit = (pos["recovery_needed"] and
                                    t > pos["recovery_since_i"] and hi >= entry)
                    if stop_hit:
                        fill = op if op < pos["stop"] else pos["stop"]
                        reason = "ATR3_TRAIL_OR_10PCT_HARD_STOP"
                    elif recovery_hit:
                        fill = op if op >= entry else entry
                        reason = "ENTRY_PRICE_RECOVERY"
                    else:
                        if cl < entry and not pos["recovery_needed"]:
                            pos["recovery_needed"] = True
                            pos["recovery_since_i"] = t
                        pos["highwater"] = max(pos["highwater"], hi)
                        if np.isfinite(pos["entry_atr"]) and pos["entry_atr"] > 0:
                            pos["stop"] = max(pos["stop"],
                                              pos["highwater"]-ATR_MULT*pos["entry_atr"])

                if fill is not None:
                    proceeds = pos["qty"]*fill*(1-fee_per_side)
                    cash += proceeds
                    trades.append({
                        "scenario":label, "symbol":SYMBOLS[j],
                        "entry_date":str(dates[pos["entry_i"]].date()),
                        "exit_date":str(dates[t].date()),
                        "initial_entry":entry, "avg_cost":avg_cost, "exit_price":fill,
                        "adds":pos["adds_done"],
                        "add_levels":";".join(str(x["level_pct"]) for x in pos["add_fills"]),
                        "add_fill_prices":";".join(f'{x["fill"]:.6f}' for x in pos["add_fills"]),
                        "return_on_deployed_pct":(fill/avg_cost-1)*100,
                        "return_on_initial_tranche_pct":(fill/entry-1)*100,
                        "sessions":t-pos["entry_i"], "status":"closed",
                        "exit_reason":reason
                    })
                    pos = None

        # Queue at most one signal per session; execute on the next session open.
        if pos is None:
            candidates = []
            for j in range(N):
                if signal[t,j] and np.isfinite(ATR[t,j]) and ATR[t,j] > 0:
                    candidates.append({"j":j,"signal_i":t,
                                       "volume_ratio":volratio[t,j],"atr":ATR[t,j]})
            if candidates:
                candidates.sort(key=lambda q:q["volume_ratio"],reverse=True)
                pending.append(candidates[0])

        equity = cash
        if pos is not None:
            equity += pos["qty"]*Cn[t,pos["j"]]
        nav.append(equity)

    if pos is not None:
        j = pos["j"]
        mark = Cn[-1,j]
        avg = pos["invested"]/(pos["qty"]*(1-fee_per_side))
        trades.append({
            "scenario":label, "symbol":SYMBOLS[j],
            "entry_date":str(dates[pos["entry_i"]].date()),
            "exit_date":str(dates[-1].date()),
            "initial_entry":pos["entry"], "avg_cost":avg, "exit_price":mark,
            "adds":pos["adds_done"],
            "add_levels":";".join(str(x["level_pct"]) for x in pos["add_fills"]),
            "add_fill_prices":";".join(f'{x["fill"]:.6f}' for x in pos["add_fills"]),
            "return_on_deployed_pct":(mark/avg-1)*100,
            "return_on_initial_tranche_pct":(mark/pos["entry"]-1)*100,
            "sessions":T-1-pos["entry_i"], "status":"open_marked",
            "exit_reason":"OPEN_AT_TEST_END"
        })

    equity = pd.Series(nav,index=dates,dtype=float)
    daily = equity.pct_change().dropna()
    years = max((equity.index[-1]-equity.index[0]).days/365.25,1/365.25)
    dd = (equity/equity.cummax()-1)*100
    closed = [x for x in trades if x["status"]=="closed"]
    summary = {
        "scenario":label, "starting_capital":total_capital,
        "initial_position":TRANCHE,
        "add_levels_pct":";".join(str(x*100) for x in add_levels) or "none",
        "final_equity":float(equity.iloc[-1]),
        "total_return_pct":float((equity.iloc[-1]/total_capital-1)*100),
        "cagr_pct":float(((equity.iloc[-1]/total_capital)**(1/years)-1)*100),
        "max_drawdown_pct":float(dd.min()),
        "sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if len(daily)>1 and daily.std()>0 else np.nan,
        "closed_cycles":len(closed),
        "open_at_end":sum(x["status"]=="open_marked" for x in trades),
        "one_add_closed":sum(x["adds"]==1 for x in closed),
        "two_add_closed":sum(x["adds"]==2 for x in closed),
        "avg_closed_cycle_sessions":float(np.mean([x["sessions"] for x in closed])) if closed else np.nan,
        "longest_closed_cycle_sessions":max([x["sessions"] for x in closed],default=0),
        "open_position_symbol":pos and SYMBOLS[pos["j"]],
        "open_position_adds":pos and pos["adds_done"],
        "open_position_avg_cost":pos and pos["invested"]/(pos["qty"]*(1-fee_per_side)),
        "all_in_cost_per_side_pct":fee_per_side*100, "buy_fee_included_in_average_cost":True,
        "portfolio_model":"one active cycle; same 50k initial tranche; unused reserve remains cash"
    }
    return summary,trades,equity

# No-add controls keep exactly the same initial 50k tranche and capital base.
scenarios = [
    ([],100000.0,"NO_ADD_100K"),
    ([0.10],100000.0,"ADD_10_100K"),
    ([],150000.0,"NO_ADD_150K"),
    ([0.10,0.20],150000.0,"ADD_10_20_150K"),
]
summaries, all_trades, subperiods = [], [], []
# Sensitivity: zero cost, 10bp, 20bp, and 50bp all-in cost per side.
for fee_per_side in [0.0, 0.001, 0.002, 0.005]:
  for levels,capital,label in scenarios:
    fee_label = f"{label}_COST_{fee_per_side*100:.2f}PCT_SIDE"
    met,trs,equity = run(levels,capital,fee_label,fee_per_side)
    summaries.append(met)
    all_trades.extend(trs)
    for period,start,end in [
        ("2010-2015","2010-01-01","2016-01-01"),
        ("2016-2020","2016-01-01","2021-01-01"),
        ("2021-2026","2021-01-01",END)
    ]:
        sub = equity.loc[(equity.index>=pd.Timestamp(start))&(equity.index<=pd.Timestamp(end))]
        if len(sub)<3:
            continue
        d = sub.pct_change().dropna()
        yrs = max((sub.index[-1]-sub.index[0]).days/365.25,1/365.25)
        subperiods.append({
            "scenario":label,"period":period,
            "start_equity":float(sub.iloc[0]),"end_equity":float(sub.iloc[-1]),
            "cagr_pct":float(((sub.iloc[-1]/sub.iloc[0])**(1/yrs)-1)*100),
            "max_drawdown_pct":float((sub/sub.cummax()-1).min()*100),
            "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan
        })
    print("COMPLETED",fee_label,flush=True)

# Sanity checks: closed recovery trades must exit at/above the recorded average cost.
trdf = pd.DataFrame(all_trades)
if not trdf.empty:
    rec = trdf[(trdf.status=="closed") & (trdf.exit_reason=="WEIGHTED_AVERAGE_RECOVERY")]
    if len(rec) and (rec.exit_price + 1e-8 < rec.avg_cost).any():
        raise AssertionError("Weighted-average recovery exit below average cost")
    if ((trdf.status=="closed") & (trdf.exit_date < trdf.entry_date)).any():
        raise AssertionError("Exit date precedes entry date")

pd.DataFrame(summaries).to_csv("averaging_down_summary.csv",index=False)
trdf.to_csv("averaging_down_trades.csv",index=False)
pd.DataFrame(subperiods).to_csv("averaging_down_subperiods.csv",index=False)
print("\n=== AVERAGING DOWN / COST SENSITIVITY ===")
print(pd.DataFrame(summaries).to_string(index=False))
