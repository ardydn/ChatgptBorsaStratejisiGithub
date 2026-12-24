import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# Zero-cost, price-only portfolio comparison. Each slot has an independent
# 50,000 TL initial tranche and its own reserved cash for planned additions.
SYMBOLS = ["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START, END = "2010-01-01", "2026-12-23"
TRANCHE = 50000.0
ATR_LEN, ATR_MULT, HARD_STOP = 14, 3.0, 0.10
SLOT_COUNTS = [1, 2]

frames = {}
action_rows = []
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
    # Audit all provider-supplied corporate actions; do not silently ignore them.
    for col, action_type in [("dividends","cash_dividend"),("stock splits","bonus_split")]:
        if col in df.columns:
            for action_date, value in df[col].items():
                value = pd.to_numeric(value, errors="coerce")
                if pd.notna(value) and value != 0:
                    action_rows.append({"symbol":symbol,"date":str(pd.Timestamp(action_date).date()),
                                        "type":action_type,"value":float(value),
                                        "rights_issue_pct":0.0})
    try:
        cap = bp.Ticker(symbol).splits
        if cap is not None and not cap.empty:
            for action_date, row in cap.iterrows():
                rights = float(row.get("RightsIssue",0) or 0)
                bonus_cap = float(row.get("BonusFromCapital",0) or 0)
                bonus_div = float(row.get("BonusFromDividend",0) or 0)
                if rights or bonus_cap or bonus_div:
                    action_rows.append({"symbol":symbol,"date":str(pd.Timestamp(action_date).date()),
                                        "type":"capital_increase","value":bonus_cap+bonus_div,
                                        "rights_issue_pct":rights})
    except Exception as exc:
        print(f"ACTION_AUDIT_WARNING {symbol}: {exc}", flush=True)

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

# Fixed entry rule retained from the earlier strategy.
signal = ((rsi.shift(1)<30) & (rsi>=30) & (C>=O) & (V>volma)).fillna(False).to_numpy(bool)
volratio = (V/volma).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)
ATR = atr.to_numpy(float)

# Convert historical cash dividends into the split-adjusted share units used
# by the TradingView OHLCV series.
DIV = pd.DataFrame(0.0, index=dates, columns=SYMBOLS)
for sym in SYMBOLS:
    df = frames[sym]
    div_col = pd.to_numeric(df.get("dividends", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    split_col = pd.to_numeric(df.get("stock splits", pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
    split_events = [(pd.Timestamp(d), float(v)) for d,v in split_col.items() if v > 0]
    for event_date, amount in div_col.items():
        amount = float(amount)
        event_date = pd.Timestamp(event_date)
        if amount <= 0 or event_date not in dates:
            continue
        future_factor = 1.0
        for split_date, split_ratio in split_events:
            if split_date > event_date:
                future_factor *= split_ratio
        DIV.loc[event_date, sym] += amount / future_factor

def run(add_levels, slot_count, budget_per_slot, label):
    cash = [float(budget_per_slot) for _ in range(slot_count)]
    total_dividend_cash = 0.0
    positions, pending = {}, []
    nav, trades, open_counts, invested_values = [], [], [], []
    for t in range(T):
        # Prior-close signals execute at today's open. Highest relative volume first.
        todays = sorted(pending, key=lambda q:q["volume_ratio"], reverse=True)
        pending = []
        free_slots = [k for k in range(slot_count) if k not in positions]
        used_symbols = {p["j"] for p in positions.values()}
        for q in todays:
            j, px = q["j"], On[t,q["j"]]
            if j in used_symbols or not np.isfinite(px) or px <= 0:
                continue
            if not free_slots:
                break
            slot = free_slots.pop(0)
            if cash[slot] < TRANCHE:
                continue
            cash[slot] -= TRANCHE
            entry_atr = q["atr"]
            initial_stop = max(px*(1-HARD_STOP), px-ATR_MULT*entry_atr)
            positions[slot] = {
                "j":j, "entry":px, "qty":TRANCHE/px, "invested":TRANCHE,
                "entry_i":t, "entry_atr":entry_atr, "highwater":px,
                "stop":initial_stop, "adds_done":0, "add_fills":[],
                "recovery_needed":False, "recovery_since_i":-1
            }
            used_symbols.add(j)

        for slot in list(positions):
            p = positions[slot]
            j = p["j"]
            op, hi, lo, cl = On[t,j], Hn[t,j], Ln[t,j], Cn[t,j]
            if not all(np.isfinite(x) for x in [op,hi,lo,cl]):
                continue
            # Only positions held before the ex-date receive the dividend.
            if t > p["entry_i"] and DIV.iat[t,j] > 0:
                dividend_cash = p["qty"] * float(DIV.iat[t,j])
                cash[slot] += dividend_cash
                p["dividend_cash"] = p.get("dividend_cash", 0.0) + dividend_cash
                total_dividend_cash += dividend_cash
            added_today = False

            # Add levels are always measured from the ORIGINAL first fill.
            # A gap below a trigger fills at the open; otherwise at the trigger.
            while p["adds_done"] < len(add_levels) and t > p["entry_i"]:
                pct = add_levels[p["adds_done"]]
                trigger = p["entry"]*(1-pct)
                if lo > trigger or cash[slot] < TRANCHE:
                    break
                add_fill = op if op < trigger else trigger
                cash[slot] -= TRANCHE
                p["qty"] += TRANCHE/add_fill
                p["invested"] += TRANCHE
                p["adds_done"] += 1
                p["add_fills"].append({"level_pct":pct*100,"fill":add_fill})
                p["recovery_since_i"] = t
                added_today = True

            avg_cost = p["invested"]/p["qty"]
            fill, reason = None, None
            if p["adds_done"] > 0:
                # Once an add fills, all shares exit together at weighted average.
                # No same-day add-and-exit assumption: recovery starts next session.
                if not added_today and t > p["recovery_since_i"] and hi >= avg_cost:
                    fill = op if op >= avg_cost else avg_cost
                    reason = "WEIGHTED_AVERAGE_RECOVERY"
            else:
                stop_hit = lo <= p["stop"]
                recovery_hit = (p["recovery_needed"] and
                                t > p["recovery_since_i"] and hi >= p["entry"])
                if stop_hit:
                    fill = op if op < p["stop"] else p["stop"]
                    reason = "ATR14_X3_TRAIL_OR_10PCT_HARD_STOP"
                elif recovery_hit:
                    fill = op if op >= p["entry"] else p["entry"]
                    reason = "ENTRY_PRICE_RECOVERY"
                else:
                    if cl < p["entry"] and not p["recovery_needed"]:
                        p["recovery_needed"] = True
                        p["recovery_since_i"] = t
                    p["highwater"] = max(p["highwater"], hi)
                    if np.isfinite(p["entry_atr"]) and p["entry_atr"] > 0:
                        p["stop"] = max(p["stop"], p["highwater"]-ATR_MULT*p["entry_atr"])

            if fill is not None:
                proceeds = p["qty"]*fill
                cash[slot] += proceeds
                trades.append({
                    "scenario":label, "slot":slot+1, "symbol":SYMBOLS[j],
                    "entry_date":str(dates[p["entry_i"]].date()),
                    "exit_date":str(dates[t].date()),
                    "initial_entry":p["entry"], "avg_cost":avg_cost, "exit_price":fill,
                    "adds":p["adds_done"],
                    "add_levels":";".join(str(x["level_pct"]) for x in p["add_fills"]),
                    "add_fill_prices":";".join(f'{x["fill"]:.6f}' for x in p["add_fills"]),
                    "return_on_deployed_pct":(fill/avg_cost-1)*100,
                    "dividend_cash":p.get("dividend_cash",0.0),
                    "sessions":t-p["entry_i"], "status":"closed", "exit_reason":reason
                })
                del positions[slot]

        # Queue every eligible close signal for the next session; free slots decide
        # how many can be accepted. A symbol already held cannot be opened twice.
        held = {p["j"] for p in positions.values()}
        candidates = []
        for j in range(N):
            if signal[t,j] and j not in held and np.isfinite(ATR[t,j]) and ATR[t,j] > 0:
                candidates.append({"j":j,"volume_ratio":volratio[t,j],"atr":ATR[t,j]})
        candidates.sort(key=lambda q:q["volume_ratio"], reverse=True)
        pending = candidates

        equity = sum(cash)
        deployed = 0.0
        for p in positions.values():
            mark = Cn[t,p["j"]]
            equity += p["qty"]*mark
            deployed += p["qty"]*mark
        nav.append(equity)
        open_counts.append(len(positions))
        invested_values.append(deployed)

    for slot,p in positions.items():
        j=p["j"]; mark=Cn[-1,j]; avg=p["invested"]/p["qty"]
        trades.append({
            "scenario":label, "slot":slot+1, "symbol":SYMBOLS[j],
            "entry_date":str(dates[p["entry_i"]].date()),
            "exit_date":str(dates[-1].date()),
            "initial_entry":p["entry"], "avg_cost":avg, "exit_price":mark,
            "adds":p["adds_done"],
            "add_levels":";".join(str(x["level_pct"]) for x in p["add_fills"]),
            "add_fill_prices":";".join(f'{x["fill"]:.6f}' for x in p["add_fills"]),
            "return_on_deployed_pct":(mark/avg-1)*100,
            "dividend_cash":p.get("dividend_cash",0.0),
            "sessions":T-1-p["entry_i"], "status":"open_marked",
            "exit_reason":"OPEN_AT_TEST_END"
        })

    equity = pd.Series(nav,index=dates,dtype=float)
    daily = equity.pct_change().dropna()
    years = max((equity.index[-1]-equity.index[0]).days/365.25,1/365.25)
    dd = (equity/equity.cummax()-1)*100
    closed = [x for x in trades if x["status"]=="closed"]
    total_capital = slot_count*budget_per_slot
    summary = {
        "scenario":label, "slots":slot_count, "capital_per_slot":budget_per_slot,
        "starting_capital":total_capital, "initial_tranche_per_slot":TRANCHE,
        "add_levels_pct":";".join(str(x*100) for x in add_levels) or "none",
        "final_equity":float(equity.iloc[-1]),
        "dividend_cash_received":total_dividend_cash,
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
        "average_open_slots":float(np.mean(open_counts)),
        "average_deployed_capital":float(np.mean(invested_values)),
        "open_symbols":";".join(SYMBOLS[p["j"]] for p in positions.values()),
        "open_adds":";".join(str(p["adds_done"]) for p in positions.values()),
        "portfolio_model":"independent slots; each slot reserves its own add tranches; zero transaction costs"
    }
    return summary,trades,equity

summaries, all_trades, subperiods = [], [], []
for slots in SLOT_COUNTS:
    for add_levels, reserve_per_slot, key in [
        ([],100000.0,"NO_ADD_100K_BUDGET"),
        ([0.08],100000.0,"ADD_8_100K_BUDGET"),
        ([0.10],100000.0,"ADD_10_100K_BUDGET"),
        ([0.12],100000.0,"ADD_12_100K_BUDGET"),
        ([0.15],100000.0,"ADD_15_100K_BUDGET"),
        ([],150000.0,"NO_ADD_150K_BUDGET"),
        ([0.10],150000.0,"ADD_10_ONLY_150K_BUDGET"),
        ([0.10,0.20],150000.0,"ADD_10_20_150K_BUDGET")
    ]:
        label=f"{key}_{slots}_SLOT"
        met,trs,equity=run(add_levels,slots,reserve_per_slot,label)
        summaries.append(met); all_trades.extend(trs)
        for period,start,end in [
            ("2010-2015","2010-01-01","2016-01-01"),
            ("2016-2020","2016-01-01","2021-01-01"),
            ("2021-2026","2021-01-01",END)
        ]:
            sub=equity.loc[(equity.index>=pd.Timestamp(start))&(equity.index<=pd.Timestamp(end))]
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

trdf=pd.DataFrame(all_trades)
action_df = pd.DataFrame(action_rows).drop_duplicates() if action_rows else pd.DataFrame(
    columns=["symbol","date","type","value","rights_issue_pct"])
if not action_df.empty and not trdf.empty:
    action_df["overlapping_trade_count"] = 0
    action_df["overlapping_scenarios"] = ""
    for idx, event in action_df.iterrows():
        evdate = pd.Timestamp(event["date"])
        mask = ((trdf["symbol"]==event["symbol"]) &
                (pd.to_datetime(trdf["entry_date"]) < evdate) &
                (pd.to_datetime(trdf["exit_date"]) >= evdate))
        action_df.loc[idx,"overlapping_trade_count"] = int(mask.sum())
        action_df.loc[idx,"overlapping_scenarios"] = ";".join(sorted(trdf.loc[mask,"scenario"].unique()))
action_df.to_csv("averaging_down_corporate_actions_audit.csv",index=False)
if not trdf.empty:
    rec=trdf[(trdf.status=="closed")&(trdf.exit_reason=="WEIGHTED_AVERAGE_RECOVERY")]
    if len(rec) and (rec.exit_price+1e-8<rec.avg_cost).any():
        raise AssertionError("Weighted-average recovery exit below average cost")
    if ((trdf.status=="closed")&(trdf.exit_date<trdf.entry_date)).any():
        raise AssertionError("Exit date precedes entry date")

pd.DataFrame(summaries).to_csv("averaging_down_portfolio_summary.csv",index=False)
trdf.to_csv("averaging_down_portfolio_trades.csv",index=False)
pd.DataFrame(subperiods).to_csv("averaging_down_portfolio_subperiods.csv",index=False)
print("\n=== ZERO-COST AVERAGING-DOWN PORTFOLIO RESULTS ===")
print(pd.DataFrame(summaries).to_string(index=False))
