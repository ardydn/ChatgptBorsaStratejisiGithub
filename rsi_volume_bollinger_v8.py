import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# V3: corrected daily execution model, two 50k slots, zero costs.
SYMBOLS = ["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START, END = "2010-01-01", "2026-12-23"
INITIAL, SLOT_COUNT = 100000.0, 2
SLOT_INITIAL = INITIAL / SLOT_COUNT
HARD_STOPS = [0.08, 0.10, 0.12, 0.15]
BE_LEVELS = [None, 0.50, 0.75]
ATR_TARGETS = [1.0, 1.5, 2.0, 2.5, 3.0]
TRAIL_MULTS = [2.0, 2.5, 3.0]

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
atr = pd.DataFrame(index=dates, columns=SYMBOLS, dtype=float)
volma = V.rolling(20, min_periods=20).mean()
bbmid = C.rolling(20, min_periods=20).mean()
bbstd = C.rolling(20, min_periods=20).std(ddof=0)
# Crucial: today's executable BB level is yesterday's completed upper band.
bb_exec = (bbmid + 2*bbstd).shift(1).to_numpy(float)
for s in SYMBOLS:
    d = C[s].diff()
    gain = wilder(d.clip(lower=0),14)
    loss = wilder(-d.clip(upper=0),14)
    rs = gain / loss.replace(0,np.nan)
    rr = 100 - 100/(1+rs)
    rr = rr.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    rsi[s] = rr
    tr = pd.concat([H[s]-L[s],(H[s]-C[s].shift()).abs(),(L[s]-C[s].shift()).abs()],axis=1).max(axis=1)
    atr[s] = wilder(tr,14)

# Original entry retained. V8 tests broad-market regime filters from XU100.
signal_base = ((rsi.shift(1)<30) & (rsi>=30) & (C>=O) & (V>volma)).fillna(False)

# Load the BIST 100 benchmark independently, retaining its 2008 warm-up history
# before aligning to the common stock sessions used by the execution engine.
print("Downloading XU100 benchmark", flush=True)
idx = bp.Index("XU100").history(start="2008-01-01", end=END, interval="1d")
if idx is None or idx.empty:
    raise RuntimeError("No XU100 benchmark data")
idx = idx.copy()
idx.index = pd.to_datetime(idx.index)
if getattr(idx.index, "tz", None) is not None:
    idx.index = idx.index.tz_localize(None)
idx = idx[~idx.index.duplicated(keep="last")].sort_index()
idx.columns = [str(c).strip().lower() for c in idx.columns]
if "close" not in idx.columns:
    raise RuntimeError("XU100 history missing close")
idx_close = pd.to_numeric(idx["close"], errors="coerce")
idx_sma50 = idx_close.rolling(50, min_periods=50).mean()
idx_sma150 = idx_close.rolling(150, min_periods=150).mean()
idx_sma200 = idx_close.rolling(200, min_periods=200).mean()
# Reindex only after indicators are calculated, so the warm-up is not lost.
mkt_close = idx_close.reindex(dates)
mkt_sma50 = idx_sma50.reindex(dates)
mkt_sma150 = idx_sma150.reindex(dates)
mkt_sma200 = idx_sma200.reindex(dates)
market_masks = {
    "NO_FILTER": pd.Series(True,index=dates),
    "XU100_ABOVE_SMA150": mkt_close > mkt_sma150,
    "XU100_ABOVE_SMA200": mkt_close > mkt_sma200,
    "XU100_SMA150_RISING_20": mkt_sma150 > mkt_sma150.shift(20),
    "XU100_ABOVE_SMA150_AND_RISING": (mkt_close > mkt_sma150) & (mkt_sma150 > mkt_sma150.shift(20)),
    "XU100_SMA50_ABOVE_SMA150": mkt_sma50 > mkt_sma150,
    "XU100_ABOVE_SMA200_AND_RISING": (mkt_close > mkt_sma200) & (mkt_sma200 > mkt_sma200.shift(20)),
}
ATR = atr.to_numpy(float)
VOLR = (V/volma).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)
RSI = rsi.to_numpy(float)

def run(rule, hard_stop_pct, be_fraction=None, recovery=True, volume_mult=1.0, signal_arr=None):
    if signal_arr is None: signal_arr = signal
    cash = [SLOT_INITIAL for _ in range(SLOT_COUNT)]
    positions, pending = {}, []
    nav, trades, open_counts = [], [], []
    be_activations = 0
    ambiguous_bars = 0
    skipped_signals = 0
    for t in range(T):
        # Signal from previous close fills at today's open.
        todays = [q for q in pending if q["signal_i"] == t-1]
        pending = [q for q in pending if q["signal_i"] != t-1]
        todays.sort(key=lambda q:q["volume_ratio"], reverse=True)
        free = [k for k in range(SLOT_COUNT) if k not in positions]
        for q,slot in zip(todays,free):
            j, px = q["j"], On[t,q["j"]]
            if not np.isfinite(px) or px <= 0 or cash[slot] <= 0:
                continue
            amount = cash[slot]
            cash[slot] = 0.0
            entry_atr = q["atr"]
            if rule.startswith("ATR_TARGET_"):
                target_kind, target_mult = "ATR", float(rule.split("_")[-1])
            elif rule == "BB_ONLY":
                target_kind, target_mult = "BB", None
            elif rule == "BB_OR_ATR2":
                target_kind, target_mult = "BB_OR_ATR", 2.0
            elif rule.startswith("DYN_TRAIL_"):
                target_kind, target_mult = "DYN_TRAIL", float(rule.split("_")[-1])
            elif rule.startswith("ATR_TRAIL_"):
                target_kind, target_mult = "TRAIL", float(rule.split("_")[-1])
            elif rule == "RSI60_EXIT":
                target_kind, target_mult = "RSI", 60.0
            elif rule == "CLOSE_BELOW_SMA20":
                target_kind, target_mult = "SMA", None
            else:
                raise ValueError(rule)
            initial_stop = px*(1-hard_stop_pct)
            if target_kind in ("TRAIL","DYN_TRAIL"):
                initial_stop = max(initial_stop, px-target_mult*entry_atr)
            positions[slot] = {
                "j":j,"entry":px,"entry_i":t,"qty":amount/px,"entry_atr":entry_atr,
                "hard_stop":initial_stop,"stop":initial_stop,"highwater":px,
                "target_kind":target_kind,"target_mult":target_mult,
                "be_active":False,"recovery":False
            }
        # Manage positions, including the entry day. Stop is conservatively first
        # if both stop and target are touched within one daily candle.
        for slot in list(positions):
            p = positions[slot]
            j, entry = p["j"], p["entry"]
            op, hi, lo, cl = On[t,j], Hn[t,j], Ln[t,j], Cn[t,j]
            if not all(np.isfinite(x) for x in [op,hi,lo,cl]):
                continue
            stop = p["stop"]
            stop_hit = lo <= stop
            target = None
            if p["target_kind"] == "ATR":
                target = entry + p["target_mult"]*p["entry_atr"]
            elif p["target_kind"] == "BB":
                b = bb_exec[t,j]
                target = b if np.isfinite(b) and b > entry else None
            elif p["target_kind"] == "BB_OR_ATR":
                b = bb_exec[t,j]
                atr_target = entry + p["target_mult"]*p["entry_atr"]
                target = min(atr_target,b) if np.isfinite(b) and b > entry else atr_target
            elif p["target_kind"] == "RSI":
                if t > p["entry_i"] and np.isfinite(RSI[t-1,j]) and RSI[t-1,j] >= 60:
                    target = op
            elif p["target_kind"] == "SMA":
                # Causal exit: yesterday's completed close below yesterday's SMA20
                # is known before today's open; never use today's close to fill today's open.
                sma20_prev = float(C.iloc[:t,j].tail(20).mean()) if t >= 20 else np.nan
                prev_close = Cn[t-1,j] if t > 0 else np.nan
                if t > p["entry_i"] and np.isfinite(sma20_prev) and np.isfinite(prev_close) and prev_close < sma20_prev:
                    target = op
            target_hit = target is not None and np.isfinite(target) and hi >= target
            recovery_hit = recovery and p["recovery"] and hi >= entry
            if stop_hit:
                fill = op if op < stop else stop
                reason = "TRAIL_OR_HARD_STOP" if p["target_kind"] in ("TRAIL","DYN_TRAIL") else ("BREAK_EVEN_STOP" if p["be_active"] else "HARD_STOP")
            elif recovery_hit:
                fill = op if op >= entry else entry
                reason = "RECOVERY_LIMIT"
            elif target_hit:
                if p["target_kind"] in ("RSI","SMA"):
                    fill = op
                else:
                    fill = op if op >= target else target
                reason = "TARGET_" + p["target_kind"]
            else:
                fill, reason = None, None
            if fill is not None:
                cash[slot] = p["qty"]*fill
                trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                    "exit_date":str(dates[t].date()),"entry_price":entry,"exit_price":fill,
                    "return_pct":(fill/entry-1)*100,"sessions":t-p["entry_i"],
                    "exit_reason":reason,"status":"closed","slot":slot+1})
                del positions[slot]
                continue
            # Arm break-even only after the trigger is observed; it applies next session.
            if be_fraction is not None and not p["be_active"] and target is not None and target > entry:
                trigger = entry + be_fraction*(target-entry)
                if hi >= trigger:
                    p["be_active"] = True
                    p["stop"] = max(p["stop"],entry)
                    be_activations += 1
                    if lo <= entry:
                        ambiguous_bars += 1
            # For chandelier, update stop after today's low/stop checks, using today's high.
            if p["target_kind"] in ("TRAIL","DYN_TRAIL"):
                p["highwater"] = max(p["highwater"],hi)
                atr_for_trail = p["entry_atr"] if p["target_kind"]=="TRAIL" else ATR[t,j]
                if np.isfinite(atr_for_trail) and atr_for_trail > 0:
                    trail = p["highwater"] - p["target_mult"]*atr_for_trail
                    p["stop"] = max(p["stop"],trail)
            if recovery and not p["be_active"] and cl < entry and not p["recovery"]:
                p["recovery"] = True
        # Queue signals at close for next session.
        for j in range(N):
            if signal_arr[t,j] and VOLR[t,j] >= volume_mult and np.isfinite(ATR[t,j]) and ATR[t,j] > 0:
                if not any(q["j"]==j for q in pending) and not any(p["j"]==j for p in positions.values()):
                    pending.append({"j":j,"signal_i":t,"atr":ATR[t,j],"volume_ratio":VOLR[t,j]})
        equity = sum(cash)
        for p in positions.values():
            j = p["j"]
            equity += p["qty"]*Cn[t,j]
        nav.append(equity)
        open_counts.append(len(positions))
    for slot,p in positions.items():
        j=p["j"]; mark=Cn[-1,j]
        trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
            "exit_date":str(dates[-1].date()),"entry_price":p["entry"],"exit_price":mark,
            "return_pct":(mark/p["entry"]-1)*100,"sessions":T-1-p["entry_i"],
            "exit_reason":"OPEN_MARKED","status":"open_marked","slot":slot+1})
    s = pd.Series(nav,index=dates,dtype=float)
    daily = s.pct_change().dropna()
    years = max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    closed = [x for x in trades if x["status"]=="closed"]
    rets = np.array([x["return_pct"] for x in closed],dtype=float)
    dd = (s/s.cummax()-1)*100
    metrics = {
        "rule":rule,"hard_stop_pct":-hard_stop_pct*100,
        "be_trigger_pct":None if be_fraction is None else be_fraction*100,
        "recovery_limit":recovery,"initial_capital":INITIAL,"final_capital":float(s.iloc[-1]),
        "cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
        "max_drawdown_pct":float(dd.min()),
        "sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if len(daily)>1 and daily.std()>0 else np.nan,
        "closed_trades":len(closed),"win_rate_pct":float((rets>0).mean()*100) if len(rets) else np.nan,
        "avg_trade_pct":float(rets.mean()) if len(rets) else np.nan,
        "avg_holding_sessions":float(np.mean([x["sessions"] for x in closed])) if closed else np.nan,
        "avg_open_positions":float(np.mean(open_counts)),
        "be_activations":be_activations,"ambiguous_be_bars":ambiguous_bars,
        "hard_stop_exits":sum(x["exit_reason"] in ("HARD_STOP","TRAIL_OR_HARD_STOP") for x in closed),
        "recovery_exits":sum(x["exit_reason"]=="RECOVERY_LIMIT" for x in closed),
        "target_exits":sum(x["exit_reason"].startswith("TARGET_") for x in closed),
        "open_positions":sum(x["status"]=="open_marked" for x in trades),
        "commission_pct":0.0,"spread_pct":0.0,"slippage_pct":0.0
    }
    return metrics,trades,s


# V8: test market-wide BIST 100 regime filters rather than filtering each stock
# individually. The market regime is known at signal close; entries still fill next open.
rows, trade_rows, sub_rows = [], [], []
base_signal = signal_base.to_numpy(bool)
for filter_name, filter_series in market_masks.items():
    market_ok = filter_series.fillna(False).to_numpy(bool)[:,None]
    sig = base_signal & market_ok
    for rule in ["ATR_TRAIL_2.5","ATR_TRAIL_3.0"]:
        met, trs, equity = run(rule,0.10,None,True,1.0,sig)
        met["trend_filter"] = filter_name
        rows.append(met)
        trade_rows.extend([{"trend_filter":filter_name,"rule":rule,**tr} for tr in trs])
        for label,lo,hi in [("2010-2015","2010-01-01","2016-01-01"),
                            ("2016-2020","2016-01-01","2021-01-01"),
                            ("2021-2026","2021-01-01",END)]:
            mask=(equity.index>=pd.Timestamp(lo))&(equity.index<=pd.Timestamp(hi))
            sub=equity.loc[mask]
            if len(sub)<3: continue
            d=sub.pct_change().dropna()
            yrs=max((sub.index[-1]-sub.index[0]).days/365.25,1/365.25)
            sub_rows.append({"trend_filter":filter_name,"rule":rule,
                "period":label,"start_equity":float(sub.iloc[0]),"end_equity":float(sub.iloc[-1]),
                "cagr_pct":float(((sub.iloc[-1]/sub.iloc[0])**(1/yrs)-1)*100),
                "max_drawdown_pct":float((sub/sub.cummax()-1).min()*100),
                "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan})
    print(f"COMPLETED market filter {filter_name}",flush=True)

res=pd.DataFrame(rows).sort_values(["sharpe","cagr_pct"],ascending=False)
res.to_csv("rsi_volume_bollinger_v8_market_grid.csv",index=False)
pd.DataFrame(sub_rows).to_csv("rsi_volume_bollinger_v8_subperiods.csv",index=False)
pd.DataFrame(trade_rows).to_csv("rsi_volume_bollinger_v8_trades.csv",index=False)
print("\\n=== V8 XU100 MARKET FILTER RESEARCH ===")
print(res.to_string(index=False))
