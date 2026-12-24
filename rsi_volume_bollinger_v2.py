import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# RSI + volume + green candle; two independent 50k capital slots.
# ZERO costs: commission=0, spread=0, slippage=0.
SYMBOLS=["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START="2010-01-01"; END="2026-12-23"
INITIAL=100_000.0; SLOT_COUNT=2; SLOT_INITIAL=INITIAL/SLOT_COUNT
COSTS=0.0
THRESHOLDS=[0.50,0.75,0.90]
HARD_STOP_PCT=0.10

frames={}
for symbol in SYMBOLS:
    print(f"Downloading {symbol}...",flush=True)
    df=bp.Ticker(symbol).history(start="2008-01-01",end=END,interval="1d",actions=True)
    if df is None or df.empty: raise RuntimeError(f"No data for {symbol}")
    df=df.copy(); df.index=pd.to_datetime(df.index)
    if getattr(df.index,"tz",None) is not None: df.index=df.index.tz_localize(None)
    df=df[~df.index.duplicated(keep="last")].sort_index()
    df.columns=[str(c).strip().lower() for c in df.columns]
    for col in ["open","high","low","close","volume"]:
        if col not in df.columns: raise RuntimeError(f"{symbol}: missing {col}")
    frames[symbol]=df

dates=frames[SYMBOLS[0]].index
for s in SYMBOLS[1:]: dates=dates.intersection(frames[s].index)
dates=dates.sort_values()
dates=dates[(dates>=pd.Timestamp(START))&(dates<=pd.Timestamp(END))]
def mat(field):
    return pd.DataFrame({s:pd.to_numeric(frames[s].reindex(dates)[field],errors="coerce") for s in SYMBOLS},index=dates)
O,H,L,C,V=[mat(x) for x in ["open","high","low","close","volume"]]
valid=C.notna().all(axis=1)&O.notna().all(axis=1)
O,H,L,C,V=[x.loc[valid] for x in [O,H,L,C,V]]
dates=C.index; T,N=C.shape
print(f"DATA: {N} symbols | {T} common sessions | {dates[0].date()} - {dates[-1].date()}",flush=True)
On,Hn,Ln,Cn,Vn=[x.to_numpy(float) for x in [O,H,L,C,V]]

def wilder(x,n): return x.ewm(alpha=1/n,min_periods=n,adjust=False).mean()
rsi=pd.DataFrame(index=dates,columns=SYMBOLS,dtype=float)
atr=pd.DataFrame(index=dates,columns=SYMBOLS,dtype=float)
volma=V.rolling(20,min_periods=20).mean()
bbmid=C.rolling(20,min_periods=20).mean()
bbstd=C.rolling(20,min_periods=20).std(ddof=0)
bbup=(bbmid+2*bbstd).to_numpy(float)
for s in SYMBOLS:
    d=C[s].diff()
    gain=wilder(d.clip(lower=0),14); loss=wilder(-d.clip(upper=0),14)
    rs=gain/loss.replace(0,np.nan)
    rr=100-100/(1+rs)
    rr=rr.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    rsi[s]=rr
    tr=pd.concat([H[s]-L[s],(H[s]-C[s].shift()).abs(),(L[s]-C[s].shift()).abs()],axis=1).max(axis=1)
    atr[s]=wilder(tr,14)
signal=((rsi.shift(1)<30)&(rsi>=30)&(C>=O)&(V>volma)).fillna(False).to_numpy(bool)
ATR=atr.to_numpy(float)
VOLR=(V/volma).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)

def run(be_fraction):
    slot_cash=[SLOT_INITIAL for _ in range(SLOT_COUNT)]
    positions={} # slot -> position
    pending=[]
    nav=[]; trades=[]; slot_occupancy=[]; be_activations=0; recovery_orders=0; ambiguous=0
    for t in range(T):
        # Fill yesterday's signal at today's open, one position per 50k slot.
        todays=[q for q in pending if q["signal_i"]==t-1]
        pending=[q for q in pending if q["signal_i"]!=t-1]
        todays.sort(key=lambda q:q["volume_ratio"],reverse=True)
        free=[k for k in range(SLOT_COUNT) if k not in positions]
        for q,slot in zip(todays,free):
            j=q["j"]; px=On[t,j]
            if not np.isfinite(px) or px<=0 or slot_cash[slot]<=0: continue
            amount=slot_cash[slot]; slot_cash[slot]=0.0
            positions[slot]={"symbol_i":j,"qty":amount/px,"entry":px,"entry_i":t,
                "hard_stop":px*(1-HARD_STOP_PCT),"atr_target":px+2*q["atr"],
                "be_active":False,"recovery":False}
        # Manage all open positions using today's OHLC. Stop is checked before target
        # when both are touched on the same daily candle (conservative ambiguity handling).
        for slot in list(positions):
            p=positions[slot]; j=p["symbol_i"]
            if t<=p["entry_i"]: continue
            entry=p["entry"]; stop=entry if p["be_active"] else p["hard_stop"]
            stop_hit=Ln[t,j]<=stop
            target_bb=bbup[t,j]
            target=min(p["atr_target"],target_bb) if np.isfinite(target_bb) and target_bb>entry else p["atr_target"]
            target_hit=np.isfinite(target) and Hn[t,j]>=target
            recovery_hit=p["recovery"] and Hn[t,j]>=entry
            # If a resting entry limit and stop are both touched on one daily candle,
            # assume the adverse stop was hit first.
            if stop_hit:
                fill=On[t,j] if On[t,j]<stop else stop
                reason="BREAK_EVEN_STOP" if p["be_active"] else "HARD_STOP_10"
            elif recovery_hit:
                fill=entry; reason="RECOVERY_LIMIT"
            elif target_hit:
                fill=On[t,j] if On[t,j]>=target else target
                reason="ATR_OR_BB_TARGET"
            else:
                fill=None
            if fill is not None:
                slot_cash[slot]=p["qty"]*fill
                trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                    "exit_date":str(dates[t].date()),"entry_price":entry,"exit_price":fill,
                    "return_pct":(fill/entry-1)*100,"sessions":t-p["entry_i"],
                    "exit_reason":reason,"status":"closed","slot":slot+1})
                del positions[slot]
                continue
            # When price has advanced X% of the way from entry to the current BB upper,
            # arm break-even for the NEXT session (avoids impossible same-candle sequencing).
            if not p["be_active"] and np.isfinite(target_bb) and target_bb>entry:
                trigger=entry+be_fraction*(target_bb-entry)
                if Hn[t,j]>=trigger:
                    p["be_active"]=True; be_activations+=1
            # If a candle closes below entry before BE is armed, rest a sell limit at entry.
            if not p["be_active"] and Cn[t,j]<entry and not p["recovery"]:
                p["recovery"]=True; recovery_orders+=1
        # Queue new signals at today's close for next session open.
        for j in range(N):
            if signal[t,j] and np.isfinite(ATR[t,j]) and ATR[t,j]>0:
                if not any(q["j"]==j for q in pending) and not any(p["symbol_i"]==j for p in positions.values()):
                    pending.append({"j":j,"signal_i":t,"atr":ATR[t,j],"volume_ratio":VOLR[t,j]})
        equity=sum(slot_cash)
        for p in positions.values():
            j=p["symbol_i"]
            if np.isfinite(Cn[t,j]): equity+=p["qty"]*Cn[t,j]
        nav.append(equity); slot_occupancy.append(len(positions))
    for slot,p in positions.items():
        j=p["symbol_i"]; mark=Cn[-1,j]
        trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
            "exit_date":str(dates[-1].date()),"entry_price":p["entry"],"exit_price":mark,
            "return_pct":(mark/p["entry"]-1)*100,"sessions":T-1-p["entry_i"],
            "exit_reason":"OPEN_MARKED","status":"open_marked","slot":slot+1})
    s=pd.Series(nav,index=dates,dtype=float); daily=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    closed=[x for x in trades if x["status"]=="closed"]
    returns=np.array([x["return_pct"] for x in closed],dtype=float)
    peak=s.cummax(); dd=(s/peak-1)*100
    result={"be_threshold_pct":be_fraction*100,"hard_stop_pct":-10.0,
        "initial_capital":INITIAL,"final_capital":float(s.iloc[-1]),
        "cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
        "max_drawdown_pct":float(dd.min()),
        "sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if len(daily)>1 and daily.std()>0 else np.nan,
        "closed_trades":len(closed),"win_rate_pct":float((returns>0).mean()*100) if len(returns) else np.nan,
        "avg_trade_pct":float(returns.mean()) if len(returns) else np.nan,
        "avg_holding_sessions":float(np.mean([x["sessions"] for x in closed])) if closed else np.nan,
        "avg_open_positions":float(np.mean(slot_occupancy)),
        "days_with_two_positions_pct":float(np.mean(np.array(slot_occupancy)==2)*100),
        "be_activations":be_activations,"recovery_limit_orders":recovery_orders,
        "hard_stop_exits":sum(x["exit_reason"]=="HARD_STOP_10" for x in closed),
        "break_even_exits":sum(x["exit_reason"]=="BREAK_EVEN_STOP" for x in closed),
        "recovery_limit_exits":sum(x["exit_reason"]=="RECOVERY_LIMIT" for x in closed),
        "target_exits":sum(x["exit_reason"]=="ATR_OR_BB_TARGET" for x in closed),
        "open_positions":sum(x["status"]=="open_marked" for x in trades),
        "open_unrealized_pct":float(np.mean([x["return_pct"] for x in trades if x["status"]=="open_marked"])) if any(x["status"]=="open_marked" for x in trades) else 0.0,
        "commission_pct":0.0,"spread_pct":0.0,"slippage_pct":0.0}
    return result,trades,s

all_results=[]; all_trades=[]; all_subperiods=[]
for fraction in THRESHOLDS:
    metrics,trade_list,equity=run(fraction)
    all_results.append(metrics)
    all_trades += [{"be_threshold_pct":fraction*100,**x} for x in trade_list]
    for label,start,end in [("2010-2015","2010-01-01","2016-01-01"),
                            ("2016-2020","2016-01-01","2021-01-01"),
                            ("2021-2026","2021-01-01",END)]:
        mask=(equity.index>=pd.Timestamp(start))&(equity.index<=pd.Timestamp(end))
        sub=equity.loc[mask]
        if len(sub)<3: continue
        daily=sub.pct_change().dropna()
        years=max((sub.index[-1]-sub.index[0]).days/365.25,1/365.25)
        all_subperiods.append({"be_threshold_pct":fraction*100,"period":label,
            "start_equity":float(sub.iloc[0]),"end_equity":float(sub.iloc[-1]),
            "period_return_pct":float((sub.iloc[-1]/sub.iloc[0]-1)*100),
            "cagr_pct":float(((sub.iloc[-1]/sub.iloc[0])**(1/years)-1)*100),
            "max_drawdown_pct":float((sub/sub.cummax()-1).min()*100),
            "sharpe":float(daily.mean()/daily.std()*np.sqrt(252)) if len(daily)>1 and daily.std()>0 else np.nan})
res=pd.DataFrame(all_results).sort_values("sharpe",ascending=False)
res.to_csv("rsi_volume_bollinger_v2_results.csv",index=False)
pd.DataFrame(all_subperiods).to_csv("rsi_volume_bollinger_v2_subperiods.csv",index=False)
pd.DataFrame(all_trades).to_csv("rsi_volume_bollinger_v2_trades.csv",index=False)
print("\n=== RSI + VOLUME + BB: 2 x 50K SLOTS, 10% HARD STOP, ZERO COST ===")
print(res.to_string(index=False))
print("\n=== SUBPERIODS ===")
print(pd.DataFrame(all_subperiods).to_string(index=False))
print("\nSaved v2 result, subperiod and trade CSVs.",flush=True)
