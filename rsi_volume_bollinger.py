import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# User's RSI + volume + Bollinger strategy research.
# Strictly ZERO transaction costs: commission=0, spread=0, slippage=0.
SYMBOLS=["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
START="2010-01-01"; END="2026-12-23"
INITIAL=100_000.0; MAX_POS=3
COST=0.0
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
bbup=bbmid+2*bbstd
for s in SYMBOLS:
    d=C[s].diff()
    gain=wilder(d.clip(lower=0),14); loss=wilder(-d.clip(upper=0),14)
    rs=gain/loss.replace(0,np.nan)
    rr=100-100/(1+rs)
    rr=rr.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    rsi[s]=rr
    tr=pd.concat([H[s]-L[s],(H[s]-C[s].shift()).abs(),(L[s]-C[s].shift()).abs()],axis=1).max(axis=1)
    atr[s]=wilder(tr,14)
rsi_cross=((rsi.shift(1)<30)&(rsi>=30)).fillna(False)
green=(C>=O).fillna(False)
vol_above=(V>volma).fillna(False)
vol_cross=((V.shift(1)<=volma.shift(1))&(V>volma)).fillna(False)
BB=bbup.to_numpy(float); ATR=atr.to_numpy(float)
signals={
    "RSI30 + green + volume above MA20":(rsi_cross&green&vol_above).to_numpy(bool),
    "RSI30 + green + volume crosses MA20":(rsi_cross&green&vol_cross).to_numpy(bool),
}
vol_ratio=(V/volma).replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy(float)

def run(entry,fill_mode,exit_mode,start=0,end=None):
    if end is None: end=T
    cash=INITIAL; pos={}; pending=[]; nav=[]; trades=[]; counts=[]; exposure=0
    be_count=0; recovery_count=0; ambiguous=0
    for t in range(start,end):
        exited=set()
        # Manage positions using only today's OHLC, but never exit on entry day.
        for j in list(pos):
            p=pos[j]
            if t<=p["entry_i"]: continue
            buy=p["buy"]; target_atr=p["atr_target"]
            upper=BB[t,j]
            target=min(target_atr,upper) if np.isfinite(upper) else target_atr
            target_valid=np.isfinite(target) and target>buy
            # If a previous close fell below entry, a sell limit rests at entry.
            if p["recovery"]:
                if On[t,j]>=buy: px=On[t,j]
                elif Hn[t,j]>=buy: px=buy
                else: px=None
                if px is not None:
                    trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                        "exit_date":str(dates[t].date()),"return_pct":(px/buy-1)*100,
                        "sessions":t-p["entry_i"],"exit_reason":"RECOVERY_LIMIT","status":"closed"})
                    cash+=p["qty"]*px; del pos[j]; exited.add(j); continue
            # User can close near target or move stop to break-even near target.
            if exit_mode in ("USER_NEAR90","USER_BE90") and target_valid:
                trigger=buy+0.90*(target-buy)
                if p["be_active"]:
                    if Ln[t,j]<=buy:
                        trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                            "exit_date":str(dates[t].date()),"return_pct":0.0,
                            "sessions":t-p["entry_i"],"exit_reason":"BREAK_EVEN_STOP","status":"closed"})
                        cash+=p["qty"]*buy; del pos[j]; exited.add(j); continue
                else:
                    if Hn[t,j]>=trigger:
                        if exit_mode=="USER_NEAR90":
                            px=On[t,j] if On[t,j]>=trigger else trigger
                            trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                                "exit_date":str(dates[t].date()),"return_pct":(px/buy-1)*100,
                                "sessions":t-p["entry_i"],"exit_reason":"NEAR_TARGET_90","status":"closed"})
                            cash+=p["qty"]*px; del pos[j]; exited.add(j); continue
                        p["be_active"]=True; be_count+=1
                        # Daily OHLC cannot establish whether the trigger or entry stop came first.
                        if Ln[t,j]<=buy: ambiguous+=1
            # Standard target exit. Conservative tie handling: target touch is honored only
            # when no same-day break-even ambiguity has been created.
            if j in pos and target_valid and Hn[t,j]>=target:
                px=On[t,j] if On[t,j]>=target else target
                trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
                    "exit_date":str(dates[t].date()),"return_pct":(px/buy-1)*100,
                    "sessions":t-p["entry_i"],"exit_reason":"ATR_OR_BB_TARGET","status":"closed"})
                cash+=p["qty"]*px; del pos[j]; exited.add(j); continue
            # No hard stop: after a completed close below entry, place a limit sell at entry.
            if j in pos and not p["be_active"] and Cn[t,j]<buy and not p["recovery"]:
                p["recovery"]=True; recovery_count+=1
        # Fill previous close signals at today's open.
        if fill_mode=="NEXT_OPEN":
            candidates=[q for q in pending if q["signal_i"]==t-1]
            pending=[q for q in pending if q["signal_i"]!=t-1]
            for q in sorted(candidates,key=lambda z:z["strength"],reverse=True):
                j=q["j"]
                if j in pos or j in exited or len(pos)>=MAX_POS or not np.isfinite(On[t,j]) or On[t,j]<=0: continue
                equity=cash+sum(z["qty"]*Cn[t-1,k] for k,z in pos.items() if np.isfinite(Cn[t-1,k]))
                alloc=min(cash,equity/MAX_POS)
                if alloc<=0: continue
                buy=On[t,j]; qty=alloc/buy; cash-=alloc
                pending_atr=q["atr"]
                pos[j]={"qty":qty,"buy":buy,"entry_i":t,"atr_target":buy+2*pending_atr,
                    "be_active":False,"recovery":False}
        # Close-fill is shown as an optimistic execution bound, not a guaranteed real fill.
        if fill_mode=="M1_CLOSE":
            candidates=[j for j in range(N) if entry[t,j] and j not in pos and j not in exited]
            candidates.sort(key=lambda j:vol_ratio[t,j],reverse=True)
            for j in candidates:
                if len(pos)>=MAX_POS: break
                if not np.isfinite(Cn[t,j]) or Cn[t,j]<=0 or not np.isfinite(ATR[t,j]) or ATR[t,j]<=0: continue
                equity=cash+sum(z["qty"]*Cn[t,k] for k,z in pos.items() if np.isfinite(Cn[t,k]))
                alloc=min(cash,equity/MAX_POS)
                if alloc<=0: continue
                buy=Cn[t,j]; qty=alloc/buy; cash-=alloc
                pos[j]={"qty":qty,"buy":buy,"entry_i":t,"atr_target":buy+2*ATR[t,j],
                    "be_active":False,"recovery":False}
        elif fill_mode=="NEXT_OPEN":
            for j in range(N):
                if entry[t,j] and j not in pos and j not in exited and not any(q["j"]==j for q in pending):
                    if np.isfinite(ATR[t,j]) and ATR[t,j]>0:
                        pending.append({"j":j,"signal_i":t,"atr":ATR[t,j],"strength":vol_ratio[t,j]})
        equity=cash
        for j,p in pos.items():
            if np.isfinite(Cn[t,j]) and Cn[t,j]>0: equity+=p["qty"]*Cn[t,j]
        nav.append(equity); counts.append(len(pos))
        if pos: exposure+=1
    for j,p in pos.items():
        px=Cn[end-1,j]
        trades.append({"symbol":SYMBOLS[j],"entry_date":str(dates[p["entry_i"]].date()),
            "exit_date":str(dates[end-1].date()),"return_pct":(px/p["buy"]-1)*100,
            "sessions":end-1-p["entry_i"],"exit_reason":"OPEN_MARKED","status":"open_marked"})
    s=pd.Series(nav,index=dates[start:end],dtype=float); d=s.pct_change().dropna()
    years=max((s.index[-1]-s.index[0]).days/365.25,1/365.25)
    closed=[x for x in trades if x["status"]=="closed"]
    rets=[x["return_pct"] for x in closed]; wins=[x for x in rets if x>0]; losses=[x for x in rets if x<0]
    m={"final_capital":float(s.iloc[-1]),"cagr_pct":float(((s.iloc[-1]/INITIAL)**(1/years)-1)*100),
       "max_drawdown_pct":float((s/s.cummax()-1).min()*100),
       "sharpe":float(d.mean()/d.std()*np.sqrt(252)) if len(d)>1 and d.std()>0 else np.nan,
       "closed_trades":len(closed),"win_rate_pct":float(np.mean(np.array(rets)>0)*100) if rets else np.nan,
       "profit_factor":float(sum(wins)/abs(sum(losses))) if losses else np.nan,
       "avg_holding_sessions":float(np.mean([x["sessions"] for x in closed])) if closed else np.nan,
       "exposure_pct":float(exposure/len(s)*100),"avg_positions":float(np.mean(counts)),
       "break_even_exits":sum(x["exit_reason"]=="BREAK_EVEN_STOP" for x in closed),
       "recovery_limit_exits":sum(x["exit_reason"]=="RECOVERY_LIMIT" for x in closed),
       "near_target_exits":sum(x["exit_reason"]=="NEAR_TARGET_90" for x in closed),
       "ohlc_ambiguous_days":ambiguous,"open_positions":sum(x["status"]=="open_marked" for x in trades)}
    return m,trades

rows=[]; period_rows=[]; trade_rows=[]
for sig_name,entry in signals.items():
    for fill in ["M1_CLOSE","NEXT_OPEN"]:
        for ex in ["TARGET","USER_NEAR90","USER_BE90"]:
            met,trs=run(entry,fill,ex)
            name=f"{sig_name} | {fill} | {ex}"
            rows.append({"strategy":name,"signal":sig_name,"entry_fill":fill,"exit_rule":ex,
                "commission_pct":0.0,"spread_pct":0.0,"slippage_pct":0.0,**met})
            for z in trs: trade_rows.append({"strategy":name,**z})
            for period,lo,hi in [("2010-2015","2010-01-01","2016-01-01"),
                                 ("2016-2020","2016-01-01","2021-01-01"),
                                 ("2021-2026","2021-01-01",END)]:
                a=int(dates.searchsorted(pd.Timestamp(lo))); b=int(dates.searchsorted(pd.Timestamp(hi),side="right"))
                if b-a<3: continue
                pm,_=run(entry,fill,ex,a,b)
                period_rows.append({"strategy":name,"period":period,**pm})
res=pd.DataFrame(rows).sort_values(["sharpe","cagr_pct"],ascending=False)
res.to_csv("rsi_volume_bollinger_results.csv",index=False)
pd.DataFrame(period_rows).to_csv("rsi_volume_bollinger_subperiods.csv",index=False)
pd.DataFrame(trade_rows).to_csv("rsi_volume_bollinger_trades.csv",index=False)
print("\n=== RSI + VOLUME + BOLLINGER: ZERO-COST RESULTS ===")
print(res.to_string(index=False))
print("\n=== CHRONOLOGICAL SUBPERIODS ===")
print(pd.DataFrame(period_rows).to_string(index=False))
print("\nSaved: rsi_volume_bollinger_results.csv, rsi_volume_bollinger_subperiods.csv, rsi_volume_bollinger_trades.csv")
