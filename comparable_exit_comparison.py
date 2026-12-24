import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# Apples-to-apples exit comparison: identical universe, signals, deposits,
# liquidity ranking, position sizing and portfolio capacity for every variant.
START, END = "2026-01-01", "2026-12-25"
INITIAL_CAPITAL, MONTHLY_CONTRIBUTION = 100000.0, 50000.0
MAX_POSITIONS, POSITION_FRACTION, ATR_MULT = 2, 0.50, 3.0
SCENARIOS = {"STOP_10": 0.10, "STOP_15": 0.15, "STOP_20": 0.20, "NO_STOP_COST_RECOVERY": None}

Q4 = """AEFES AGHOL AHGAZ AKBNK AKCNS AKFYE AKSA AKSEN ALARK ALBRK ALTNY ANHYT ANSGR ARCLK ASELS ASTOR AYGAZ BERA BIMAS BINHO BRSAN BRYAT BTCIM CANTE CCOLA CIMSA CVKMD CWENE DOAS DOHOL ECILC ECZYT EGEEN EGGUB EKGYO ENERY ENJSA ENKAI ENTRA EREGL EUREN FENER FROTO GARAN GLRMK GLYHO GRSEL GUBRF GWIND HALKB HEKTS ISCTR ISDMR ISMEN KARSN KATMR KCAER KCHOL KORDS KRDMD LMKDC MAVI MGROS MPARK OBAMS ODAS OTKAR OYAKC PAHOL PETKM PGSUS RGYAS RYSAS SAHOL SASA SISE SNGYO SOKM TABGD TAVHL TCELL TCKRC THYAO TKFEN TOASO TRALT TRENJ TRGYO TRMET TSKB TTKOM TTRAK TUKAS TUPRS TURSG ULKER VAKBN VESTL YKBNK ZOREN""".split()
Q4_ADDED = """AGHOL AHGAZ AKCNS AKFYE ALBRK ANHYT AYGAZ BINHO ECZYT EGEEN EGGUB ENTRA GLYHO GWIND ISDMR KARSN KATMR KCAER KORDS LMKDC RGYAS RYSAS SNGYO TABGD TCKRC TRGYO TTRAK""".split()
Q4_REMOVED = """BALSU BSOKE DAPGM DSTKF EFOR ESEN EUPWR GENIL GESAN GRTHO GSRAY IEYHO IZENR KLRHO KTLEV KUYAS MAGEN MIATK ODINE PASEU PATEK PSGYO QUAGR RALYH REEDR SARKY SKBNK""".split()
Q4=set(Q4)
Q3_ADDED={"ESEN","IEYHO","ODINE"}; Q3_REMOVED={"AGHOL","TABGD","TUREX"}
Q2_ADDED={"CVKMD","EUREN","PAHOL","PSGYO","SARKY"}; Q2_REMOVED={"EGEEN","KCAER","TSPOR","TTRAK","YEOTK"}
Q1_ADDED={"IZENR","KLRHO","QUAGR"}; Q1_REMOVED={"BINHO","CLEBI","IEYHO"}
Q3=(Q4-set(Q4_ADDED))|set(Q4_REMOVED)
Q2=(Q3-Q3_ADDED)|Q3_REMOVED
Q1=(Q2-Q2_ADDED)|Q2_REMOVED
UNIVERSE=sorted(Q1|Q2|Q3|Q4)

def active_symbols(d):
    if d<pd.Timestamp("2026-04-01"): return Q1
    if d<pd.Timestamp("2026-07-01"): return Q2
    if d<pd.Timestamp("2026-10-01"): return Q3
    return Q4

frames={}
for s in UNIVERSE:
    print("Downloading",s,flush=True)
    x=bp.Ticker(s).history(start="2025-01-01",end=END,interval="1d",actions=False)
    if x is None or x.empty: continue
    x=x.copy(); x.index=pd.to_datetime(x.index)
    if getattr(x.index,"tz",None) is not None: x.index=x.index.tz_localize(None)
    x=x[~x.index.duplicated(keep="last")].sort_index()
    x.columns=[str(c).strip().lower() for c in x.columns]
    if all(c in x.columns for c in ["open","high","low","close","volume"]): frames[s]=x
missing=sorted(set(UNIVERSE)-set(frames))
if len(frames)<90: raise RuntimeError(f"Incomplete universe: {len(frames)} symbols; missing={missing}")
dates=pd.DatetimeIndex(sorted(set().union(*[set(x.index) for x in frames.values()])))
dates=dates[(dates>=pd.Timestamp(START))&(dates<=pd.Timestamp(END))]
symbols=sorted(frames)
def matrix(col):
    return pd.DataFrame({s:pd.to_numeric(frames[s][col].reindex(dates),errors="coerce") for s in symbols},index=dates)
O,H,L,C,V=[matrix(k) for k in ["open","high","low","close","volume"]]

def wilder(x,n): return x.ewm(alpha=1/n,min_periods=n,adjust=False).mean()
rsi={}; atr={}
for s in symbols:
    d=C[s].diff(); g=wilder(d.clip(lower=0),14); loss=wilder(-d.clip(upper=0),14)
    rr=100-100/(1+g/loss.replace(0,np.nan))
    rr=rr.mask((loss==0)&(g>0),100).mask((g==0)&(loss>0),0); rsi[s]=rr
    pc=C[s].shift(1)
    tr=pd.concat([(H[s]-L[s]).abs(),(H[s]-pc).abs(),(L[s]-pc).abs()],axis=1).max(axis=1)
    atr[s]=wilder(tr,14)
RSI=pd.DataFrame(rsi,index=dates); ATR=pd.DataFrame(atr,index=dates)
VMA=V.rolling(20,min_periods=20).mean()
TURN=(C*V).rolling(20,min_periods=20).mean()
SIGNAL=((RSI.shift(1)<30)&(RSI>=30)&(C>=O)&(V>VMA)).fillna(False)

def run(label, stop_pct):
    cash=INITIAL_CAPITAL; pos={}; pending=[]; rows=[]; trades=[]
    contributed=INITIAL_CAPITAL; last_month=None; max_open=0
    for i,d in enumerate(dates):
        m=(d.year,d.month)
        if m!=last_month and d>=pd.Timestamp("2026-02-01"):
            cash+=MONTHLY_CONTRIBUTION; contributed+=MONTHLY_CONTRIBUTION
        last_month=m
        # Process prior-session signals at today's open.
        for sig in sorted(pending,key=lambda z:(-z["turn"],z["s"])):
            s=sig["s"]
            if len(pos)>=MAX_POSITIONS or s in [p["s"] for p in pos.values()]: continue
            px=O.at[d,s]
            if not np.isfinite(px) or px<=0: continue
            equity=cash+sum(p["qty"]*O.at[d,p["s"]] for p in pos.values() if np.isfinite(O.at[d,p["s"]]))
            budget=min(cash,equity*POSITION_FRACTION)
            qty=np.floor(budget/px); spend=qty*px
            if qty<1: continue
            cash-=spend
            pos[s]={"s":s,"entry":px,"qty":qty,"invested":spend,"entry_i":i,
                    "entry_atr":sig["atr"],"highwater":px,"underwater":False,"recovery_i":-1}
        pending=[]
        for s in list(pos):
            p=pos[s]; op,hi,lo,cl=[x.at[d,s] for x in [O,H,L,C]]
            if not all(np.isfinite(x) for x in [op,hi,lo,cl]): continue
            fill=reason=None
            # Fixed stop is checked before profit protection; gap-through fills at open.
            if stop_pct is not None:
                stop=p["entry"]*(1-stop_pct)
                if lo<=stop:
                    fill=op if op<stop else stop; reason=f"STOP_{int(stop_pct*100)}"
            if fill is None:
                if stop_pct is None:
                    if p["underwater"] and i>p["recovery_i"] and hi>=p["entry"]:
                        fill=op if op>=p["entry"] else p["entry"]; reason="COST_RECOVERY"
                    elif cl<p["entry"] and not p["underwater"]:
                        p["underwater"]=True; p["recovery_i"]=i
                # Evaluate today's stop using only the high-water mark known
                # before today's session. Update highwater after the check to avoid
                # using today's high to trigger an exit against today's low.
                trail=p["highwater"]-ATR_MULT*p["entry_atr"]
                if fill is None and trail>=p["entry"] and lo<=trail and op>=p["entry"]:
                    fill=op if op<trail else trail; reason="ATR3_PROFIT_ONLY"
                p["highwater"]=max(p["highwater"],hi)
            if fill is not None:
                cash+=p["qty"]*fill
                trades.append({"scenario":label,"symbol":s,"entry_date":str(dates[p["entry_i"]].date()),
                    "exit_date":str(d.date()),"entry":p["entry"],"exit":fill,
                    "return_pct":(fill/p["entry"]-1)*100,"reason":reason,"status":"closed"})
                del pos[s]
        max_open=max(max_open,len(pos))
        if i<len(dates)-1:
            for s in active_symbols(d):
                if s in symbols and SIGNAL.at[d,s] and s not in pos:
                    tv=TURN.at[d,s]; av=ATR.at[d,s]
                    if np.isfinite(tv) and np.isfinite(av) and av>0:
                        pending.append({"s":s,"turn":float(tv),"atr":float(av)})
        equity=cash
        for p in pos.values():
            mark=C.at[d,p["s"]]
            if np.isfinite(mark): equity+=p["qty"]*mark
        rows.append({"date":d,"equity":equity,"cash":cash,"open_positions":len(pos),"contributed":contributed})
    final=rows[-1]["equity"]
    for p in pos.values():
        mark=C.at[dates[-1],p["s"]]
        trades.append({"scenario":label,"symbol":p["s"],"entry_date":str(dates[p["entry_i"]].date()),
            "exit_date":str(dates[-1].date()),"entry":p["entry"],"exit":mark,
            "return_pct":(mark/p["entry"]-1)*100 if np.isfinite(mark) else np.nan,
            "reason":"OPEN_UNREALIZED","status":"open"})
    curve=pd.DataFrame(rows).set_index("date")
    flows=curve.contributed.diff().fillna(0); prev=curve.equity.shift(1)
    daily=((curve.equity-prev-flows)/prev).replace([np.inf,-np.inf],np.nan).fillna(0)
    twr=(1+daily).cumprod(); dd=(twr/twr.cummax()-1).min()
    rawdd=(curve.equity/curve.equity.cummax()-1).min()
    summary={"scenario":label,"total_contributed":contributed,"final_equity":final,
      "net_profit_tl":final-contributed,"return_on_contributions_pct":(final/contributed-1)*100,
      "twr_pct":(twr.iloc[-1]-1)*100,"max_twr_drawdown_pct":dd*100,
      "max_raw_drawdown_pct":rawdd*100,"max_open_positions":max_open,
      "open_at_end":len(pos),"ending_cash":curve.cash.iloc[-1],
      "closed_trades":sum(t["status"]=="closed" for t in trades),
      "open_unrealized_trades":sum(t["status"]=="open" for t in trades)}
    return summary,trades,curve

summaries=[]; trades=[]; curves=[]
for label,stop in SCENARIOS.items():
    sm,ts,cv=run(label,stop); summaries.append(sm); trades+=ts
    cv["scenario"]=label; curves.append(cv)
    print("RESULT",sm,flush=True)
pd.DataFrame(summaries).to_csv("exit_comparison_summary.csv",index=False)
pd.DataFrame(trades).to_csv("exit_comparison_trades.csv",index=False)
pd.concat(curves).to_csv("exit_comparison_equity_curves.csv")
print(pd.DataFrame(summaries).to_string(index=False))
