import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# 2026 BIST100 portfolio test. Zero commissions, zero dividends.
START, END = "2026-01-01", "2026-12-25"  # end is exclusive; includes Dec 24
INITIAL_CAPITAL = 100000.0
MONTHLY_CONTRIBUTION = 50000.0
ADD_CASH = 50000.0
MAX_POSITIONS = 2
ATR_LEN, ATR_MULT, HARD_STOP = 14, 3.0, 0.10

# BIST100 constituents for 2026 Q4 (Oct-Dec 2026).
Q4 = """AEFES AGHOL AHGAZ AKBNK AKCNS AKFYE AKSA AKSEN ALARK ALBRK ALTNY ANHYT ANSGR ARCLK ASELS ASTOR AYGAZ BERA BIMAS BINHO BRSAN BRYAT BTCIM CANTE CCOLA CIMSA CVKMD CWENE DOAS DOHOL ECILC ECZYT EGEEN EGGUB EKGYO ENERY ENJSA ENKAI ENTRA EREGL EUREN FENER FROTO GARAN GLRMK GLYHO GRSEL GUBRF GWIND HALKB HEKTS ISCTR ISDMR ISMEN KARSN KATMR KCAER KCHOL KORDS KRDMD LMKDC MAVI MGROS MPARK OBAMS ODAS OTKAR OYAKC PAHOL PETKM PGSUS RGYAS RYSAS SAHOL SASA SISE SNGYO SOKM TABGD TAVHL TCELL TCKRC THYAO TKFEN TOASO TRALT TRENJ TRGYO TRMET TSKB TTKOM TTRAK TUKAS TUPRS TURSG ULKER VAKBN VESTL YKBNK ZOREN""".split()

# Reported Oct 1 2026 change: 27 additions and 27 removals.
Q4_ADDED = """AGHOL AHGAZ AKCNS AKFYE ALBRK ANHYT AYGAZ BINHO ECZYT EGEEN EGGUB ENTRA GLYHO GWIND ISDMR KARSN KATMR KCAER KORDS LMKDC RGYAS RYSAS SNGYO TABGD TCKRC TRGYO TTRAK""".split()
Q4_REMOVED = """BALSU BSOKE DAPGM DSTKF EFOR ESEN EUPWR GENIL GESAN GRTHO GSRAY IEYHO IZENR KLRHO KTLEV KUYAS MAGEN MIATK ODINE PASEU PATEK PSGYO QUAGR RALYH REEDR SARKY SKBNK""".split()

Q4 = set(Q4)

# Official BIST100 quarterly changes. Reconstruct each quarter backwards from Q4.
Q3_ADDED = {"ESEN","IEYHO","ODINE"}
Q3_REMOVED = {"AGHOL","TABGD","TUREX"}
Q2_ADDED = {"CVKMD","EUREN","PAHOL","PSGYO","SARKY"}
Q2_REMOVED = {"EGEEN","KCAER","TSPOR","TTRAK","YEOTK"}
Q1_ADDED = {"IZENR","KLRHO","QUAGR"}
Q1_REMOVED = {"BINHO","CLEBI","IEYHO"}
Q3 = (Q4 - set(Q4_ADDED)) | set(Q4_REMOVED)
Q2 = (Q3 - Q3_ADDED) | Q3_REMOVED
Q1 = (Q2 - Q2_ADDED) | Q2_REMOVED
UNIVERSE = sorted(Q1 | Q2 | Q3 | Q4)

def active_symbols(date):
    if date < pd.Timestamp("2026-04-01"):
        return Q1
    if date < pd.Timestamp("2026-07-01"):
        return Q2
    if date < pd.Timestamp("2026-10-01"):
        return Q3
    return Q4

frames = {}
for symbol in UNIVERSE:
    print("Downloading", symbol, flush=True)
    df = bp.Ticker(symbol).history(start="2025-01-01", end=END, interval="1d", actions=False)
    if df is None or df.empty:
        print("NO_DATA", symbol, flush=True)
        continue
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not all(c in df.columns for c in ["open","high","low","close","volume"]):
        print("MISSING_COLUMNS", symbol, flush=True)
        continue
    frames[symbol] = df

missing_symbols = sorted(set(UNIVERSE) - set(frames))
print("MISSING_SYMBOLS", missing_symbols, flush=True)
if len(frames) < 90:
    raise RuntimeError(f"Only {len(frames)} symbols downloaded; refusing incomplete universe.")

dates = sorted(set().union(*[set(df.index) for df in frames.values()]))
dates = pd.DatetimeIndex([d for d in dates if pd.Timestamp(START) <= d <= pd.Timestamp(END)])
symbols = sorted(frames)
O = pd.DataFrame({s:pd.to_numeric(frames[s]["open"].reindex(dates),errors="coerce") for s in symbols},index=dates)
H = pd.DataFrame({s:pd.to_numeric(frames[s]["high"].reindex(dates),errors="coerce") for s in symbols},index=dates)
L = pd.DataFrame({s:pd.to_numeric(frames[s]["low"].reindex(dates),errors="coerce") for s in symbols},index=dates)
C = pd.DataFrame({s:pd.to_numeric(frames[s]["close"].reindex(dates),errors="coerce") for s in symbols},index=dates)
V = pd.DataFrame({s:pd.to_numeric(frames[s]["volume"].reindex(dates),errors="coerce") for s in symbols},index=dates)

def wilder(x,n):
    return x.ewm(alpha=1/n,min_periods=n,adjust=False).mean()

RSI, ATR, VMA = {}, {}, {}
for s in symbols:
    delta=C[s].diff()
    gain=wilder(delta.clip(lower=0),14)
    loss=wilder(-delta.clip(upper=0),14)
    rs=gain/loss.replace(0,np.nan)
    r=100-100/(1+rs)
    r=r.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    RSI[s]=r
    tr=pd.concat([H[s]-L[s],(H[s]-C[s].shift()).abs(),(L[s]-C[s].shift()).abs()],axis=1).max(axis=1)
    ATR[s]=wilder(tr,ATR_LEN)
    VMA[s]=V[s].rolling(20,min_periods=20).mean()
RSI=pd.DataFrame(RSI,index=dates); ATR=pd.DataFrame(ATR,index=dates); VMA=pd.DataFrame(VMA,index=dates)
TURNOVER=(C*V).rolling(20,min_periods=20).mean()

# Entry: RSI14 crosses up through 30, signal candle green, volume above 20-day average.
SIGNAL=((RSI.shift(1)<30)&(RSI>=30)&(C>=O)&(V>VMA)).fillna(False)

def simulate(monthly_add, label):
    cash=INITIAL_CAPITAL
    positions={}
    pending=[]
    nav_rows=[]
    trades=[]
    contribution_total=INITIAL_CAPITAL
    last_month=None
    for i,date in enumerate(dates):
        month=(date.year,date.month)
        if monthly_add and month!=last_month and date>=pd.Timestamp("2026-02-01"):
            cash+=MONTHLY_CONTRIBUTION
            contribution_total+=MONTHLY_CONTRIBUTION
        last_month=month

        # Execute previous-session signals at today's open, ranked by trailing 20-session traded value.
        todays=sorted(pending,key=lambda x:(-x["turnover"],x["symbol"]))
        pending=[]
        for item in todays:
            if len(positions)>=MAX_POSITIONS: break
            s=item["symbol"]
            if s in [p["symbol"] for p in positions.values()] or s not in frames: continue
            px=O.at[date,s]
            if not np.isfinite(px) or px<=0: continue
            # Entry sizing = half of current portfolio NAV; never borrow.
            nav=cash
            for held in positions.values():
                mark_open=O.at[date,held["symbol"]]
                if not np.isfinite(mark_open):
                    mark_open=C.at[dates[i-1],held["symbol"]] if i>0 else held["entry"]
                nav+=held["qty"]*mark_open
            budget=nav/2.0
            if cash+1e-8<budget: continue
            qty=float(np.floor(budget/px))
            spend=qty*px
            if qty < 1 or spend > cash+1e-8: continue
            cash-=spend
            slot=next(k for k in range(MAX_POSITIONS) if k not in positions)
            a=item["atr"]
            positions[slot]={"symbol":s,"entry":px,"qty":qty,"invested":spend,
                "entry_i":i,"entry_atr":a,"highwater":px,
                "stop":max(px*(1-HARD_STOP),px-ATR_MULT*a),"added":False,
                "add_pending":False,"add_date_i":-1}
        # Manage positions.
        for slot in list(positions):
            p=positions[slot]; s=p["symbol"]
            op,hi,lo,cl=[x.at[date,s] for x in [O,H,L,C]]
            if not all(np.isfinite(x) for x in [op,hi,lo,cl]): continue
            add_today=False
            # Fixed additional 50,000 TL at -10% from original first fill, only if cash is available.
            trigger=p["entry"]*0.90
            if not p["added"] and i>p["entry_i"] and lo<=trigger and cash>=ADD_CASH and trigger>=p["stop"] and op>=p["stop"]:
                fill=op if op<trigger else trigger
                add_qty=float(np.floor(ADD_CASH/fill))
                add_spend=add_qty*fill
                if add_qty > 0 and add_spend <= cash+1e-8:
                    p["qty"]+=add_qty
                    p["invested"]+=add_spend
                    cash-=add_spend
                    p["added"]=True
                    p["add_fill"]=fill
                    p["add_date_i"]=i
                    add_today=True
            avg=p["invested"]/p["qty"]
            exit_fill=None; reason=None
            if p["added"]:
                if not add_today and i>p["add_date_i"] and hi>=avg:
                    exit_fill=op if op>=avg else avg
                    reason="WEIGHTED_AVERAGE_RECOVERY"
            else:
                recovery_hit = p.get("recovery_needed", False) and i > p.get("recovery_since_i", -1) and hi >= p["entry"]
                if lo<=p["stop"]:
                    exit_fill=op if op<p["stop"] else p["stop"]
                    reason="ATR14_X3_TRAIL_OR_10PCT_HARD_STOP"
                elif recovery_hit:
                    exit_fill=op if op>=p["entry"] else p["entry"]
                    reason="ENTRY_PRICE_RECOVERY"
                else:
                    if cl < p["entry"] and not p.get("recovery_needed", False):
                        p["recovery_needed"]=True
                        p["recovery_since_i"]=i
                    p["highwater"]=max(p["highwater"],hi)
                    p["stop"]=max(p["stop"],p["highwater"]-ATR_MULT*p["entry_atr"])
            if exit_fill is not None:
                proceeds=p["qty"]*exit_fill
                cash+=proceeds
                trades.append({"scenario":label,"symbol":s,"entry_date":str(dates[p["entry_i"]].date()),
                    "exit_date":str(date.date()),"initial_entry":p["entry"],"avg_cost":avg,
                    "exit_price":exit_fill,"added":p["added"],"add_fill":p.get("add_fill",np.nan),
                    "return_pct":(exit_fill/avg-1)*100,"exit_reason":reason,
                    "status":"closed","invested":p["invested"]})
                del positions[slot]
        # Queue today's signals for next session. Use only contemporaneous membership and prior data.
        if i < len(dates)-1:
            active=active_symbols(date)
            for s in active:
                if s in symbols and bool(SIGNAL.at[date,s]) and s not in [p["symbol"] for p in positions.values()]:
                    tv=TURNOVER.at[date,s]
                    av=ATR.at[date,s]
                    if np.isfinite(tv) and np.isfinite(av) and av>0:
                        pending.append({"symbol":s,"turnover":float(tv),"atr":float(av)})
        equity=cash
        for p in positions.values():
            mark=C.at[date,p["symbol"]]
            if np.isfinite(mark): equity+=p["qty"]*mark
        nav_rows.append({"date":date,"equity":equity,"cash":cash,"open_positions":len(positions),
                         "contributed_capital":contribution_total})
    # Mark open positions to final close, no forced liquidation.
    final_date=dates[-1]
    for p in positions.values():
        mark=C.at[final_date,p["symbol"]]
        avg=p["invested"]/p["qty"]
        trades.append({"scenario":label,"symbol":p["symbol"],"entry_date":str(dates[p["entry_i"]].date()),
            "exit_date":str(final_date.date()),"initial_entry":p["entry"],"avg_cost":avg,
            "exit_price":mark,"added":p["added"],"add_fill":p.get("add_fill",np.nan),
            "return_pct":(mark/avg-1)*100,"exit_reason":"OPEN_AT_TEST_END",
            "status":"open_marked","invested":p["invested"]})
    curve=pd.DataFrame(nav_rows).set_index("date")
    final_equity=float(curve.equity.iloc[-1])
    profit=final_equity-contribution_total
    external_flow = curve["contributed_capital"].diff().fillna(0.0)
    prev_equity = curve["equity"].shift(1)
    daily_twr = ((curve["equity"] - prev_equity - external_flow) / prev_equity).replace([np.inf,-np.inf],np.nan).fillna(0.0)
    twr_index = (1.0 + daily_twr).cumprod()
    twr_drawdown = twr_index / twr_index.cummax() - 1.0
    summary={"scenario":label,"universe_symbols_downloaded":len(frames),"missing_symbols":";".join(missing_symbols),
        "starting_capital":INITIAL_CAPITAL,"monthly_contribution":MONTHLY_CONTRIBUTION if monthly_add else 0,
        "total_contributed":contribution_total,"final_equity":final_equity,
        "net_profit_tl":profit,"return_on_total_contributions_pct":profit/contribution_total*100,
        "return_on_initial_capital_pct":(final_equity/INITIAL_CAPITAL-1)*100,
        "max_drawdown_pct":float((curve.equity/curve.equity.cummax()-1).min()*100),
        "time_weighted_return_pct":float((twr_index.iloc[-1]-1.0)*100),
        "max_drawdown_time_weighted_pct":float(twr_drawdown.min()*100),
        "closed_trades":sum(x["status"]=="closed" for x in trades),
        "open_at_end":sum(x["status"]=="open_marked" for x in trades),
        "membership_note":"Q1-Q4 periodic BIST100 constituent changes applied from Borsa Istanbul announcements; non-periodic constituent changes not separately included."}
    return summary,trades,curve

summaries=[]; all_trades=[]; curves=[]
for monthly,label in [(False,"BASE_100K_NO_MONTHLY_ADDS"),(True,"MONTHLY_PLUS_50K")]:
    summary,trades,curve=simulate(monthly,label)
    summaries.append(summary); all_trades.extend(trades)
    curve["scenario"]=label; curves.append(curve)
    print("RESULT",summary,flush=True)

pd.DataFrame(summaries).to_csv("bist100_2026_summary.csv",index=False)
pd.DataFrame(all_trades).to_csv("bist100_2026_trades.csv",index=False)
pd.concat(curves).to_csv("bist100_2026_equity_curves.csv")
print(pd.DataFrame(summaries).to_string(index=False))
