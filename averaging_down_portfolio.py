import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import borsapy as bp

# 2026 BIST100 portfolio test. Zero commissions, zero dividends.
START, END = "2026-01-01", "2026-12-25"  # end is exclusive; includes Dec 24
INITIAL_CAPITAL = 100000.0
MONTHLY_CONTRIBUTION = 50000.0
MAX_POSITIONS = 2
STOP_LEVELS = [0.10, 0.15, 0.20]
ATR_MULT = 3.0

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

RSI, VMA = {}, {}
for s in symbols:
    delta=C[s].diff()
    gain=wilder(delta.clip(lower=0),14)
    loss=wilder(-delta.clip(upper=0),14)
    rs=gain/loss.replace(0,np.nan)
    r=100-100/(1+rs)
    r=r.mask((loss==0)&(gain>0),100).mask((gain==0)&(loss>0),0)
    RSI[s]=r
    VMA[s]=V[s].rolling(20,min_periods=20).mean()
RSI=pd.DataFrame(RSI,index=dates); VMA=pd.DataFrame(VMA,index=dates)
# Wilder ATR(14), calculated using only data available through each session.
TR = pd.DataFrame(index=dates, columns=symbols, dtype=float)
for s in symbols:
    prev_close = C[s].shift(1)
    TR[s] = pd.concat([(H[s]-L[s]).abs(), (H[s]-prev_close).abs(), (L[s]-prev_close).abs()], axis=1).max(axis=1)
ATR = TR.apply(lambda col: wilder(col, 14))

TURNOVER=(C*V).rolling(20,min_periods=20).mean()

# Entry: RSI14 crosses up through 30, signal candle green, volume above 20-day average.
SIGNAL=((RSI.shift(1)<30)&(RSI>=30)&(C>=O)&(V>VMA)).fillna(False)

def simulate_no_loss(monthly_add, label):
    cash=INITIAL_CAPITAL
    positions={}
    pending=[]
    nav_rows=[]
    trades=[]
    contribution_total=INITIAL_CAPITAL
    last_month=None
    max_positions_seen=0

    for i,date in enumerate(dates):
        month=(date.year,date.month)
        if monthly_add and month!=last_month and date>=pd.Timestamp("2026-02-01"):
            cash+=MONTHLY_CONTRIBUTION
            contribution_total+=MONTHLY_CONTRIBUTION
        last_month=month

        # Highest-liquidity signals are funded first. Each new position uses
        # half of currently available cash; there is deliberately no position cap.
        todays=sorted(pending,key=lambda x:(-x["turnover"],x["symbol"]))
        pending=[]
        for item in todays:
            sym=item["symbol"]
            if sym in [p["symbol"] for p in positions.values()] or sym not in frames:
                continue
            px=O.at[date,sym]
            if not np.isfinite(px) or px<=0 or cash<=0:
                continue
            budget=cash*0.50
            qty=float(np.floor(budget/px))
            spend=qty*px
            if qty<1 or spend>cash+1e-8:
                continue
            cash-=spend
            positions[len(positions) if not positions else max(positions)+1]={
                "symbol":sym,"entry":px,"qty":qty,"invested":spend,
                "entry_i":i,"entry_atr":item["atr"],"highwater":px,
                "underwater":False,"recovery_since_i":-1
            }

        # No loss is realized: underwater positions wait for their entry price.
        # ATR(14)x3 is retained only as a profit-protection exit once its level
        # has risen to/above entry. It can never intentionally close below entry.
        for slot in list(positions):
            p=positions[slot]
            sym=p["symbol"]
            op,hi,lo,cl=[x.at[date,sym] for x in [O,H,L,C]]
            if not all(np.isfinite(x) for x in [op,hi,lo,cl]):
                continue

            exit_fill=None
            reason=None
            recovery_hit=(p["underwater"] and i>p["recovery_since_i"] and hi>=p["entry"])
            if recovery_hit:
                exit_fill=op if op>=p["entry"] else p["entry"]
                reason="ENTRY_PRICE_RECOVERY_NO_LOSS"
            else:
                if cl<p["entry"] and not p["underwater"]:
                    p["underwater"]=True
                    p["recovery_since_i"]=i

                p["highwater"]=max(p["highwater"],hi)
                profit_trail=p["highwater"]-ATR_MULT*p["entry_atr"]
                if (not p["underwater"] and profit_trail>=p["entry"]
                        and lo<=profit_trail and op>=p["entry"]):
                    exit_fill=op if op<profit_trail else profit_trail
                    reason="ATR3_PROFIT_ONLY"

            if exit_fill is not None:
                proceeds=p["qty"]*exit_fill
                cash+=proceeds
                trades.append({"scenario":label,"symbol":sym,
                    "entry_date":str(dates[p["entry_i"]].date()),"exit_date":str(date.date()),
                    "initial_entry":p["entry"],"avg_cost":p["entry"],"exit_price":exit_fill,
                    "added":False,"add_fill":np.nan,"return_pct":(exit_fill/p["entry"]-1)*100,
                    "exit_reason":reason,"status":"closed","invested":p["invested"]})
                del positions[slot]

        max_positions_seen=max(max_positions_seen,len(positions))
        if i<len(dates)-1:
            active=active_symbols(date)
            for sym in active:
                if sym in symbols and bool(SIGNAL.at[date,sym]) and sym not in [p["symbol"] for p in positions.values()]:
                    tv=TURNOVER.at[date,sym]
                    av=ATR.at[date,sym]
                    if np.isfinite(tv) and np.isfinite(av) and av>0:
                        pending.append({"symbol":sym,"turnover":float(tv),"atr":float(av)})

        equity=cash
        for p in positions.values():
            mark=C.at[date,p["symbol"]]
            if np.isfinite(mark):
                equity+=p["qty"]*mark
        nav_rows.append({"date":date,"equity":equity,"cash":cash,
                         "open_positions":len(positions),
                         "contributed_capital":contribution_total})

    final_date=dates[-1]
    for p in positions.values():
        mark=C.at[final_date,p["symbol"]]
        unrealized=(mark/p["entry"]-1)*100 if np.isfinite(mark) else np.nan
        trades.append({"scenario":label,"symbol":p["symbol"],
            "entry_date":str(dates[p["entry_i"]].date()),"exit_date":str(final_date.date()),
            "initial_entry":p["entry"],"avg_cost":p["entry"],"exit_price":mark,
            "added":False,"add_fill":np.nan,"return_pct":unrealized,
            "exit_reason":"OPEN_AT_TEST_END_UNREALIZED","status":"open_marked",
            "invested":p["invested"],"underwater":p["underwater"]})

    curve=pd.DataFrame(nav_rows).set_index("date")
    final_equity=float(curve.equity.iloc[-1])
    profit=final_equity-contribution_total
    external_flow=curve["contributed_capital"].diff().fillna(0.0)
    prev_equity=curve["equity"].shift(1)
    daily_twr=((curve["equity"]-prev_equity-external_flow)/prev_equity).replace([np.inf,-np.inf],np.nan).fillna(0.0)
    twr_index=(1.0+daily_twr).cumprod()
    twr_drawdown=twr_index/twr_index.cummax()-1.0
    raw_drawdown=curve["equity"]/curve["equity"].cummax()-1.0
    open_values=[]
    for p in positions.values():
        mark=C.at[final_date,p["symbol"]]
        if np.isfinite(mark):
            open_values.append(p["qty"]*mark)
    summary={"scenario":label,"universe_symbols_downloaded":len(frames),
        "missing_symbols":";".join(missing_symbols),"starting_capital":INITIAL_CAPITAL,
        "monthly_contribution":MONTHLY_CONTRIBUTION if monthly_add else 0,
        "total_contributed":contribution_total,"final_equity":final_equity,
        "net_profit_tl":profit,
        "return_on_total_contributions_pct":profit/contribution_total*100,
        "time_weighted_return_pct":float((twr_index.iloc[-1]-1)*100),
        "max_drawdown_pct":float(twr_drawdown.min()*100),
        "max_raw_equity_drawdown_pct":float(raw_drawdown.min()*100),
        "max_open_positions":max_positions_seen,
        "open_at_end":len(positions),
        "open_position_market_value":float(sum(open_values)),
        "ending_cash":float(curve.cash.iloc[-1]),
        "closed_trades":sum(x["status"]=="closed" for x in trades),
        "underwater_open_at_end":sum(bool(p["underwater"]) for p in positions.values()),
        "averaging_down":False,
        "stop_loss":False,
        "position_sizing":"50% of available cash per new signal; unlimited positions; cash-only",
        "membership_note":"Q1-Q4 periodic BIST100 constituent changes applied from Borsa Istanbul announcements; non-periodic constituent changes not separately included."}
    return summary,trades,curve

summaries=[]; all_trades=[]; curves=[]
label="MONTHLY_PLUS_50K_NO_LOSS_EXIT"
summary,trades,curve=simulate_no_loss(True,label)
summaries.append(summary)
all_trades.extend(trades)
curve["scenario"]=label
curves.append(curve)
print("RESULT",summary,flush=True)

pd.DataFrame(summaries).to_csv("bist100_2026_summary.csv",index=False)
pd.DataFrame(all_trades).to_csv("bist100_2026_trades.csv",index=False)
pd.concat(curves).to_csv("bist100_2026_equity_curves.csv")
print(pd.DataFrame(summaries).to_string(index=False))
