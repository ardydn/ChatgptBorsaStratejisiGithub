import os, io, json, time, zipfile, unicodedata, re
from datetime import datetime
import requests
import pandas as pd
import numpy as np
import borsapy as bp
from playwright.sync_api import sync_playwright

REPO=os.environ["GITHUB_REPOSITORY"]
TOKEN=os.environ["GITHUB_TOKEN"]
ARTIFACT_ID=17734237038
RUN_ID=51502877343
OUT="kap_event_study_output"
os.makedirs(OUT,exist_ok=True)

def download_trade_artifact():
    url=f"https://api.github.com/repos/{REPO}/actions/artifacts/{ARTIFACT_ID}/zip"
    r=requests.get(url,headers={"Authorization":f"Bearer {TOKEN}","Accept":"application/vnd.github+json"},timeout=120)
    r.raise_for_status()
    z=zipfile.ZipFile(io.BytesIO(r.content))
    name=next(n for n in z.namelist() if n.endswith("bist100_2026_trades.csv"))
    return pd.read_csv(z.open(name))

trades=download_trade_artifact()
trades["entry_date"]=pd.to_datetime(trades["entry_date"])
trades["exit_date"]=pd.to_datetime(trades["exit_date"])
symbols=sorted(trades["symbol"].dropna().unique().tolist())
print(f"Loaded {len(trades)} trade records, {len(symbols)} tickers from run {RUN_ID}",flush=True)

# Fetch the public KAP disclosure list through a same-origin browser request.
KAP_URL="https://www.kap.org.tr/tr/api/disclosure/list/main"
KAP_HOME="https://www.kap.org.tr/tr"
all_disclosures=[]
fetch_status=[]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=["--no-sandbox"])
    page=browser.new_page(locale="tr-TR")
    page.goto(KAP_HOME,wait_until="domcontentloaded",timeout=90000)
    page.wait_for_timeout(6000)
    for idx,ticker in enumerate(symbols,1):
        body={"fromDate":"01.01.2026","toDate":"24.12.2026","memberTypes":["IGS","DDK"],"stockCodes":ticker}
        result=None
        error=""
        for attempt in range(3):
            try:
                result=page.evaluate("""async ({url,body}) => {
                  const r=await fetch(url,{method:'POST',credentials:'include',
                    headers:{'Content-Type':'application/json','Accept':'application/json'},
                    body:JSON.stringify(body),signal:AbortSignal.timeout(30000)});
                  const txt=await r.text();
                  return {status:r.status,text:txt};
                }""",{"url":KAP_URL,"body":body})
                if result["status"]==200:
                    payload=json.loads(result["text"])
                    if isinstance(payload,list):
                        for item in payload:
                            if not isinstance(item,dict): continue
                            basic=item.get("disclosureBasic") or {}
                            detail=item.get("disclosureDetail") or {}
                            row={**basic}
                            for k,v in detail.items():
                                if k not in row: row[k]=v
                            row["_requested_ticker"]=ticker
                            all_disclosures.append(row)
                        break
                    error=f"Unexpected JSON type: {type(payload).__name__}"
                else:
                    error=f"HTTP {result['status']}: {result['text'][:180]}"
            except Exception as e:
                error=str(e)[:300]
            page.wait_for_timeout(3500*(attempt+1))
        ok=(result is not None and result.get("status")==200 and not error)
        fetch_status.append({"ticker":ticker,"ok":ok,"error":error,"rows":0 if not ok else len(payload)})
        print(f"KAP {idx}/{len(symbols)} {ticker}: {'OK '+str(len(payload)) if ok else 'FAILED '+error}",flush=True)
        page.wait_for_timeout(1800)
    browser.close()

raw=pd.DataFrame(all_disclosures)
if not raw.empty:
    raw=raw.drop_duplicates(subset=[c for c in ["disclosureIndex","disclosureId","_requested_ticker"] if c in raw.columns])
    raw.to_csv(f"{OUT}/kap_disclosures_raw.csv",index=False)
pd.DataFrame(fetch_status).to_csv(f"{OUT}/kap_fetch_status.csv",index=False)

def norm(x):
    x=str(x or "").casefold()
    x=unicodedata.normalize("NFKD",x)
    return "".join(ch for ch in x if not unicodedata.combining(ch))
KEYS={
"CRITICAL_FINANCIAL":["konkordato","iflas","temerrut","odeme guclugu","borc yapilandirma","kayyum","tasfiye","faaliyet izninin iptali","olumsuz gorus","sartli gorus","surekli faaliyet"],
"OPERATIONAL_LEGAL":["uretim durdur","faaliyet durdur","tesis yangin","yangin","ruhsat iptal","sozlesme feshi","sozlesmenin feshi","dava","sorusturma","idari para cezasi","lisans iptal","maden kazasi"],
"CAPITAL_ACTION":["bedelli","bedelsiz","ruchan","sermaye artirimi","sermaye azaltimi","kar payi","kar payi dagitim","temettu","ortak satis","pay satis"],
"FINANCIAL_REPORT":["finansal rapor","finansal tablo","bilanco","faaliyet raporu","kar veya zarar","net donem kari"],
"BUSINESS_DEVELOPMENT":["yeni is iliskisi","sozlesme","ihale","yatirim","kapasite artisi","siparis","tesvik","proje"],
"CORPORATE_GOVERNANCE":["genel kurul","yonetim kurulu","denetci degisikligi","ortaklik yapisi","birlesme","bolunme","devralma"]
}
def classify(text):
    t=norm(text)
    hits=[]
    for cat,words in KEYS.items():
        found=[w for w in words if norm(w) in t]
        if found: hits.append((cat,";".join(found)))
    return hits

# Download daily bars for trade symbols to locate maximum adverse excursion.
price_rows=[]
for i,ticker in enumerate(symbols,1):
    try:
        df=bp.Ticker(ticker).history(start="2025-12-01",end="2026-12-25",interval="1d",actions=False)
        if df is None or df.empty: raise ValueError("empty history")
        df=df.copy(); df.index=pd.to_datetime(df.index)
        if getattr(df.index,"tz",None) is not None: df.index=df.index.tz_localize(None)
        df.columns=[str(c).strip().lower() for c in df.columns]
        if not {"low","close"}.issubset(df.columns): raise ValueError("missing low/close")
        df=df[~df.index.duplicated(keep="last")].sort_index()
        for ix,tr in trades[trades.symbol==ticker].iterrows():
            segment=df.loc[(df.index>=tr.entry_date)&(df.index<=tr.exit_date)]
            if segment.empty:
                price_rows.append({"trade_row":ix,"symbol":ticker,"price_data_ok":False})
                continue
            low=segment["low"].astype(float).idxmin()
            min_low=float(segment.loc[low,"low"])
            min_close=float(segment["close"].astype(float).min())
            price_rows.append({"trade_row":ix,"symbol":ticker,"price_data_ok":True,
                "min_low":min_low,"min_low_date":low.date().isoformat(),
                "mae_low_pct":(min_low/float(tr.initial_entry)-1)*100,
                "min_close":min_close,
                "mae_close_pct":(min_close/float(tr.initial_entry)-1)*100})
    except Exception as e:
        for ix,tr in trades[trades.symbol==ticker].iterrows():
            price_rows.append({"trade_row":ix,"symbol":ticker,"price_data_ok":False,"price_error":str(e)[:200]})
    print(f"Prices {i}/{len(symbols)} {ticker}",flush=True)
price_df=pd.DataFrame(price_rows)
price_df.to_csv(f"{OUT}/trade_drawdown_metrics.csv",index=False)

# Normalize KAP fields to a stable schema.
events=[]
if not raw.empty:
    for _,r in raw.iterrows():
        ticker=str(r.get("stockCode") or r.get("stockCodes") or r.get("_requested_ticker") or "").strip().upper()
        if ticker not in symbols: ticker=str(r.get("_requested_ticker") or "").upper()
        title=str(r.get("title") or r.get("disclosureTitle") or r.get("subject") or "")
        summary=str(r.get("summary") or r.get("disclosureSummary") or "")
        pub=str(r.get("publishDate") or r.get("publish_date") or "")
        try:
            pubdt=pd.to_datetime(pub,dayfirst=True,errors="coerce")
        except Exception: pubdt=pd.NaT
        idx=r.get("disclosureIndex") or r.get("disclosureId") or ""
        cats=classify(title+" "+summary)
        events.append({"ticker":ticker,"publish_raw":pub,"publish_dt":pubdt,
            "disclosure_id":str(idx),"title":title,"summary":summary,
            "categories":";".join(x[0] for x in cats),
            "matched_keywords":";".join(x[1] for x in cats),
            "kap_url":f"https://www.kap.org.tr/tr/Bildirim/{idx}" if idx else ""})
events_df=pd.DataFrame(events)
if not events_df.empty:
    events_df.to_csv(f"{OUT}/kap_disclosures_classified.csv",index=False)

matches=[]
for ix,tr in trades.iterrows():
    ticker=tr.symbol
    start=tr.entry_date-pd.Timedelta(days=30)
    end=tr.exit_date
    if events_df.empty: continue
    ev=events_df[(events_df.ticker==ticker)&events_df.publish_dt.notna()&
                 (events_df.publish_dt.dt.normalize()>=start.normalize())&
                 (events_df.publish_dt.dt.normalize()<=end.normalize())]
    pr=price_df[price_df.trade_row==ix]
    low_date=pd.to_datetime(pr.iloc[0].get("min_low_date"),errors="coerce") if len(pr) else pd.NaT
    entry_cutoff=tr.entry_date+pd.Timedelta(hours=9,minutes=59)
    for _,e in ev.iterrows():
        matches.append({"trade_row":ix,"ticker":ticker,"entry_date":tr.entry_date.date().isoformat(),
            "exit_date":tr.exit_date.date().isoformat(),"trade_status":tr.status,
            "trade_return_pct":tr.return_pct,"event_date":e.publish_dt.isoformat() if pd.notna(e.publish_dt) else "",
            "event_before_entry":bool(e.publish_dt<=entry_cutoff),
            "event_strictly_before_worst_low":bool(pd.notna(low_date) and e.publish_dt.normalize()<low_date.normalize()),
            "event_categories":e.categories,"matched_keywords":e.matched_keywords,
            "title":e.title,"summary":e.summary,"kap_url":e.kap_url})
matches_df=pd.DataFrame(matches)
matches_df.to_csv(f"{OUT}/trade_kap_event_matches.csv",index=False)

merged=trades.reset_index(names="trade_row").merge(price_df,on=["trade_row","symbol"],how="left")
merged.to_csv(f"{OUT}/trades_with_drawdowns.csv",index=False)
status_df=pd.DataFrame(fetch_status)
summary={
 "source_run_id":RUN_ID,"source_artifact_id":ARTIFACT_ID,
 "trade_records":int(len(trades)),"unique_tickers":int(len(symbols)),
 "kap_tickers_success":int(status_df.ok.sum()) if len(status_df) else 0,
 "kap_tickers_failed":int((~status_df.ok).sum()) if len(status_df) else len(symbols),
 "raw_kap_rows":int(len(raw)),
 "classified_kap_rows":int(len(events_df)),
 "trade_event_matches":int(len(matches_df)),
 "trades_with_any_kap_event":int(matches_df.trade_row.nunique()) if len(matches_df) else 0,
 "price_rows_ok":int(price_df.price_data_ok.sum()) if len(price_df) else 0,
 "price_rows_total":int(len(price_df)),
 "classification_note":"Keyword-based triage only; not a sentiment verdict. All matched disclosures require reading full KAP text before a trade rule is inferred.",
 "price_note":"OHLC uses the same actions=False convention as the source portfolio test; corporate-action price discontinuities may distort raw MAE and must be checked against KAP corporate-action disclosures.",
}
with open(f"{OUT}/summary.json","w",encoding="utf-8") as f: json.dump(summary,f,ensure_ascii=False,indent=2)
print("SUMMARY",json.dumps(summary,ensure_ascii=False),flush=True)

# Trigger run with corrected workflow expressions.
