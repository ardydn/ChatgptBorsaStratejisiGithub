import os, io, json, zipfile, unicodedata
import requests
import pandas as pd
import borsapy as bp
from playwright.sync_api import sync_playwright

REPO = os.environ["GITHUB_REPOSITORY"]
TOKEN = os.environ["GITHUB_TOKEN"]
SOURCE_ARTIFACT_ID = 17738275236
OUT = "kap_crash_study_output"
os.makedirs(OUT, exist_ok=True)

def load_trades():
    url = f"https://api.github.com/repos/{REPO}/actions/artifacts/{SOURCE_ARTIFACT_ID}/zip"
    r = requests.get(url, headers={"Authorization": f"Bearer {TOKEN}",
        "Accept": "application/vnd.github+json"}, timeout=(10, 45))
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        name = next(n for n in z.namelist() if n.endswith("bist100_2026_trades.csv"))
        return pd.read_csv(z.open(name))

trades = load_trades()
trades["entry_date"] = pd.to_datetime(trades["entry_date"], errors="coerce")
trades["exit_date"] = pd.to_datetime(trades["exit_date"], errors="coerce")
trades["return_pct"] = pd.to_numeric(trades["return_pct"], errors="coerce")
# Focus only on material losses; cap the research set to the 15 worst distinct tickers.
worst = trades[(trades.return_pct <= -20) & trades.entry_date.notna()].sort_values("return_pct")
worst = worst.drop_duplicates("symbol").head(15).copy()
if worst.empty:
    raise RuntimeError("No trade with return <= -20% was found in the source artifact.")
print(f"Selected {len(worst)} tickers with losses <= -20%.", flush=True)

price_rows = []
for i, tr in enumerate(worst.itertuples(), 1):
    ticker = str(tr.symbol).upper()
    start = (tr.entry_date - pd.Timedelta(days=35)).strftime("%Y-%m-%d")
    end = (tr.exit_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d") if pd.notna(tr.exit_date) else "2026-12-25"
    try:
        df = bp.Ticker(ticker).history(start=start, end=end, interval="1d", actions=True)
        if df is None or df.empty:
            raise ValueError("empty OHLC history")
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_localize(None)
        df.columns = [str(c).strip().lower() for c in df.columns]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        seg = df.loc[(df.index >= tr.entry_date) & (df.index <= tr.exit_date)]
        if seg.empty:
            raise ValueError("no OHLC bars during trade")
        low_date = seg["low"].astype(float).idxmin()
        low_price = float(seg.loc[low_date, "low"])
        price_rows.append({"symbol":ticker,"entry_date":tr.entry_date.date().isoformat(),
            "worst_low_date":low_date.date().isoformat(),"exit_date":tr.exit_date.date().isoformat(),
            "trade_return_pct":float(tr.return_pct),"entry_price":float(tr.initial_entry),
            "worst_low":low_price,"mae_low_pct":(low_price/float(tr.initial_entry)-1)*100,
            "price_data_ok":True})
    except Exception as e:
        price_rows.append({"symbol":ticker,"entry_date":tr.entry_date.date().isoformat(),
            "exit_date":tr.exit_date.date().isoformat(),"trade_return_pct":float(tr.return_pct),
            "price_data_ok":False,"price_error":str(e)[:250]})
    print(f"OHLC {i}/{len(worst)} {ticker}", flush=True)

prices = pd.DataFrame(price_rows)
prices.to_csv(f"{OUT}/worst_loss_price_analysis.csv", index=False)

def norm(value):
    value = unicodedata.normalize("NFKD", str(value or "").casefold())
    return "".join(c for c in value if not unicodedata.combining(c))

KEYS = {
 "FINANCIAL_DISTRESS":["konkordato","iflas","temerrut","odeme guclugu","borc yapilandirma","kayyum","tasfiye","olumsuz gorus","surekli faaliyet"],
 "OPERATIONS_LEGAL":["uretim durdur","faaliyet durdur","tesis yangin","yangin","ruhsat iptal","sozlesme feshi","dava","sorusturma","idari para cezasi","lisans iptal","maden kazasi"],
 "CAPITAL_CORPORATE_ACTION":["bedelli","bedelsiz","ruchan","sermaye artirimi","sermaye azaltimi","temettu","kar payi","ortak satis","pay satis","bolunme","birlesme"],
 "FINANCIAL_REPORT":["finansal rapor","finansal tablo","bilanco","faaliyet raporu","net donem kari","nakit akis"],
 "BUSINESS_EVENT":["sozlesme","ihale","yatirim","kapasite","siparis","tesvik","proje","iptal"],
}
def classify(text):
    t = norm(text)
    return {k:[w for w in words if norm(w) in t] for k,words in KEYS.items() if any(norm(w) in t for w in words)}

disclosures, statuses = [], []
KAP_URL = "https://www.kap.org.tr/tr/api/disclosure/list/main"
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
    page = browser.new_page(locale="tr-TR")
    page.goto("https://www.kap.org.tr/tr", wait_until="domcontentloaded", timeout=30000)
    for i, row in enumerate(prices.itertuples(), 1):
        ticker = row.symbol
        if not row.price_data_ok:
            statuses.append({"symbol":ticker,"ok":False,"error":"Skipped: OHLC date range unavailable"})
            continue
        start_dt = (pd.to_datetime(row.entry_date) - pd.Timedelta(days=35)).strftime("%d.%m.%Y")
        end_dt = (pd.to_datetime(row.worst_low_date) + pd.Timedelta(days=1)).strftime("%d.%m.%Y")
        body = {"fromDate":start_dt,"toDate":end_dt,"memberTypes":["IGS","DDK"],"stockCodes":ticker}
        try:
            result = page.evaluate("""async ({url, body}) => {
              const response = await fetch(url, {method:'POST', credentials:'include',
                headers:{'Content-Type':'application/json','Accept':'application/json'},
                body:JSON.stringify(body), signal:AbortSignal.timeout(15000)});
              return {status:response.status, text:(await response.text()).slice(0,5000000)};
            }""", {"url":KAP_URL,"body":body}, timeout=20000)
            if result["status"] != 200:
                raise RuntimeError("KAP HTTP " + str(result["status"]))
            payload = json.loads(result["text"])
            if not isinstance(payload, list):
                raise RuntimeError("Unexpected KAP response type")
            for item in payload:
                if not isinstance(item, dict): continue
                basic = item.get("disclosureBasic") or {}
                detail = item.get("disclosureDetail") or {}
                merged = dict(basic)
                for k,v in detail.items():
                    merged.setdefault(k,v)
                title = str(merged.get("title") or merged.get("disclosureTitle") or merged.get("subject") or "")
                summary = str(merged.get("summary") or merged.get("disclosureSummary") or "")
                pub = merged.get("publishDate") or merged.get("publish_date") or ""
                pubdt = pd.to_datetime(pub, dayfirst=True, errors="coerce")
                did = merged.get("disclosureIndex") or merged.get("disclosureId") or ""
                cats = classify(title + " " + summary)
                disclosures.append({"symbol":ticker,"publish_raw":pub,"publish_date":pubdt,
                    "disclosure_id":str(did),"title":title,"summary":summary,
                    "categories":";".join(cats.keys()),
                    "matched_terms":";".join(w for vals in cats.values() for w in vals),
                    "kap_url":f"https://www.kap.org.tr/tr/Bildirim/{did}" if did else ""})
            statuses.append({"symbol":ticker,"ok":True,"rows":len(payload),"from":start_dt,"to":end_dt})
            print(f"KAP {i}/{len(prices)} {ticker}: {len(payload)} disclosures", flush=True)
        except Exception as e:
            statuses.append({"symbol":ticker,"ok":False,"error":str(e)[:300],"from":start_dt,"to":end_dt})
            print(f"KAP {i}/{len(prices)} {ticker}: FAILED {str(e)[:150]}", flush=True)
    browser.close()

events = pd.DataFrame(disclosures)
status_df = pd.DataFrame(statuses)
events.to_csv(f"{OUT}/kap_disclosures.csv", index=False)
status_df.to_csv(f"{OUT}/kap_fetch_status.csv", index=False)

matches = []
if not events.empty:
    events["publish_date"] = pd.to_datetime(events["publish_date"], errors="coerce")
    for row in prices[prices.price_data_ok].itertuples():
        ev = events[(events.symbol == row.symbol) & events.publish_date.notna()]
        entry = pd.to_datetime(row.entry_date)
        worst_low = pd.to_datetime(row.worst_low_date)
        ev = ev[(ev.publish_date.dt.normalize() >= (entry - pd.Timedelta(days=35)).normalize()) &
                (ev.publish_date.dt.normalize() <= worst_low.normalize())]
        for e in ev.itertuples():
            matches.append({"symbol":row.symbol,"entry_date":row.entry_date,
                "worst_low_date":row.worst_low_date,"trade_return_pct":row.trade_return_pct,
                "mae_low_pct":row.mae_low_pct,"event_date":e.publish_date,
                "event_before_entry":e.publish_date.normalize() <= entry.normalize(),
                "event_before_worst_low":e.publish_date.normalize() < worst_low.normalize(),
                "categories":e.categories,"matched_terms":e.matched_terms,
                "title":e.title,"summary":e.summary,"kap_url":e.kap_url})
match_df = pd.DataFrame(matches)
match_df.to_csv(f"{OUT}/loss_kap_event_matches.csv", index=False)

summary = {
 "source_artifact_id":SOURCE_ARTIFACT_ID,
 "loss_threshold_pct":-20,
 "selected_tickers":prices.symbol.tolist(),
 "selected_count":int(len(prices)),
 "ohlc_success":int(prices.price_data_ok.sum()),
 "kap_success":int(status_df.ok.sum()) if len(status_df) else 0,
 "kap_failed":int((~status_df.ok).sum()) if len(status_df) else 0,
 "disclosure_count":int(len(events)),
 "matched_disclosure_count":int(len(match_df)),
 "classification_warning":"Keyword matches are leads for manual verification, not proof of causation. Disclosures after the worst-low date are excluded. Corporate actions and adjusted/unadjusted price effects require separate validation."
}
with open(f"{OUT}/summary.json","w",encoding="utf-8") as f:
    json.dump(summary,f,ensure_ascii=False,indent=2,default=str)
print("SUMMARY",json.dumps(summary,ensure_ascii=False,default=str),flush=True)
