# KAP retrieval now uses adaptive bounded date windows with retries and diagnostics.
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

disclosures, statuses, request_log = [], [], []
KAP_URL = "https://www.kap.org.tr/tr/api/disclosure/list/main"

def fetch_window(page, ticker, start_date, end_date, depth=0):
    """Fetch a bounded KAP interval; retry transient errors and bisect oversized/500 responses."""
    body = {
        "fromDate": start_date.strftime("%d.%m.%Y"),
        "toDate": end_date.strftime("%d.%m.%Y"),
        "memberTypes": ["IGS", "DDK"],
        "stockCodes": ticker,
    }
    last_error = ""
    for attempt in range(2):
        try:
            result = page.evaluate("""async ({url, body}) => {
              const response = await fetch(url, {method:'POST', credentials:'include',
                headers:{'Content-Type':'application/json','Accept':'application/json'},
                body:JSON.stringify(body), signal:AbortSignal.timeout(25000)});
              const text = await response.text();
              return {status:response.status, text:text};
            }""", {"url": KAP_URL, "body": body})
            if result["status"] == 200:
                raw = result["text"]
                if len(raw.encode("utf-8")) > 3500000:
                    last_error = "response too large"
                else:
                    payload = json.loads(raw)
                    if isinstance(payload, list):
                        return payload, ""
                    last_error = "unexpected response type: " + type(payload).__name__
            else:
                last_error = "HTTP " + str(result["status"]) + ": " + result["text"][:180]
        except Exception as e:
            last_error = str(e)[:250]
        page.wait_for_timeout(1200 * (attempt + 1))

    # Large date windows are the likely cause of KAP 500s and oversized payloads.
    # Split down to at most 7 days; never interpret a failed request as zero disclosures.
    if (end_date - start_date).days > 6 and depth < 6:
        midpoint = start_date + pd.Timedelta(days=(end_date - start_date).days // 2)
        left, left_error = fetch_window(page, ticker, start_date, midpoint, depth + 1)
        right, right_error = fetch_window(page, ticker, midpoint + pd.Timedelta(days=1), end_date, depth + 1)
        errors = [x for x in (left_error, right_error) if x]
        return left + right, "; ".join(errors)
    return [], last_error

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
    page = browser.new_page(locale="tr-TR")
    page.goto("https://www.kap.org.tr/tr", wait_until="domcontentloaded", timeout=45000)
    for i, row in enumerate(prices[prices.price_data_ok].itertuples(), 1):
        ticker = row.symbol
        range_start = pd.to_datetime(row.entry_date) - pd.Timedelta(days=35)
        range_end = pd.to_datetime(row.worst_low_date)
        ticker_rows, ticker_errors, chunk_count = [], [], 0
        cursor = range_start
        while cursor <= range_end:
            chunk_end = min(cursor + pd.Timedelta(days=29), range_end)
            payload, error = fetch_window(page, ticker, cursor, chunk_end)
            chunk_count += 1
            if error:
                ticker_errors.append(f"{cursor.date()}..{chunk_end.date()}: {error}")
            for item in payload:
                if not isinstance(item, dict):
                    continue
                basic = item.get("disclosureBasic") or {}
                detail = item.get("disclosureDetail") or {}
                merged = dict(basic)
                for k, v in detail.items():
                    merged.setdefault(k, v)

                # KAP's list endpoint can return market-wide rows even when
                # stockCodes is supplied. Enforce an exact issuer filter locally.
                raw_codes = (basic.get("stockCode") or basic.get("stockCodes") or
                             detail.get("stockCode") or detail.get("stockCodes") or "")
                code_text = str(raw_codes).upper().replace(";", ",").replace("|", ",")
                code_tokens = {x.strip() for x in code_text.replace("/", ",").split(",") if x.strip()}
                if ticker.upper() not in code_tokens:
                    continue

                title = str(merged.get("title") or merged.get("disclosureTitle") or merged.get("subject") or "")
                summary = str(merged.get("summary") or merged.get("disclosureSummary") or "")
                pub = merged.get("publishDate") or merged.get("publish_date") or ""
                pubdt = pd.to_datetime(pub, dayfirst=True, errors="coerce")
                did = merged.get("disclosureIndex") or merged.get("disclosureId") or ""
                cats = classify(title + " " + summary)
                ticker_rows.append({"symbol": ticker, "publish_raw": pub, "publish_date": pubdt,
                    "disclosure_id": str(did), "title": title, "summary": summary,
                    "categories": ";".join(cats.keys()),
                    "matched_terms": ";".join(w for vals in cats.values() for w in vals),
                    "kap_url": f"https://www.kap.org.tr/tr/Bildirim/{did}" if did else ""})
            request_log.append({"symbol": ticker, "from": cursor.date().isoformat(),
                "to": chunk_end.date().isoformat(), "rows": len(payload), "error": error})
            cursor = chunk_end + pd.Timedelta(days=1)
            page.wait_for_timeout(250)
        disclosures.extend(ticker_rows)
        statuses.append({"symbol": ticker, "ok": len(ticker_errors) == 0,
            "rows": len(ticker_rows), "chunks": chunk_count,
            "failed_chunks": len(ticker_errors), "error": " | ".join(ticker_errors)[:1500]})
        print(f"KAP {i}/{int(prices.price_data_ok.sum())} {ticker}: {len(ticker_rows)} disclosures; "
              f"{len(ticker_errors)} failed chunks", flush=True)
    browser.close()


events = pd.DataFrame(disclosures)
status_df = pd.DataFrame(statuses)
events.to_csv(f"{OUT}/kap_disclosures.csv", index=False)
status_df.to_csv(f"{OUT}/kap_fetch_status.csv", index=False)
pd.DataFrame(request_log).to_csv(f"{OUT}/kap_request_log.csv", index=False)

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
 "issuer_filter":"Exact stockCode/stockCodes token match applied client-side",
 "classification_warning":"Keyword matches are leads for manual verification, not proof of causation. Disclosures after the worst-low date are excluded. Corporate actions and adjusted/unadjusted price effects require separate validation."
}
with open(f"{OUT}/summary.json","w",encoding="utf-8") as f:
    json.dump(summary,f,ensure_ascii=False,indent=2,default=str)
print("SUMMARY",json.dumps(summary,ensure_ascii=False,default=str),flush=True)
