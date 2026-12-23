import warnings
warnings.filterwarnings("ignore")
import time
import pandas as pd
import borsapy as bp

SYMBOLS = ["THYAO","ASELS","GARAN","AKBNK","EREGL","TUPRS","BIMAS","SISE","FROTO","YKBNK"]
END = "2026-12-23"
STARTS = ["2026-01-01","2025-01-01","2024-01-01"]

rows=[]
for symbol in SYMBOLS:
    print(f"FETCH {symbol} 1h", flush=True)
    try:
        df=bp.Ticker(symbol).history(start=STARTS[-1], end=END, interval="1h", actions=False)
        if df is None or df.empty:
            rows.append({"symbol":symbol,"bars":0,"first":"","last":"","error":"empty"})
            continue
        x=df.copy()
        x.index=pd.to_datetime(x.index)
        if getattr(x.index,"tz",None) is not None:
            x.index=x.index.tz_localize(None)
        x=x[~x.index.duplicated(keep="last")].sort_index()
        cols={str(c).strip().lower():c for c in x.columns}
        required=["open","high","low","close","volume"]
        missing=[c for c in required if c not in cols]
        rows.append({"symbol":symbol,"bars":len(x),"first":str(x.index.min()),"last":str(x.index.max()),
                     "missing":",".join(missing),"error":""})
        x.to_csv(f"hourly_{symbol}.csv")
        print(f"  {len(x)} bars | {x.index.min()} -> {x.index.max()} | cols={list(x.columns)}",flush=True)
    except Exception as e:
        rows.append({"symbol":symbol,"bars":0,"first":"","last":"","error":repr(e)[:300]})
        print(f"  ERROR {e!r}",flush=True)
    time.sleep(0.4)

out=pd.DataFrame(rows)
out.to_csv("hourly_data_diagnostic.csv",index=False)
print("\n=== HOURLY DATA COVERAGE ===")
print(out.to_string(index=False))
