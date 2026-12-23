"""2026 simulasyonu: 100.000 TL, 2 parca. Sinyal kapanista, islem ertesi acilista."""
import numpy as np, pandas as pd, borsapy as bp
from exits import Data, clean, OUT
COST = 0.0  # kullanicinin islem maliyeti yok

def sim(d, bb, stop):
    sig, score = d.entries["VWMA"]
    a = int(d.dates.searchsorted(pd.Timestamp("2026-01-01")))
    cash, pos, nav, log = 100_000.0, {}, [], []
    def record(j, p, price, t, status):
        got = p["q"] * price * (1 - (COST if status != "ACIK" else 0))
        log.append({"hisse": d.names[j], "alis_tarihi": d.dates[p["t"]].date(), "alis": round(p["px"], 2),
                    "satis_tarihi": d.dates[t].date(), "satis": round(price, 2), "tutar_tl": round(p["paid"]),
                    "kar_tl": round(got - p["paid"]), "getiri_%": round((got / p["paid"] - 1) * 100, 1), "durum": status})
        return got
    for t in range(a, len(d.dates)):
        sold = set()
        for j in list(pos):
            if pos[j]["out"] and not np.isnan(d.O[t, j]):
                cash += record(j, pos[j], d.O[t, j], t, pos[j]["out"]); del pos[j]; sold.add(j)
        equity = cash + sum(p["q"] * d.M[t-1, j] for j, p in pos.items())
        cand = [j for j in range(len(d.names)) if t > a and sig[t-1, j] and j not in pos and j not in sold and not np.isnan(d.O[t, j])]
        for j in sorted(cand, key=lambda j: -score[t-1, j])[:2 - len(pos)]:
            amt = min(cash, equity / 2); cash -= amt
            pos[j] = {"q": amt * (1 - COST) / d.O[t, j], "px": d.O[t, j], "t": t, "paid": amt, "out": None}
        for j, p in pos.items():
            c = d.C[t, j]
            if np.isnan(c): continue
            if stop and c <= p["px"] * (1 - stop): p["out"] = "STOP"
            elif bb and c >= d.bbu[t, j]: p["out"] = "BOLLINGER"
            elif not bb and d.trend_exit[t, j]: p["out"] = "KESISIM"
        nav.append(cash + sum(p["q"] * d.M[t, j] for j, p in pos.items()))
    for j, p in pos.items():
        record(j, p, d.M[-1, j], len(d.dates) - 1, "ACIK")
    s = pd.Series([100_000.0] + nav)
    closed = [x for x in log if x["durum"] != "ACIK"]
    return ({"son_tl": round(nav[-1]), "getiri_%": round((nav[-1] / 1e5 - 1) * 100, 1),
             "en_buyuk_dusus_%": round((s / s.cummax() - 1).min() * 100, 1), "kapanan": len(closed),
             "karli": sum(x["kar_tl"] > 0 for x in closed), "acik": len(log) - len(closed)}, log)

def main():
    d = Data()
    rows, trades = [], []
    for name, bb in [("kesisim", False), ("bollinger", True)]:
        for stop in (None, 0.10):
            m, log = sim(d, bb, stop)
            label = f"{name}_{'stop10' if stop else 'stopsuz'}"
            rows.append({"senaryo": label, **m}); trades += [{"senaryo": label, **x} for x in log]
    xu = clean(bp.Index("XU100").history(start="2025-12-01", interval="1d"))
    base = xu.Close[xu.index < "2026-01-01"].iloc[-1]
    rows.append({"senaryo": "XU100_al_tut", "son_tl": round(1e5 * xu.Close.iloc[-1] / base),
                 "getiri_%": round((xu.Close.iloc[-1] / base - 1) * 100, 1),
                 "en_buyuk_dusus_%": round(((xu.Close / xu.Close.cummax() - 1)[xu.index >= "2026-01-01"]).min() * 100, 1)})
    pd.DataFrame(rows).to_csv(OUT / "sim2026.csv", index=False)
    pd.DataFrame(trades).to_csv(OUT / "sim2026_trades.csv", index=False)
    print("veri sonu", d.dates[-1].date())

if __name__ == "__main__":
    main()
