"""Kullanicinin RSI30 stratejisi, 2026: 100.000 TL, 2 parca, maliyet 0."""
import numpy as np, pandas as pd
import exits
from exits import Data, run, OUT
exits.COST = 0.0

def sim(d, sig, wait, stop):
    """M2 kapanisinda limit emir; cikis min(M1 ATR hedefi, onceki gun BB ust)."""
    a = int(d.dates.searchsorted(pd.Timestamp("2026-01-01")))
    rsi_score = d.entries["RSI30"][1]
    cash, pos, orders, nav, log = 100_000.0, {}, {}, [], []
    def sell(j, price, t, why):
        nonlocal cash
        p = pos.pop(j); got = p["q"] * price
        if why != "ACIK": cash += got
        log.append({"hisse": d.names[j], "alis_tarihi": d.dates[p["t"]].date(), "alis": round(p["px"], 2),
                    "satis_tarihi": d.dates[t].date(), "satis": round(price, 2), "tutar_tl": round(p["paid"]),
                    "kar_tl": round(got - p["paid"]), "getiri_%": round((price / p["px"] - 1) * 100, 1), "durum": why})
    for t in range(a, len(d.dates)):
        if t > a:
            sold = set()
            for j in list(pos):
                if pos[j]["out"] and not np.isnan(d.O[t, j]):
                    sell(j, d.O[t, j], t, "STOP"); sold.add(j)
            equity = cash + sum(p["q"] * d.M[t-1, j] for j, p in pos.items())
            for j in np.where(sig[t-1])[0]:
                if j not in pos and j not in sold:
                    orders[j] = (d.C[t-1, j], d.rsi_target[t-1, j], 0)
            for j in sorted(orders, key=lambda j: -rsi_score[t-1, j]):
                lim, tgt, age = orders[j]
                if np.isnan(d.O[t, j]): continue
                if d.H[t, j] >= tgt and d.L[t, j] > lim: del orders[j]; continue
                if d.bbu[t-1, j] <= lim: del orders[j]; continue
                fill = d.O[t, j] if d.O[t, j] <= lim else (lim if d.L[t, j] <= lim else None)
                if fill is not None and len(pos) < 2:
                    amt = min(cash, equity / 2); cash -= amt
                    pos[j] = {"q": amt / fill, "px": fill, "t": t, "paid": amt, "tgt": tgt, "out": False}
                    del orders[j]
                elif d.H[t, j] >= tgt or (wait and age + 1 >= wait): del orders[j]
                else: orders[j] = (lim, tgt, age + 1)
            for j in list(pos):
                p = pos[j]
                if t == p["t"] or np.isnan(d.C[t, j]): continue
                level = min(p["tgt"], d.bbu[t-1, j])
                if d.O[t, j] >= level: sell(j, d.O[t, j], t, "HEDEF")
                elif d.H[t, j] >= level: sell(j, level, t, "HEDEF")
                elif stop and d.C[t, j] <= p["px"] * (1 - stop): p["out"] = True
        nav.append(cash + sum(p["q"] * d.M[t, j] for j, p in pos.items()))
    for j in list(pos):
        sell(j, d.M[-1, j], len(d.dates) - 1, "ACIK")
    return nav, log

def summary(name, nav, log):
    s = pd.Series([nav[0]] + list(nav))
    closed = [x for x in log if x["durum"] != "ACIK"]
    return {"senaryo": name, "son_tl": round(nav[-1]), "getiri_%": round((nav[-1] / 1e5 - 1) * 100, 1),
            "en_buyuk_dusus_%": round((s / s.cummax() - 1).min() * 100, 1), "kapanan": len(closed),
            "karli": sum(x.get("kar_tl", x.get("ret", 0)) > 0 for x in closed)}

def main():
    d = Data()
    base = d.entries["RSI30"][0]
    vavg = pd.DataFrame(d.V).rolling(20).mean().to_numpy()
    anlatilan = base & (d.C >= d.O) & (d.V > vavg)
    rows, trades = [], []
    for name, sig, wait in [("notebook", base, 3), ("anlatilan_kural", anlatilan, None)]:
        for stop in (None, 0.10):
            label = f"{name}_{'stop10' if stop else 'stopsuz'}"
            nav, log = sim(d, sig, wait, stop)
            rows.append(summary(label, nav, log)); trades += [{"senaryo": label, **x} for x in log]
    a = int(d.dates.searchsorted(pd.Timestamp("2026-01-01")))
    closed = []
    nav = run(d, "RSI30_SMA200", {"lock": (0.10, 0.08), "stop": 0.10, "maxdays": 120},
              list(range(len(d.names))), a, len(d.dates), 2, closed)
    r = summary("gelistirilmis", nav * 1e5, [{**x, "durum": "KAPALI"} for x in closed])
    rows.append(r); trades += [{"senaryo": "gelistirilmis", **x} for x in closed]
    pd.DataFrame(rows).to_csv(OUT / "rsi2026.csv", index=False)
    pd.DataFrame(trades).to_csv(OUT / "rsi2026_trades.csv", index=False)

if __name__ == "__main__":
    main()
