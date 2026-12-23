"""VWMA18/SMA150 bagimsiz denetimi. Sinyal kapanista, islem sonraki gun acilisinda."""
import time, pathlib
import numpy as np, pandas as pd, borsapy as bp

ORIG = "THYAO ASELS GARAN AKBNK EREGL TUPRS BIMAS SISE FROTO YKBNK".split()
OUT = pathlib.Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
SLOTS, COSTS = 3, (0.0, 0.0015)
PERIODS = [("tum", "2010-01-01", "2027-01-01"), ("2010-15", "2010-01-01", "2016-01-01"),
           ("2016-20", "2016-01-01", "2021-01-01"), ("2021-26", "2021-01-01", "2027-01-01")]

def download():
    universe = sorted(set(bp.Index("XU100").component_symbols) | set(ORIG))
    frames, log = {}, []
    for s in universe:
        err = ""
        for attempt in range(3):
            try:
                d = bp.Ticker(s).history(start="2008-01-01", interval="1d")
                d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
                d = d[~d.index.duplicated(keep="last")].sort_index()
                frames[s] = d[(d[["Open", "Close"]] > 0).all(axis=1)]
                break
            except Exception as e:
                err = repr(e)[:200]; time.sleep(2)
        d = frames.get(s)
        if d is None:
            log.append({"symbol": s, "bars": 0, "error": err})
        else:
            r = d.Close.pct_change()
            log.append({"symbol": s, "bars": len(d), "first": d.index.min().date(),
                        "last": d.index.max().date(), "moves_over_11pct": int((r.abs() > .11).sum())})
    pd.DataFrame(log).to_csv(OUT / "data_coverage.csv", index=False)
    missing = [s for s in ORIG if s not in frames]
    if missing: raise SystemExit(f"veri yok: {missing}")
    mat = lambda f: pd.DataFrame({s: d[f] for s, d in frames.items()}).sort_index()
    return mat("Open"), mat("Close"), mat("Volume")

def signals(C, V, kind, fast, slow):
    # ortalamalar her hissenin kendi islem gunleri uzerinden
    f, sl = {}, {}
    for s in C:
        c, v = C[s].dropna(), V[s].reindex(C[s].dropna().index).fillna(0)
        f[s] = ((c * v).rolling(fast).sum() / v.rolling(fast).sum().replace(0, np.nan)
                if kind == "VWMA" else c.rolling(fast).mean())
        sl[s] = c.rolling(slow).mean()
    f = pd.DataFrame(f).reindex(C.index)[C.columns].ffill()
    sl = pd.DataFrame(sl).reindex(C.index)[C.columns].ffill()
    up, ok = f > sl, f.notna() & sl.notna()
    prev_up, prev_ok = up.shift(1, fill_value=False), ok.shift(1, fill_value=False)
    return ((up & ~prev_up & prev_ok).to_numpy(), (~up & prev_up & ok).to_numpy(),
            ((f - sl) / C.ffill()).fillna(-9).to_numpy())

def run(O, M, sig, cols, a, b, cost):
    """O: acilis (islem yoksa NaN), M: ileri doldurulmus kapanis."""
    entry, exit_, strength = sig
    cash, pos, pending, nav = 1.0, {}, set(), []
    for t in range(a, b):
        if t > a:
            pending |= {j for j in pos if exit_[t-1, j]}
            sold = set()
            for j in list(pending):
                if not np.isnan(O[t, j]):
                    cash += pos.pop(j) * O[t, j] * (1 - cost); pending.remove(j); sold.add(j)
            if len(pos) < SLOTS:
                equity = cash + sum(q * (M[t-1, j] if np.isnan(O[t, j]) else O[t, j]) for j, q in pos.items())
                cand = [j for j in cols if entry[t-1, j] and j not in pos and j not in sold and not np.isnan(O[t, j])]
                for j in sorted(cand, key=lambda j: -strength[t-1, j])[:SLOTS - len(pos)]:
                    amount = min(cash, equity / SLOTS)
                    if amount > 0:
                        pos[j] = amount * (1 - cost) / O[t, j]; cash -= amount
        nav.append(cash + sum(q * M[t, j] for j, q in pos.items()))
    return np.array(nav)

def stats(nav, dates):
    s = pd.Series(np.r_[1.0, nav]); r = s.pct_change().dropna()
    years = (dates[-1] - dates[0]).days / 365.25
    return {"cagr": (nav[-1] ** (1 / years) - 1) * 100, "maxdd": (s / s.cummax() - 1).min() * 100,
            "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan}

def equal_weight(R, cols, a, b):
    """Kiyas: her gun esit agirlikli, o gun verisi olan hisseler (maliyetsiz)."""
    r = np.nan_to_num(pd.DataFrame(R[a:b][:, cols]).mean(axis=1).to_numpy())
    r[0] = 0
    return np.cumprod(1 + r)

def buy_hold(M, cols, a, b):
    """Gercek al-tut: donem basinda fiyati olanlara esit para, sonra dokunma."""
    px = M[a:b][:, cols]
    px = px[:, ~np.isnan(px[0])]
    return (px / px[0]).mean(axis=1)

def main():
    Odf, Cdf, Vdf = download()
    keep = Odf.index >= "2008-01-01"
    Odf, Cdf, Vdf = Odf[keep], Cdf[keep], Vdf[keep]
    dates, names = Cdf.index, list(Cdf.columns)
    O, M = Odf.to_numpy(float), Cdf.ffill().to_numpy(float)
    R = (Cdf.ffill().pct_change(fill_method=None)).where(Cdf.notna()).to_numpy(float)
    ix = lambda d: int(dates.searchsorted(pd.Timestamp(d)))
    universes = {"orijinal10": [names.index(s) for s in ORIG], "bist100_bugun": list(range(len(names)))}
    models = {f"{k}{f}/SMA{s}": signals(Cdf, Vdf, k, f, s)
              for k, f, s in [("VWMA", 18, 150), ("SMA", 18, 150), ("SMA", 15, 150), ("SMA", 20, 150)]}
    main_sig = models["VWMA18/SMA150"]

    rows = []
    for uname, cols in universes.items():
        for pname, lo, hi in PERIODS:
            a, b = ix(lo), ix(hi)
            base = {"universe": uname, "period": pname}
            rows.append({**base, "model": "esit_agirlik", "cost_pct": 0, **stats(equal_weight(R, cols, a, b), dates[a:b])})
            rows.append({**base, "model": "al_tut", "cost_pct": 0, **stats(buy_hold(M, cols, a, b), dates[a:b])})
            for mname, sig in models.items():
                for c in COSTS:
                    rows.append({**base, "model": mname, "cost_pct": c * 100,
                                 **stats(run(O, M, sig, cols, a, b, c), dates[a:b])})
    pd.DataFrame(rows).to_csv(OUT / "main.csv", index=False)

    a, b = ix("2010-01-01"), len(dates)
    rng = np.random.default_rng(7)
    rand = []
    for i in range(300):
        cols = sorted(rng.choice(len(names), 10, replace=False).tolist())
        s = stats(run(O, M, main_sig, cols, a, b, COSTS[1]), dates[a:b])
        e = stats(equal_weight(R, cols, a, b), dates[a:b])
        h = stats(buy_hold(M, cols, a, b), dates[a:b])
        rand.append({"bh_cagr": h["cagr"], "excess_bh": s["cagr"] - h["cagr"], "bh_maxdd": h["maxdd"], "trial": i, "cagr": s["cagr"], "ew_cagr": e["cagr"], "excess": s["cagr"] - e["cagr"],
                     "maxdd": s["maxdd"], "ew_maxdd": e["maxdd"]})
    pd.DataFrame(rand).to_csv(OUT / "random10.csv", index=False)

    grid = []
    for kind in ("VWMA", "SMA"):
        for fast in (10, 12, 15, 18, 20, 25, 30):
            for slow in (100, 125, 150, 175, 200):
                sig = signals(Cdf, Vdf, kind, fast, slow)
                for uname, cols in universes.items():
                    grid.append({"universe": uname, "kind": kind, "fast": fast, "slow": slow,
                                 **stats(run(O, M, sig, cols, a, b, COSTS[1]), dates[a:b])})
    pd.DataFrame(grid).to_csv(OUT / "grid.csv", index=False)

    loo = []
    for drop in [None] + ORIG:
        cols = [names.index(s) for s in ORIG if s != drop]
        loo.append({"dropped": drop or "-", **stats(run(O, M, main_sig, cols, a, b, COSTS[1]), dates[a:b]),
                    "ew_cagr": stats(equal_weight(R, cols, a, b), dates[a:b])["cagr"]})
    pd.DataFrame(loo).to_csv(OUT / "leave_one_out.csv", index=False)
    print("bitti")

if __name__ == "__main__":
    main()
