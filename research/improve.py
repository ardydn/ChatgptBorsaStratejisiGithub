"""VWMA18/SMA150 alis tarafi: siralama, filtre, hisse sayisi. Cikis sabit (ters kesisim).
Secim kurali exits.py ile ayni: 2010-19 medyan getiri/dusus."""
import numpy as np, pandas as pd
from exits import Data, run, stats, buy_hold, OUT, ORIG

T = {"trend": True}
def main():
    d = Data()
    M = pd.DataFrame(d.M)
    sig, strength = d.entries["VWMA"]
    mom = (M / M.shift(126) - 1).fillna(-1e9).to_numpy()
    calm = (-M.pct_change(fill_method=None).rolling(63).std()).fillna(-1e9).to_numpy()
    s200 = M.rolling(200).mean().to_numpy()
    s50 = M.rolling(50).mean().to_numpy()
    up = ~d.trend_exit & ~np.isnan(s200)
    variants = {"temel": (sig, strength, 3)}
    def add(n, e, s=strength, k=3):
        d_sig = e & ~np.isnan(d.C); variants[n] = (d_sig, s, k)
    add("sirala_momentum", sig, mom)
    add("sirala_sakin", sig, calm)
    add("filtre_endeks_yukari", sig & ~d.mkt_down[:, None])
    add("filtre_sma200_ustu", sig & (d.M > s200))
    add("filtre_uzamamis", sig & (d.M < 1.15 * s50))
    add("surekli_giris_momentum", up, mom)
    add("surekli_giris_guc", up, strength)
    for k in (5, 8):
        add(f"hisse{k}", sig, strength, k)
        add(f"hisse{k}_momentum", sig, mom, k)
        add(f"hisse{k}_surekli_momentum", up, mom, k)
    for n, (e, s, k) in variants.items():
        d.entries[n] = (e, s)
    ix = lambda x: int(d.dates.searchsorted(pd.Timestamp(x)))
    periods = {"secim_2010_19": (ix("2010-01-01"), ix("2020-01-01")), "sinav_2020_26": (ix("2020-01-01"), len(d.dates))}
    rng = np.random.default_rng(11)
    lists = [sorted(rng.choice(len(d.names), 40, replace=False).tolist()) for _ in range(40)]
    rows = []
    for pname, (a, b) in periods.items():
        dates = d.dates[a:b]
        bh = [stats(buy_hold(d, c, a, b), dates) for c in lists]
        base = None
        for n, (_, _, k) in variants.items():
            res = [stats(run(d, n, T, c, a, b, k), dates) for c in lists]
            if base is None: base = res
            rows.append({"variant": n, "period": pname, **{m: np.median([r[m] for r in res]) for m in res[0]},
                         "beats_bh_pct": 100 * np.mean([r["cagr"] > h["cagr"] for r, h in zip(res, bh)]),
                         "beats_base_pct": 100 * np.mean([r["mar"] > x["mar"] for r, x in zip(res, base)])})
        rows.append({"variant": "AL_TUT", "period": pname, **{m: np.median([r[m] for r in bh]) for m in bh[0]}})
        for uname, cols in [("bist100", list(range(len(d.names)))), ("orijinal10", [d.names.index(x) for x in ORIG])]:
            for n, (_, _, k) in variants.items():
                rows.append({"variant": n, "period": pname, "universe": uname, **stats(run(d, n, T, cols, a, b, k), dates)})
    pd.DataFrame(rows).to_csv(OUT / "improve.csv", index=False)

if __name__ == "__main__":
    main()
