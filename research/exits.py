"""Cikis kurallari + RSI30 iyilestirme + yeni girisler.
Secim kurali (onceden sabit): 2010-2019 rastgele 40'lik listelerde medyan getiri/maks.dusus.
2020-2026 secimde kullanilmaz. Sinyal kapanista, emir ertesi gun."""
import time, pathlib
import numpy as np, pandas as pd, borsapy as bp

OUT = pathlib.Path(__file__).parent / "results"; OUT.mkdir(exist_ok=True)
COST, ORIG = 0.0015, "THYAO ASELS GARAN AKBNK EREGL TUPRS BIMAS SISE FROTO YKBNK".split()

def clean(d):
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[~d.index.duplicated(keep="last")].sort_index()

def download():
    frames = {}
    for s in sorted(set(bp.Index("XU100").component_symbols) | set(ORIG)):
        for _ in range(3):
            try:
                d = clean(bp.Ticker(s).history(start="2008-01-01", interval="1d"))
                frames[s] = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
                break
            except Exception as e:
                print(s, repr(e)[:150]); time.sleep(2)
    xu = clean(bp.Index("XU100").history(start="2008-01-01", interval="1d"))
    mat = lambda f: pd.DataFrame({s: d[f] for s, d in frames.items()}).sort_index().loc["2008-01-01":]
    O, H, L, C, V = (mat(f) for f in ["Open", "High", "Low", "Close", "Volume"])
    return O, H, L, C, V, xu.Close.reindex(C.index).ffill()

def per_stock(C, fn):
    """Gostergeyi her hissenin kendi islem gunlerinde hesapla."""
    return pd.DataFrame({s: fn(s, C[s].dropna()) for s in C}).reindex(index=C.index, columns=C.columns)

class Data:
    def __init__(s):
        O, H, L, C, V, X = download()
        s.dates, s.names = C.index, list(C.columns)
        M = C.ffill(); s.M, s.C = M.to_numpy(float), C.to_numpy(float)
        s.V = V.to_numpy(float)
        s.O, s.H, s.L = (x.to_numpy(float) for x in (O, H, L))
        ma = lambda n: per_stock(C, lambda _, c: c.rolling(n).mean()).ffill()
        def vwma(n):
            def f(k, c):
                v = V[k].reindex(c.index).fillna(0)
                return (c * v).rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)
            return per_stock(C, f).ffill()
        def atr(k, c):
            h, l, p = H[k].reindex(c.index), L[k].reindex(c.index), c.shift(1)
            tr = pd.concat([h - l, (h - p).abs(), (l - p).abs()], axis=1).max(axis=1)
            return tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        def rsi(k, c):
            d = c.diff(); up = d.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
            return 100 - 100 / (1 + up / dn.replace(0, np.nan))
        v18, s150, s200, s50, s20 = vwma(18), ma(150), ma(200), ma(50), ma(20)
        A, R = per_stock(C, atr).ffill(), per_stock(C, rsi)
        std = per_stock(C, lambda _, c: c.rolling(20).std(ddof=0)).ffill()
        ret = lambda n: per_stock(C, lambda _, c: c / c.shift(n) - 1).ffill()
        vol = per_stock(C, lambda _, c: c.pct_change().rolling(126).std()).ffill()
        xr = X / X.shift(63) - 1
        s.mkt_down = (X < X.rolling(200).mean()).to_numpy()
        s.atr, s.bbu = A.to_numpy(float), (s20 + 2 * std).to_numpy(float)
        s.stretch = (M / s50 - 1).to_numpy(float)
        s.rel63 = ret(63).sub(xr, axis=0).to_numpy(float)
        up = v18 > s150
        s.trend_exit = (~up & s150.notna()).to_numpy()
        cross = lambda cond, valid: (cond & valid & ~cond.shift(1, fill_value=False) & valid.shift(1, fill_value=False))
        mom = ret(252 - 21).shift(21)
        s.entries = {}
        def add(name, sig, score):
            s.entries[name] = (sig.fillna(False).to_numpy(bool), score.fillna(-1e9).to_numpy(float))
        add("VWMA", cross(up, v18.notna() & s150.notna()), (v18 - s150) / M)
        # yeni giris aileleri
        hi = per_stock(C, lambda _, c: c.rolling(252).max()).ffill()
        near = M >= 0.98 * hi
        add("ZIRVE52", cross(near, hi.notna()) & (M > s200), mom)
        risk_mom = mom / vol
        rank = risk_mom.rank(axis=1, ascending=False)
        add("RISKMOM", (rank <= 5) & (M > s200), risk_mom)
        width = std / s20
        squeeze = width.rolling(20).min() <= width.rolling(126).quantile(0.2)
        add("SIKISMA", squeeze & (M > s20 + 2 * std) & (M > s200), mom)
        add("GERICEKILME", (s50 > s200) & (R.rolling(5).min() < 40) & (M > s20) & (M.shift(1) <= s20.shift(1)), mom)
        # kullanicinin RSI30 M1/M2 kurali
        vavg = per_stock(C, lambda k, c: V[k].reindex(c.index).rolling(20).mean())
        m1 = (R.shift(1) < 30) & (R >= 30) & (C >= O) & (V > vavg)
        target = C + 2 * A
        t1 = target.shift(1)
        m2 = (
             m1.shift(1, fill_value=False) & (H < t1) & (C < s20 + 2 * std))
        add("RSI30", m2, -R)
        add("RSI30_SMA200", m2 & (M > s200), -R)
        add("RSI30_ENDEKS", m2.mul(pd.Series(~s.mkt_down, index=C.index), axis=0).astype(bool), -R)
        s.rsi_target = t1.where(m2).to_numpy(float)

def run(d, entry, ex, cols, a, b, slots=3, trades=None):
    sig, score = d.entries[entry]
    limit = entry.startswith("RSI30")
    cash, pos, orders, nav = 1.0, {}, {}, []
    def close(j, price, t, frac=1.0):
        nonlocal cash
        p = pos[j]; q = p["q"] * frac
        cash += q * price * (1 - COST); p["q"] -= q; p["got"] += q * price * (1 - COST)
        if frac == 1.0:
            if trades is not None:
                trades.append({"symbol": d.names[j], "buy": str(d.dates[p["t"]].date()), "sell": str(d.dates[t].date()),
                               "ret": (p["got"] / p["paid"] - 1) * 100, "peak": (p["peak"] / p["px"] - 1) * 100,
                               "days": t - p["t"]})
            del pos[j]
    def buy(j, price, t, equity, target):
        nonlocal cash
        amt = min(cash, equity / slots)
        if amt <= 1e-9: return
        cash -= amt
        pos[j] = {"q": amt * (1 - COST) / price, "px": price, "t": t, "peak": price, "paid": amt,
                  "got": 0.0, "half": False, "queued": 0.0, "target": target, "atr": d.atr[t-1, j]}
    for t in range(a, b):
        if t > a:
            sold = set()
            for j in list(pos):               # 1) dunku kapanis emirleri acilista
                p = pos[j]
                if p["queued"] and not np.isnan(d.O[t, j]):
                    frac, p["queued"] = p["queued"], 0.0
                    close(j, d.O[t, j], t, frac)
                    if frac == 1.0: sold.add(j)
            equity = cash + sum(p["q"] * d.M[t-1, j] for j, p in pos.items())
            cand = [j for j in cols if sig[t-1, j] and j not in pos and j not in sold]
            cand.sort(key=lambda j: -score[t-1, j])
            if limit:
                for j in cand:
                    orders[j] = [d.C[t-1, j], d.rsi_target[t-1, j], 0]
                for j in list(orders):
                    lim, tgt, age = orders[j]
                    if np.isnan(d.O[t, j]): continue
                    if d.O[t, j] <= lim: fill = d.O[t, j]
                    elif d.L[t, j] <= lim: fill = lim
                    else: fill = None
                    if fill is not None and j not in pos and len(pos) < slots:
                        buy(j, fill, t, equity, tgt); del orders[j]
                    elif d.H[t, j] >= tgt or age >= 2: del orders[j]
                    else: orders[j][2] += 1
            else:
                for j in cand:
                    if len(pos) >= slots: break
                    if not np.isnan(d.O[t, j]): buy(j, d.O[t, j], t, equity, np.nan)
        for j in list(pos):                   # 2) gun ici hedef ve kapanis kontrolu
            p = pos[j]
            if t == p["t"] or np.isnan(d.C[t, j]): continue
            if ex.get("target"):
                level = min(p["target"], d.bbu[t-1, j])
                if d.O[t, j] >= level: close(j, d.O[t, j], t); continue
                if d.H[t, j] >= level: close(j, level, t); continue
            c = d.C[t, j]; p["peak"] = max(p["peak"], c)
            gain, peak = c / p["px"] - 1, p["peak"] / p["px"] - 1
            held = t - p["t"]
            out = (
                (ex.get("trend") and d.trend_exit[t, j]) or
                (ex.get("market") and d.mkt_down[t]) or
                (ex.get("time") and held >= ex["time"] and gain <= 0) or
                (ex.get("maxdays") and held >= ex["maxdays"]) or
                (ex.get("rel") is not None and held >= 20 and d.rel63[t, j] < ex["rel"]) or
                (ex.get("stop") and gain <= -ex["stop"]) or
                (ex.get("stretch") and d.stretch[t, j] > ex["stretch"]) or
                (ex.get("lock") and peak >= ex["lock"][0] and c < p["peak"] * (1 - ex["lock"][1])) or
                (ex.get("breakeven") and peak >= ex["breakeven"] and gain <= 0))
            if out: p["queued"] = 1.0
            elif ex.get("half") and not p["half"] and gain >= ex["half"]:
                p["half"], p["queued"] = True, 0.5
        nav.append(cash + sum(p["q"] * d.M[t, j] for j, p in pos.items()))
    return np.array(nav)

def stats(nav, dates):
    s = pd.Series(np.r_[1.0, nav]); r = s.pct_change().dropna()
    cagr = (nav[-1] ** (365.25 / (dates[-1] - dates[0]).days) - 1) * 100
    dd = (s / s.cummax() - 1).min() * 100
    return {"cagr": cagr, "maxdd": dd, "mar": cagr / abs(dd) if dd < 0 else np.nan,
            "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0}

def buy_hold(d, cols, a, b):
    px = d.M[a:b][:, cols]; px = px[:, ~np.isnan(px[0])]
    return (px / px[0]).mean(axis=1)

T = {"trend": True}
VARIANTS = {"VWMA_temel": ("VWMA", T)}
for name, extra in {
    "endeks": {"market": True}, "zaman20": {"time": 20}, "zaman40": {"time": 40},
    "goreli0": {"rel": 0.0}, "goreli-10": {"rel": -0.10}, "stop10": {"stop": 0.10}, "stop15": {"stop": 0.15},
    "asiri30": {"stretch": 0.30}, "asiri50": {"stretch": 0.50},
    "kilit50_20": {"lock": (0.5, 0.20)}, "kilit100_25": {"lock": (1.0, 0.25)}, "kilit30_15": {"lock": (0.3, 0.15)},
    "basabas20": {"breakeven": 0.20}, "yari25": {"half": 0.25}, "yari50": {"half": 0.50}}.items():
    VARIANTS[f"VWMA+{name}"] = ("VWMA", {**T, **extra})
for e in ["ZIRVE52", "RISKMOM", "SIKISMA", "GERICEKILME"]:
    VARIANTS[f"{e}_trend"] = (e, T)
    VARIANTS[f"{e}_kilit"] = (e, {"trend": True, "lock": (0.3, 0.15), "stop": 0.12})
VARIANTS["RSI30_orijinal"] = ("RSI30", {"target": True})
for e in ["RSI30", "RSI30_SMA200", "RSI30_ENDEKS"]:
    VARIANTS[f"{e}+hedef+sure40"] = (e, {"target": True, "maxdays": 40})
    VARIANTS[f"{e}+hedef+stop10"] = (e, {"target": True, "stop": 0.10})
    VARIANTS[f"{e}+kilit"] = (e, {"lock": (0.10, 0.08), "stop": 0.10, "maxdays": 120})
    VARIANTS[f"{e}+yari+kilit"] = (e, {"half": 0.08, "lock": (0.15, 0.12), "stop": 0.10, "maxdays": 120})

def main():
    d = Data()
    ix = lambda x: int(d.dates.searchsorted(pd.Timestamp(x)))
    periods = {"secim_2010_19": (ix("2010-01-01"), ix("2020-01-01")), "sinav_2020_26": (ix("2020-01-01"), len(d.dates))}
    all_cols = list(range(len(d.names)))
    rng = np.random.default_rng(11)
    lists = [sorted(rng.choice(len(all_cols), 40, replace=False).tolist()) for _ in range(40)]
    rows = []
    for pname, (a, b) in periods.items():
        dates = d.dates[a:b]
        bh = [stats(buy_hold(d, c, a, b), dates) for c in lists]
        rows.append({"variant": "AL_TUT", "period": pname, **{k: np.median([x[k] for x in bh]) for k in bh[0]}})
        for name, (e, ex) in VARIANTS.items():
            res = [stats(run(d, e, ex, c, a, b), dates) for c in lists]
            rows.append({"variant": name, "period": pname, **{k: np.median([x[k] for x in res]) for k in res[0]},
                         "beats_bh_pct": 100 * np.mean([r["cagr"] > h["cagr"] for r, h in zip(res, bh)])})
        print(pname, "tamam", flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / "exits_summary.csv", index=False)
    train = res[(res.period == "secim_2010_19") & (res.variant != "AL_TUT")].sort_values("mar", ascending=False)
    pick = list(train.variant[:3])
    finals = []
    orig = [d.names.index(s) for s in ORIG]
    for name in dict.fromkeys(pick + ["VWMA_temel", "RSI30_orijinal"]):
        e, ex = VARIANTS[name]
        for uname, cols in [("bist100", all_cols), ("orijinal10", orig)]:
            for slots in (3, 5):
                for pname, (a, b) in periods.items():
                    finals.append({"variant": name, "universe": uname, "slots": slots, "period": pname,
                                   **stats(run(d, e, ex, cols, a, b, slots), d.dates[a:b])})
    pd.DataFrame(finals).to_csv(OUT / "exits_finalists.csv", index=False)
    diag = []
    for name in dict.fromkeys(["VWMA_temel", "RSI30_orijinal"] + pick):
        tr = []; e, ex = VARIANTS[name]
        run(d, e, ex, all_cols, ix("2010-01-01"), len(d.dates), 3, tr)
        diag += [{"variant": name, **x} for x in tr]
    pd.DataFrame(diag).to_csv(OUT / "exits_trades.csv", index=False)
    print("secilen:", pick)

if __name__ == "__main__":
    main()
