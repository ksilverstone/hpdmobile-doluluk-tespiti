"""Eğitimsiz sinyal incelemesi (G-38): sensörlerde etiketle ilgili bilgi var mı, zamanı doğru mu, nerede kayboluyor?

    python src/signal_check.py          (Mac'te ~1-2 dk; model eğitmez, yalnız istatistik)
    python src/signal_check.py --deep   pencere uzunluğu, 1 / 2+ ayrımı, ölçekleme, kapsama

Ölçü AUC: "evde biri varken bu sinyal, kimse yokken olduğundan yüksek mi?" 0,5 = bilgi yok, 1 = kusursuz.
Saat-içi AUC: yalnız AYNI saat dilimindeki dakikalar karşılaştırılır; "gece herkes evde" kısayolu puan getiremez.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from build import ENV_COLS, OUT, hubs_of  # noqa: E402

RES = D.ROOT / "results" / "SIGNAL"


def auc(x, y):
    """Sıra tabanlı ROC-AUC (Mann–Whitney). NaN'lar atılır; tek sınıf kalırsa NaN."""
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if min(n1, n0) < 30:
        return np.nan
    return (rankdata(x)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc_hour(x, y, hour):
    """Saat-içi AUC: her saat diliminde ayrı AUC, (varken × yokken) çift sayısıyla ağırlıklı ortalama."""
    s = w = 0
    for h in range(24):
        m = (hour == h) & ~np.isnan(x)
        a = auc(x[m], y[m])
        if not np.isnan(a):
            k = float(y[m].sum()) * float((~y[m]).sum())
            s, w = s + a * k, w + k
    return s / w if w else np.nan


def signals(P, h):
    """Bir evin dakikalık sinyalleri: hub başına ses, görüntü ve ortam özetleri + YOLO 'karede insan' etiketi."""
    m = P["meta"]
    ix = np.flatnonzero(m["home"].to_numpy() == h)
    d = m.iloc[ix][["ts", "hour", "y", "part"]].reset_index(drop=True)
    hubs, S = hubs_of(h), {}
    env = P["env"][m["row"].to_numpy()[ix]]
    gap = d["ts"].diff().dt.total_seconds().to_numpy() != 60      # önceki satır bir dakika öncesi değilse fark alma
    for k, hub in enumerate(hubs):
        am, im = P["aud_mask"][ix, k], P["img_mask"][ix, k]
        a = np.full((len(ix), 3), np.nan)
        for s in range(0, len(ix), 8000):
            b = P["aud"][ix[s]:ix[min(s + 8000, len(ix)) - 1] + 1, k].astype("float32")
            a[s:s + len(b)] = np.c_[b.mean(1), b.std(1), b.max(1)]
        a[~am] = np.nan
        for j, n in enumerate(["ort", "std", "maks"]):
            S["ses", f"{n}", hub] = a[:, j]
        im_ = P["img"][ix[0]:ix[-1] + 1, k].astype("int16")
        br = im_.mean((1, 2)); br[~im] = np.nan
        df = np.r_[np.nan, np.abs(im_[1:] - im_[:-1]).mean((1, 2))]
        df[gap | ~im | ~np.r_[False, im[:-1]]] = np.nan
        S["görüntü", "parlaklık", hub], S["görüntü", "kare farkı", hub] = br, df
        z = pd.read_parquet(OUT / h / f"{hub}_img.parquet")["zone"].to_numpy()
        z = np.pad(z, (0, -len(z) % 6), constant_values=-1).reshape(-1, 6).max(1).astype(float)   # dakikada en az bir karede insan
        S["görüntü", "karede insan (YOLO)", hub] = np.where(z < 0, np.nan, z)
        for j, c in enumerate(ENV_COLS):
            S["ortam", c, hub] = env[:, k, j].astype(float)
    return d, S


def smooth(x, n=30):
    """Son n dakikanın ortalaması (yalnız geçmiş)."""
    return pd.Series(x).rolling(n, min_periods=n // 3).mean().to_numpy()


def combine(S, mod, name, tr):
    """Hub'ları birleştir: her hub kendi eğitim diliminin ortalama/std'siyle ölçeklenir, dakikada en yüksek hub alınır."""
    z = []
    for (a, b, _), x in S.items():
        if (a, b) == (mod, name) and np.isfinite(x[tr]).sum() > 100:
            z.append((x - np.nanmean(x[tr])) / max(np.nanstd(x[tr]), 1e-6))
    if not z:
        return None
    z = np.array(z)
    return np.where(np.isnan(z).all(0), np.nan, np.nanmax(np.where(np.isnan(z), -np.inf, z), 0))


def lag_scan(x, occ, hour, ts, lags):
    """Sinyali etikete göre kaydır; saat ortalaması çıkarılmış korelasyon hangi kaymada en yüksek? Doğru hizada ≈ 0."""
    t = ((ts - ts.iloc[0]).dt.total_seconds() // 60).astype(int).to_numpy()
    n = t[-1] + 1
    X, Y = np.full(n, np.nan), np.full(n, np.nan)
    res = lambda v: v - pd.Series(v).groupby(hour).transform("mean").to_numpy()
    X[t], Y[t] = res(x), res(occ.astype(float))
    r = []
    for L in lags:                     # L > 0: sinyal etiketten L dakika SONRA geliyor
        a, b = (X[L:], Y[:n - L]) if L >= 0 else (X[:L], Y[-L:])
        ok = ~np.isnan(a) & ~np.isnan(b)
        r.append(np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 500 else np.nan)
    return np.array(r)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    P, rows, lagrows = D.load(), [], []
    lags = np.arange(-14 * 60, 14 * 60 + 1, 10)
    for h in ["H1", "H2", "H3", "H4", "H5", "H6"]:
        d, S = signals(P, h)
        occ, hour = d["y"].to_numpy() > 0, d["hour"].to_numpy()
        tr, te = (d["part"] == "train").to_numpy(), (d["part"] == "val").to_numpy()
        for mod, name in dict.fromkeys((a, b) for a, b, _ in S):
            hubs = [x for (a, b, _), x in S.items() if (a, b) == (mod, name)]
            per = [(auc(x[tr], occ[tr]), auc(x[te], occ[te])) for x in hubs]
            c = combine(S, mod, name, tr)
            row = {"ev": h, "modalite": mod, "sinyal": name,
                   "hub_en_iyi_eğitim": max((max(a, 1 - a) for a, _ in per if a == a), default=np.nan),
                   "yön_korunan_hub": sum((a - .5) * (b - .5) > 0 for a, b in per if a == a and b == b),
                   "hub": sum(a == a and b == b for a, b in per)}
            if c is not None:
                c30 = smooth(c)
                row |= {"an": auc(c, occ), "30dk": auc(c30, occ), "an_saatiçi": auc_hour(c, occ, hour),
                        "30dk_saatiçi": auc_hour(c30, occ, hour)}
                if name in ("std", "kare farkı", "karede insan (YOLO)"):
                    r = lag_scan(c, occ, hour, d["ts"], lags)
                    i = int(np.nanargmax(r))
                    lagrows.append({"ev": h, "sinyal": f"{mod} {name}", "en_iyi_kayma_dk": int(lags[i]), "r_en_iyi": r[i],
                                    "r_0": r[lags == 0][0]})
            rows.append(row)
        print(h, "bitti", flush=True)
    T, L = pd.DataFrame(rows), pd.DataFrame(lagrows)
    T.to_csv(RES / "auc.csv", index=False, float_format="%.4f"); L.to_csv(RES / "lag.csv", index=False, float_format="%.4f")
    f = lambda v: f"{v:.2f}"
    print("\nZaman kayması:"); print(L.to_string(index=False, float_format=f))
    for c in ["an", "30dk", "an_saatiçi", "30dk_saatiçi"]:
        print(f"\nAUC var/yok — {c}:")
        print(T.pivot(index=["modalite", "sinyal"], columns="ev", values=c).assign(ort=lambda t: t.mean(axis=1)).to_string(float_format=f))
    print("\nYönü eğitimden teste korunan hub:"); g = T.groupby(["modalite", "sinyal"])[["yön_korunan_hub", "hub"]].sum(); print(g.to_string())


def coverage(d, S):
    """Biri varken: karesiz dakikalar, o an / son 30 dk'da karede insan görülen dakikalar (YOLO'ya göre)."""
    occ = d["y"].to_numpy() > 0
    br = np.array([x for (a, b, _), x in S.items() if b == "parlaklık"])
    z = np.nan_to_num(np.array([x for (a, b, _), x in S.items() if b.startswith("karede")])).max(0)
    z30 = pd.Series(z).rolling(30, min_periods=1).max().to_numpy()
    none = np.isnan(br).all(0)
    return {"karesiz_dolu": none[occ].mean(), "karesiz_boş": none[~occ].mean(), "insan_an_dolu": z[occ].mean(),
            "insan_an_boş": z[~occ].mean(), "insan_30dk_dolu": z30[occ].mean(), "insan_30dk_boş": z30[~occ].mean()}


SIG = [("ses", "maks"), ("görüntü", "kare farkı"), ("görüntü", "karede insan (YOLO)"), ("ortam", "temp_c"), ("ortam", "co2eq_ppm")]


def deep(P, homes=("H1", "H2", "H3", "H4", "H5", "H6")):
    """İkinci tur: pencere uzunluğu, 1 / 2+ ayrımı, ölçekleme biçimi (hub'ın kendisi / diğer evlerden), kapsama."""
    A = {h: signals(P, h) for h in homes}
    win, two, scale, cov = [], [], [], []
    for h, (d, S) in A.items():
        y, hour, tr = d["y"].to_numpy(), d["hour"].to_numpy(), (d["part"] == "train").to_numpy()
        cov.append({"ev": h, **coverage(d, S)})
        for mod, name in SIG:
            c = combine(S, mod, name, tr)
            for n in (1, 10, 30, 60, 120):
                win.append({"ev": h, "sinyal": name, "dk": n, "auc": auc_hour(c if n == 1 else smooth(c, n), y > 0, hour)})
            m = y > 0
            if (y == 2).mean() > .01:
                two.append({"ev": h, "sinyal": name, "an": auc_hour(c[m], y[m] == 2, hour[m]),
                            "30dk": auc_hour(smooth(c)[m], y[m] == 2, hour[m])})
            # ana protokoldeki ölçek: yuva k'nin ortalama/std'si DİĞER evlerden
            z = []
            for k, hub in enumerate(hubs_of(h)):
                o = [A[g][1][mod, name, hubs_of(g)[k]] for g in homes if g != h and k < len(hubs_of(g))]
                o = np.concatenate(o); z.append((S[mod, name, hub] - np.nanmean(o)) / max(np.nanstd(o), 1e-6))
            z = np.array(z); g = np.where(np.isnan(z).all(0), np.nan, np.nanmax(np.where(np.isnan(z), -np.inf, z), 0))
            scale.append({"ev": h, "sinyal": name, "hub ölçeği": auc_hour(smooth(c), y > 0, hour),
                          "diğer evlerin ölçeği": auc_hour(smooth(g), y > 0, hour)})
    f = lambda v: f"{v:.2f}"
    W, Z, C, K = map(pd.DataFrame, (win, two, scale, cov))
    for n, t in [("pencere", W), ("bir_iki", Z), ("olcek", C), ("kapsama", K)]:
        t.to_csv(RES / f"{n}.csv", index=False, float_format="%.4f")
    print("\nPencere uzunluğu → saat-içi AUC (6 ev ort.):"); print(W.groupby(["sinyal", "dk"])["auc"].mean().unstack().to_string(float_format=f))
    print("\nPencere 30 dk, en kötü ev:"); print(W[W.dk == 30].groupby("sinyal")["auc"].min().to_string(float_format=f))
    print("\n1 kişi / 2+ kişi saat-içi AUC:"); print(Z.pivot(index="sinyal", columns="ev", values="30dk").assign(ort=lambda t: t.mean(axis=1)).to_string(float_format=f))
    print("\nÖlçekleme (30 dk):"); print(C.groupby("sinyal")[["hub ölçeği", "diğer evlerin ölçeği"]].mean().to_string(float_format=f))
    print("\nKapsama:"); print(K.to_string(index=False, float_format=f))


def shortcut():
    """Ev kısayolu (G-41): sensöre hiç bakmadan yalnız "hangi ev" (ya da "hangi ev + saat") bilinse eğitim kaybı kaça iner?
    Model eğitilmez, yalnız sayım: her grupta en iyi sabit olasılık = o grubun ağırlıklı sınıf payı. Kayıp ve sınıf ağırlığı
    train.py ile aynı."""
    P = D.load(); m = P["meta"]; y = m["y"].to_numpy(); home = m["home"].astype(str).to_numpy()
    def ce(key, y, w):
        t = pd.crosstab(key, y).reindex(columns=[0, 1, 2], fill_value=0).to_numpy() * w
        q = t / t.sum(1, keepdims=True)
        return -(t * np.log(np.where(q > 0, q, 1))).sum() / t.sum()
    rows = []
    for k in range(D.N_FOLDS):
        tr = D.split(m, k)[0]
        w = len(tr) / (3 * np.bincount(y[tr], minlength=3))
        eh = np.char.add(home[tr], m["hour"].astype(str).to_numpy()[tr].astype(str))
        rows.append({"kat": k, "bilgisiz": np.log(3), "yalniz_ev": ce(home[tr], y[tr], w), "ev_saat": ce(eh, y[tr], w)})
    R = pd.DataFrame(rows)
    assert (R["yalniz_ev"] <= R["bilgisiz"] + 1e-9).all() and (R["ev_saat"] <= R["yalniz_ev"] + 1e-9).all()
    R.to_csv(RES / "ev_kisayolu.csv", index=False, float_format="%.4f"); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    y = np.r_[np.zeros(100), np.ones(100)].astype(bool)           # öz-test
    assert auc(np.arange(200.), y) == 1 and abs(auc(np.zeros(200), y) - .5) < 1e-9
    ts = pd.Series(pd.date_range("2020-01-01", periods=5000, freq="min")); o = np.random.default_rng(0).random(5000).round() > 0
    o = np.repeat(o[:100], 50); x = np.roll(o.astype(float), 20)
    assert lag_scan(x, o, ts.dt.hour.to_numpy(), ts, np.arange(-60, 61, 10)).argmax() == 8
    RES.mkdir(parents=True, exist_ok=True)
    shortcut() if "--shortcut" in sys.argv else deep(D.load()) if "--deep" in sys.argv else main()
