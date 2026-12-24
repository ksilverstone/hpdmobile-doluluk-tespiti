"""Eğitimsiz girdi denetimi (G-52): saat gibi atlanmış ya da yanlış verilmiş başka bilgi var mı?

    python src/input_audit.py        (Mac'te < 1 dk; ağ eğitmez, context_check.py'nin sayım tablosunu kullanır)

1) Saat damgası: ışık gün doğumuyla mı artıyor?  2) Ortam sinyali modele hangi biçimde verilmeli: ham mı, evin son
24 saatine göre mi?  3) Hiç kullanılmayan bilgiler (hafta sonu, karanlık, etkinlikten beri geçen süre…) skoru artırıyor mu?
Sınır: test evlerinin etiketleriyle bakıldı → tarama sonucudur, kanıt değildir; çok sayıda aday denendi.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import context_check as C  # noqa: E402
import data as D  # noqa: E402
import signal_check as SC  # noqa: E402
from build import ENV_COLS  # noqa: E402


def raw_signals(A):
    """Ev başına dakikalık tablo: ortam = kutuların ham medyanı; ses/hareket = context_check sinyalleri (kutu ölçekli)."""
    P = D.load(); row, home = P["meta"]["row"].to_numpy(), P["meta"]["home"].astype(str).to_numpy()
    R = {}
    for h, d in A.items():
        e = pd.DataFrame(P["env"][row[home == h]].astype("float64").reshape(-1, 25))
        R[h] = pd.DataFrame({c: e[[k * 5 + j for k in range(5)]].median(axis=1) for j, c in enumerate(ENV_COLS)})
        R[h]["ses"], R[h]["hareket"] = d[C.SIG["ses"]].to_numpy(), d[C.SIG["hareket"]].to_numpy()
        R[h].index = pd.DatetimeIndex(d["ts"])
    return R


def relative(R, cols, win="24h", L=30):
    """(son L dk ortalaması − son 24 saatin ortalaması) / son 24 saatin std'si. Sabit formül, yalnız geçmişe bakar."""
    o = {}
    for h, d in R.items():
        x = d[cols]; r = x.rolling(win, min_periods=60)
        z = (x.rolling(L, min_periods=1).mean() - r.mean()) / r.std().clip(lower=1e-3)
        o[h] = z.clip(-10, 10).fillna(0).mean(axis=1).to_numpy()
    return o


def absolute(R, cols, L=30):
    """Aynı sinyal, bütün evlerde ortak ölçekle (modellerin bugüne kadar gördüğü biçim)."""
    a = pd.concat([d[cols] for d in R.values()]); mu, sd = a.mean(), a.std()
    return {h: ((d[cols].rolling(L, min_periods=1).mean() - mu) / sd).fillna(0).mean(axis=1).to_numpy() for h, d in R.items()}


def with_extra(A, Y, lv, extra, n):
    """saat × ses+hareket tablosuna bir bilgi daha ekle: olasılık × P(ek bilgi | sınıf), eğitim evlerinden sayılır."""
    out = []
    for k, hs in enumerate(C.FOLDS):
        P, prior = C.table(A, Y, k, lv, True); T = 0
        for h in C.HOMES:
            if h not in hs and h != D.VAL_HOME[k]:
                t = np.zeros((n, 3)); np.add.at(t, (extra[h], Y[h]), 1); T = T + t / len(Y[h])
        E = T / T.sum(0) + 1e-6
        u = np.unique(np.concatenate([(h + A[h]["ts"].dt.strftime("%m%d")).to_numpy(str) for h in hs]), return_inverse=True)[1]
        M = np.zeros((u.max() + 1, 3, 3))
        np.add.at(M, (u, np.concatenate([Y[h] for h in hs]), np.concatenate([(P[h] / prior * E[extra[h]]).argmax(1) for h in hs])), 1)
        out.append(M)
    return out


def main():
    A = C.load(); Y = {h: d["y"].to_numpy().astype(int) for h, d in A.items()}; R = raw_signals(A)
    print("1) Işık, saat 0–23 (ev içinde 0–9) ve eCO2'nin 400 ppm tabanında takılı payı")
    for h, d in A.items():
        g = d.groupby("hour")["ortam_light_lux"].mean(); g = (g - g.min()) / (g.max() - g.min())
        print(" ", h, d["ts"].min().date(), " ".join(f"{v * 9:.0f}" for v in g), f"taban {(R[h]['co2eq_ppm'] <= 400).mean():.2f}")
    rows, ref = [], C.confusions(A, Y, None, True)
    def add(part, name, X, base):
        f, f0 = C.folds(X), C.folds(base); lo, hi = C.boot(X, base)
        rows.append({"bölüm": part, "girdi": name, "ort": f.mean(), "fark": f.mean() - f0.mean(), "ga_alt": lo, "ga_ust": hi, "artan_kat": int((f > f0).sum())})
    for name, cols in [("sıcaklık", ["temp_c"]), ("eCO2+TVOC", ["co2eq_ppm", "tvoc_ppb"]), ("nem", ["rh_percent"]), ("ışık", ["light_lux"]),
                       ("ses+hareket", ["ses", "hareket"]), ("ses+hareket+sıcaklık", ["ses", "hareket", "temp_c"])]:
        for kind, fn in (("ham", absolute), ("son 24 saate göre", relative)):
            add("saat+ortam (yalnız saate göre fark)", f"{name}, {kind}", C.confusions(A, Y, fn(R, cols), True), ref)
    lv = C.level(A, ["ses", "hareket"], 30); base = C.confusions(A, Y, lv, True)
    bins = lambda c: {h: np.minimum((d[c].expanding(min_periods=60).rank(pct=True).fillna(.5) * 5).astype(int), 4).to_numpy() for h, d in A.items()}
    act, idx = {h: (bins(C.SIG["ses"])[h] >= 4) | (bins(C.SIG["hareket"])[h] >= 4) for h in A}, {h: np.arange(len(d)) for h, d in A.items()}
    extra = {"hafta sonu × gündüz": ({h: ((d["ts"].dt.dayofweek >= 5) * 2 + d["hour"].between(8, 17)).astype(int).to_numpy() for h, d in A.items()}, 4),
             "karesiz (karanlık)": ({h: d["karesiz"].astype(int).to_numpy() for h, d in A.items()}, 2),
             "görüntü parlaklığı": (bins("görüntü_parlaklık"), 5), "nem": (bins("ortam_rh_percent"), 5),
             "eCO2": (bins("ortam_co2eq_ppm"), 5), "TVOC": (bins("ortam_tvoc_ppb"), 5), "sıcaklık": (bins("ortam_temp_c"), 5),
             "son etkinlikten beri süre": ({h: np.digitize(idx[h] - np.maximum.accumulate(np.where(act[h], idx[h], -1)), [1, 5, 15, 45, 120]) for h in A}, 6)}
    for name, (e, n) in extra.items():
        add("saat+ses+hareket'e ek bilgi", name, with_extra(A, Y, lv, e, n), base)
    T = pd.DataFrame(rows); T.to_csv(SC.RES / "girdi_denetimi.csv", index=False, float_format="%.4f")
    print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ix = pd.date_range("2020-01-01", periods=600, freq="min")          # öz-test: göreli değer geleceğe bakmaz, sabit kaymadan etkilenmez
    x = pd.DataFrame({"a": np.random.default_rng(0).random(600)}, index=ix); y = x.copy(); y.iloc[400:] = 50
    a, b, c = (relative({"h": v}, ["a"])["h"] for v in (x, y, x + 7))
    assert np.allclose(a[:400], b[:400]) and np.allclose(a, c)
    main()
