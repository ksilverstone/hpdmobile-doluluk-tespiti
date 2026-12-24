"""Eğitimsiz bağlam incelemesi (G-50): modellere vermediğimiz "günün saati" ve "son 30 dakika" ne kadar bilgi taşıyor?

    python src/context_check.py      (Mac'te < 1 dk; ilk çalıştırma sinyalleri çıkardığı için birkaç dakika)

Yöntem yalnız sayım: eğitim evlerinde "şu saat diliminde, sensör şu düzeydeyken evde 0/1/2+ kişi olma payı" tablosu
çıkarılır, test evine uygulanır. Ağ yok, ayar araması yok. Katlar P3 ile aynı; doğrulama evi tabloya girmez.
Sensör düzeyi = ses (en yüksek) ve hareketin (kare farkı) son L dakikadaki ortalaması, evin O ANA KADARKİ kendi
geçmişine göre yüzdelik sırası (etiket ve gelecek kullanılmaz).
Sınır: tablo biçimi test evlerinin etiketleri görüldükten sonra seçildi → keşif sonucudur, ana sonuç değildir.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import signal_check as SC  # noqa: E402

HOMES = ["H1", "H2", "H3", "H4", "H5", "H6"]
FOLDS = [["H1"], ["H3"], ["H4"], ["H5"], ["H2", "H6"]]
LABS = [[0, 1, 2]] * 4 + [[0, 1]]            # kat 4'te 2+ yok (evaluate.py ile aynı kural)
CACHE = D.ROOT / "data" / "interim" / "sinyal"
SIG = {"ses": "ses_maks", "hareket": "görüntü_kare farkı", "sıcaklık": "ortam_temp_c"}
Q = 5                                        # sensör düzeyi kaç dilime bölünür


def load():
    """Ev başına dakikalık sinyal tablosu (hub'ların en yükseği). Bir kez çıkarılır, sonra diskten okunur."""
    CACHE.mkdir(parents=True, exist_ok=True)
    A, P = {}, None
    for h in HOMES:
        f = CACHE / f"{h}.parquet"
        if not f.exists():
            P = P or D.load()
            d, S = SC.signals(P, h)
            for mod, n in dict.fromkeys((a, b) for a, b, _ in S):
                c = SC.combine(S, mod, n, np.ones(len(d), bool))
                d[f"{mod}_{n}"] = np.nan if c is None else c
            d.to_parquet(f)
        A[h] = pd.read_parquet(f)
    return A


def level(A, sig, L):
    """Sensör düzeyi 0–1: son L dakikanın ortalaması → evin o ana kadarki geçmişinde yüzdelik sıra."""
    return {h: pd.DataFrame({s: d[SIG[s]].rolling(L, min_periods=1).mean() for s in sig})
            .expanding(min_periods=60).rank(pct=True).fillna(.5).mean(axis=1).to_numpy() for h, d in A.items()}


def macro_f1(C, lab):
    """Karışıklık matrisinden Macro-F1 (son iki eksen: gerçek × tahmin)."""
    d = np.diagonal(C, axis1=-2, axis2=-1)
    return (2 * d / np.maximum(C.sum(-1) + C.sum(-2), 1))[..., lab].mean(-1)


def table(A, Y, k, lv, hour, K=3):
    """Kat k: eğitim evlerinden (eşit ağırlık) sayım tablosu → test evlerinin olasılıkları ve eğitim sınıf payı."""
    tr = [h for h in HOMES if h not in FOLDS[k] and h != D.VAL_HOME[k]]
    edges = np.quantile(np.concatenate([lv[h] for h in tr]), np.linspace(0, 1, Q + 1)[1:-1]) if lv else None
    key = lambda h: (A[h]["hour"].to_numpy() // 3 if hour else 0) * Q + (np.searchsorted(edges, lv[h]) if lv else np.zeros(len(A[h]), int))
    T = 0
    for h in tr:
        t = np.zeros((8 * Q, K)); np.add.at(t, (key(h), Y[h]), 1); T = T + t / len(A[h])
    prior = T.sum(0) / T.sum()
    P = (T + 1e-3 * prior) / (T.sum(1, keepdims=True) + 1e-3)
    return {h: P[key(h)] for h in FOLDS[k]}, prior


def confusions(A, Y, lv, hour):
    """Kat başına [gün, 3, 3] karışıklık matrisi (gün = bootstrap bloğu). Karar: olasılık / sınıf payı en yüksek sınıf."""
    out = []
    for k, hs in enumerate(FOLDS):
        P, prior = table(A, Y, k, lv, hour)
        day = np.concatenate([(h + A[h]["ts"].dt.strftime("%m%d")).to_numpy(str) for h in hs])
        u = np.unique(day, return_inverse=True)[1]
        C = np.zeros((u.max() + 1, 3, 3))
        np.add.at(C, (u, np.concatenate([Y[h] for h in hs]), np.concatenate([(P[h] / prior).argmax(1) for h in hs])), 1)
        out.append(C)
    return out


def folds(C):
    return np.array([macro_f1(c.sum(0), l) for c, l in zip(C, LABS)])


def boot(a, b, B=2000):
    """Kat ortalaması farkının %95 aralığı: her katta ev-günler iki modelde birlikte yeniden örneklenir."""
    rng, d = np.random.default_rng(0), np.zeros(B)
    for x, y, l in zip(a, b, LABS):
        w = rng.multinomial(len(x), np.ones(len(x)) / len(x), B)
        d += (macro_f1(np.tensordot(w, x, 1), l) - macro_f1(np.tensordot(w, y, 1), l)) / len(LABS)
    return np.quantile(d, [.025, .975])


def no_info(p, q, lab):
    """Etiketten habersiz tahminin beklenen Macro-F1'i: p gerçek sınıf payı, q tahmin payı. F1_c = 2pq/(p+q)."""
    return np.mean([2 * p[c] * q[c] / max(p[c] + q[c], 1e-12) for c in lab])


def main():
    A = load(); Y = {h: d["y"].to_numpy().astype(int) for h, d in A.items()}
    print("Bilgisiz tahminin Macro-F1'i (kat: hep 0 / hep 1 / hep 2+ / eşit olasılık / olabilecek en yüksek)")
    g = [(a, b, max(1 - a - b, 0)) for a in np.linspace(0, 1, 21) for b in np.linspace(0, 1 - a, 21)]
    for k, hs in enumerate(FOLDS):
        p = np.bincount(np.concatenate([Y[h] for h in hs]), minlength=3); p = p / p.sum()
        print(" ", k, " ".join(f"{no_info(p, q, LABS[k]):.3f}" for q in [*np.eye(3), np.ones(3) / 3]), f"{max(no_info(p, q, LABS[k]) for q in g):.3f}")
    M = {"yalnız saat": confusions(A, Y, None, True)}
    for L in (1, 30):
        for name, sig in [("ses", ["ses"]), ("hareket", ["hareket"]), ("ses+hareket", ["ses", "hareket"]), ("ses+hareket+sıcaklık", list(SIG))]:
            lv = level(A, sig, L)
            for hr in (False, True):
                M[f"{'saat+' if hr else ''}{name} {L} dk"] = confusions(A, Y, lv, hr)
    ref, rows = M["yalnız saat"], []
    for n, C in M.items():
        f, (lo, hi) = folds(C), boot(C, ref)
        rows.append({"girdi": n, **{f"kat{i}": v for i, v in enumerate(f)}, "ort": f.mean(), "saatten_fark": f.mean() - folds(ref).mean(), "ga_alt": lo, "ga_ust": hi})
    R = pd.DataFrame(rows); R.to_csv(SC.RES / "baglam.csv", index=False, float_format="%.4f")
    print("\n3 sınıf, hiç görülmemiş ev, Macro-F1:"); print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    B, lv, rows = {h: (y > 0).astype(int) for h, y in Y.items()}, level(A, ["ses", "hareket"], 30), []
    for k, hs in enumerate(FOLDS):
        P, prior = table(A, B, k, lv, True, 2)
        for h in hs:
            q, y = (P[h] / prior).argmax(1), B[h]
            rows.append({"ev": h, "auc": SC.auc(P[h][:, 1], y > 0), "dengeli_doğruluk": (q[y == 1].mean() + 1 - q[y == 0].mean()) / 2,
                         "doğruluk": (q == y).mean(), "hep_dolu_deseydik": y.mean()})
    V = pd.DataFrame(rows); V.to_csv(SC.RES / "baglam_var_yok.csv", index=False, float_format="%.4f")
    print("\nVar/yok (saat + ses+hareket 30 dk):"); print(V.to_string(index=False, float_format=lambda v: f"{v:.3f}")); print("ort", V.mean(numeric_only=True).round(3).to_dict())


if __name__ == "__main__":
    # öz-test: kusursuz matris = 1; bilgisiz formül gerçek rastgele tahminle aynı; düzey geleceğe bakmıyor
    assert macro_f1(np.eye(3) * 5, [0, 1, 2]) == 1
    r = np.random.default_rng(0); y, q = r.choice(3, 200000, p=[.2, .2, .6]), r.choice(3, 200000, p=[.4, .4, .2])
    C = np.zeros((3, 3)); np.add.at(C, (y, q), 1)
    assert abs(macro_f1(C, [0, 1, 2]) - no_info([.2, .2, .6], [.4, .4, .2], [0, 1, 2])) < .01
    x = pd.DataFrame({"ses_maks": r.random(300)}); x2 = x.copy(); x2.loc[200:] = 99
    assert np.array_equal(level({"H1": x}, ["ses"], 30)["H1"][:200], level({"H1": x2}, ["ses"], 30)["H1"][:200])
    main()
