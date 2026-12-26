"""İstatistik testleri (yönerge R§9): modeller arasındaki fark gerçek mi, yoksa günlerin şansı mı?

    RESULTS_DIR=results/P3 python src/stats.py          → results/P3/stats.csv (+ ekran tablosu)
    RESULTS_DIR=results/P3 python src/stats.py --calib  iki p'nin yanlış alarm oranı, gerçek hata yapısıyla (~1 dk)
    python src/stats.py --check                         sahte veriyle öz-denetim (~1 dk)

Girdi yalnız kayıtlı test tahminleridir (oof/<model>.csv); model çalıştırılmaz. baseline_lr_hour.csv P2/oof'tan alınır
(öğrenme düzeninden bağımsız, P3'te yeniden üretilmedi). Dört araç:

1) Eşleştirilmiş blok bootstrap (2000 tekrar). Komşu dakikalar neredeyse aynıdır, bağımsız sayılamaz. Bu yüzden satırlar
   değil BÜTÜN GÜNLER yeniden çekilir: her evin günlerinden, aynı sayıda gün, yerine koyarak. İki model aynı günlerle
   ölçülür, fark her tekrarda yeniden hesaplanır. Farkların ortadaki %95'i güven aralığıdır.
2) Gün takas testi (eşleştirilmiş permütasyon, 2000 tekrar) → p. "İki model aynı" doğruysa bir günün tahminlerini iki
   model arasında değiş tokuş etmek bir şey bozmaz. Rastgele günler takas edilir; p = bu takaslarda en az gördüğümüz
   kadar büyük bir farkın çıkma oranı. Karar p'si budur (G-55'te, gerçek farklar görülmeden seçildi).
   Sonradan görülen kusuru (G-56): iki modelin hata türleri çok farklıysa test fazla temkinlidir (yanlış alarm %5 yerine
   ~%1), yani gerçek bir farkı kaçırabilir. Bootstrap ise biraz gevşektir (%6–8). Bu yüzden p_boot sütunu da verilir;
   ikisi ayrışırsa sonuç "yönteme bağlı" yazılır. Ölçüm: --calib.
3) McNemar: aynı örnekte "biri doğru, öteki yanlış" sayılarını (b, c) karşılaştırır. Klasik hali bağımsız örnek ister;
   bizde bu şart sağlanmaz ve p yapay olarak küçülür. Yanına gün bazında kümelenmiş hali yazılır. İkisi de keşifseldir.
4) Holm: aynı ailede birden çok test yapılınca şansa 'anlamlı' çıkma riskini düzeltir.

Ana ölçü: 5 katın Macro-F1 ortalamasının farkı (G-47, G-49 ile aynı). Birleşik (pooled) fark ayrı sütundadır.
Sınır: günler yeniden çekilir, EVLER değil. Sonuç "bu 6 evin başka günleri" için geçerlidir; yeni evlere ve başka
eğitim tekrarlarına (seed) genellenmez. artan_kat sütunu bu yüzden her satırda verilir.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest, norm

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import evaluate as E  # noqa: E402

B, T = 2000, "img+env+aud"
BEST_UNI, BEST_FUSION = "env_tcn", f"late-{T}"   # doğrulama skoru en yüksek olanlar (G-49); test skoruna bakılmadı
INTER, GATED, FIXED, CONCAT = (f"fuse_{k}-{T}" for k in ("intermediate", "gated", "gated_fixed", "concat"))
# Karşılaştırma listesi: (aile, ad, A, B); fark = A − B. "ana" ailesi test sonuçları görülmeden yazıldı
# (FINAL_YOL_HARITASI Faz 5, 2026-12-19), A1 ve A5 G-47'de (füzyon koşularından önce). "saat" sonradan eklendi → keşifsel.
PAIRS = [
    ("ana", "H1 best fusion vs best unimodal", BEST_FUSION, BEST_UNI),
    ("ana", "early vs best unimodal", f"fuse_early-{T}", BEST_UNI),
    ("ana", "intermediate vs best unimodal", INTER, BEST_UNI),
    ("ana", "gated vs best unimodal", GATED, BEST_UNI),
    ("ana", "A2 cross-attention vs concat", INTER, CONCAT),
    ("ana", "A3 learned vs fixed gate", GATED, FIXED),
    ("A1", "all vs env+audio", GATED, "fuse_gated-env+aud"),
    ("A1", "all vs image+audio", GATED, "fuse_gated-img+aud"),
    ("A1", "all vs image+env", GATED, "fuse_gated-img+env"),
    ("A1", "all vs image only", GATED, "img:best"),
    ("A1", "all vs env only", GATED, "env:best"),
    ("A1", "all vs audio only", GATED, "aud:best"),
    ("A5", "late tuned vs equal weights", BEST_FUSION, f"late_fixed-{T}"),
    ("saat", "best fusion vs hour only", BEST_FUSION, "baseline_lr_hour"),
    ("saat", "best unimodal vs hour only", BEST_UNI, "baseline_lr_hour"),
]


def read(m):
    """Modelin test tahminleri, (fold, sample_id) sırasında. 'env:best' = her katta füzyonların kullandığı kodlayıcının
    teklisi."""
    def one(n):
        return pd.read_csv(E.RES / "oof" / f"{n}.csv", usecols=["sample_id", "group_id", "fold", "y_true", "y_pred"])
    if m.endswith(":best"):
        mod = m.split(":")[0]
        enc = json.loads((E.RES / "runs" / f"late-{T}.alpha.json").read_text())["encoders_per_fold"]
        d = {a: one(f"{mod}_{a}") for a in {v[mod] for v in enc.values()}}
        x = pd.concat([d[v[mod]][d[v[mod]]["fold"] == int(k)] for k, v in enc.items()])
    else:
        x = one(m)
    return x.sort_values(["fold", "sample_id"]).reset_index(drop=True)


def blocks(d, ts, days=1):
    """Satır başına blok numarası ve blok tablosu (kat, ev). Blok = bir evin `days` ardışık takvim günü."""
    day = ts.dt.normalize()
    n = (day - day.groupby(d["group_id"]).transform("min")).dt.days // days
    g = pd.DataFrame({"fold": d["fold"], "home": d["group_id"], "n": n})
    code = g.groupby(["fold", "home", "n"], sort=True).ngroup().to_numpy()
    return code, g.assign(b=code).drop_duplicates("b").sort_values("b")[["fold", "home"]].reset_index(drop=True)


def confusion(y, pred, code, n):
    """Blok başına karışıklık matrisi [blok, gerçek, tahmin]. Bootstrap satırlar yerine bunları toplar: hızlı ve aynı sonuç."""
    return np.bincount(code * 9 + y * 3 + pred, minlength=n * 9).reshape(n, 3, 3).astype("float64")


def f1(C, lab):
    """Karışıklık matrisinden Macro-F1; lab = o katta sayılan sınıflar (E.metrics ile aynı ≥ %1 kuralı)."""
    d = np.diagonal(C, axis1=-2, axis2=-1)
    return (2 * d / np.maximum(C.sum(-1) + C.sum(-2), 1))[..., lab].mean(-1)


def score(C, bl, W=None):
    """(kat başına Macro-F1 [..., 5], birleşik Macro-F1). W: [tekrar, blok] kaç kez çekildiği; None = asıl veri."""
    W = np.ones((1, len(C))) if W is None else W
    F, tot = [], 0
    for k in sorted(bl["fold"].unique()):
        i = (bl["fold"] == k).to_numpy()
        p = C[i].sum((0, 2)); lab = np.flatnonzero(p / p.sum() >= .01)
        S = np.tensordot(W[:, i], C[i], 1); tot = tot + S
        F.append(f1(S, lab))
    return np.stack(F, -1), f1(tot, [0, 1, 2])


def draw(bl, rng, b=B):
    """Yeniden çekim ağırlıkları: her evin blokları kendi içinde, yerine koyarak. Evlerin kendisi sabit kalır."""
    W = np.zeros((b, len(bl)))
    for _, i in bl.groupby("home").groups.items():
        W[:, i] = rng.multinomial(len(i), np.ones(len(i)) / len(i), b)
    return W


def p_swap(Ca, Cb, bl, rng, b=B):
    """Gün takas testinin iki yönlü p'si. +1: asıl veri de bir takas sayılır, p hiçbir zaman tam 0 olmaz."""
    s = rng.integers(0, 2, (b, len(bl))).astype(float)
    C, bb = np.concatenate([Ca, Cb]), pd.concat([bl, bl], ignore_index=True)
    fold_mean = lambda w: score(C, bb, w)[0].mean(-1)
    d = fold_mean(np.concatenate([s, 1 - s], 1)) - fold_mean(np.concatenate([1 - s, s], 1))
    obs = (score(Ca, bl)[0] - score(Cb, bl)[0]).mean()
    return ((np.abs(d) >= abs(obs) - 1e-12).sum() + 1) / (b + 1)


def p_boot(d):
    """Bootstrap farklarından iki yönlü p: farkın 0'ın öbür tarafına düşme sıklığı × 2 (duyarlılık sütunu)."""
    return min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))


def mcnemar(ok_a, ok_b, code, n):
    """b = yalnız A doğru, c = yalnız B doğru. Klasik (kesin binom) p ve gün kümeli p: z = Σd / √Σd², d = günün b − c'si."""
    x, y = ok_a & ~ok_b, ~ok_a & ok_b
    b, c = int(x.sum()), int(y.sum())
    d = np.bincount(code, x.astype(float) - y, n)
    z = d.sum() / max(np.sqrt((d ** 2).sum()), 1e-12)
    return b, c, binomtest(b, b + c).pvalue if b + c else 1.0, float(2 * norm.sf(abs(z)))


def holm(p):
    """Holm düzeltmesi: en küçük p test sayısıyla, sonraki bir eksiğiyle… çarpılır; sıra bozulmaz, 1'i aşmaz."""
    p = np.asarray(p, float); o = np.argsort(p); r = np.empty(len(p))
    r[o] = np.minimum(np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))), 1)
    return r


def compare(a, b, ts, seed=0):
    """İki modelin tahmin tablosu → tek satırlık sonuç."""
    keys = ["fold", "sample_id", "y_true"]
    assert (a[keys].to_numpy() == b[keys].to_numpy()).all(), "iki modelin satırları eşleşmiyor"
    y, out = a["y_true"].to_numpy(), {}
    for days in (1, 3):                      # 3 günlük blok: günler arası bağımlılığa karşı duyarlılık denetimi
        code, bl = blocks(a, ts, days)
        Ca, Cb = (confusion(y, m["y_pred"].to_numpy(), code, len(bl)) for m in (a, b))
        W = draw(bl, np.random.default_rng(seed))
        (Fa, Pa), (Fb, Pb) = score(Ca, bl, W), score(Cb, bl, W)
        d = Fa.mean(-1) - Fb.mean(-1)
        lo, hi = np.quantile(d, [.025, .975])
        if days == 3:
            out |= {"ci3_low": lo, "ci3_high": hi}
            continue
        (fa, pa), (fb, pb) = score(Ca, bl), score(Cb, bl)
        q = np.quantile(Pa - Pb, [.025, .975])
        n10, n01, p_mc, p_cl = mcnemar(a["y_pred"].to_numpy() == y, b["y_pred"].to_numpy() == y, code, len(bl))
        out = {"f1_A": fa.mean(), "f1_B": fb.mean(), "delta": fa.mean() - fb.mean(), "ci_low": lo, "ci_high": hi, "p": p_swap(Ca, Cb, bl, np.random.default_rng(seed)), "p_boot": p_boot(d),
               "delta_sd_folds": (fa - fb)[0].std(ddof=1), "folds_up": int(((fa - fb)[0] > 0).sum()),
               "delta_pooled": (pa - pb)[0], "pooled_low": q[0], "pooled_high": q[1],
               "mcnemar_b": n10, "mcnemar_c": n01, "odds_ratio": n10 / max(n01, 1), "p_mcnemar_naive": p_mc, "p_mcnemar_day": p_cl,
               "n_windows": len(y), "n_days": len(bl)}
    return out


def times():
    return pd.read_parquet(D.PACK / "meta.parquet", columns=["sample_id", "ts"]).set_index("sample_id")["ts"]


def calibrate(only=("H1 best", "gated vs", "A2", "A3", "all vs env+audio", "all vs image+audio"), n=250, b=300):
    """Gerçekte fark YOKKEN testler ne sıklıkta 'fark var' diyor? Gerçek iki model alınır; düşük skorlunun hatalarının küçük
    bir payı düzeltilerek skorları eşitlenir (hata türleri farklı kalır). Bu günlerden n yeni veri seti çekilip sınanır."""
    rng = np.random.default_rng(0)
    for _, name, a, b_ in PAIRS:
        if not name.startswith(only):
            continue
        A, Bm = read(a), read(b_)
        code, bl = blocks(A, pd.Series(times().loc[A["sample_id"]].to_numpy()))
        lo, hi = sorted((confusion(A["y_true"].to_numpy(), m["y_pred"].to_numpy(), code, len(bl)) for m in (A, Bm)),
                        key=lambda C: score(C, bl)[0].mean())
        fix = lambda t: (1 - t) * lo + t * lo.sum(-1, keepdims=True) * np.eye(3)
        eq = fix(brentq(lambda t: score(fix(t), bl)[0].mean() - score(hi, bl)[0].mean(), 0, 1))
        hit = np.zeros(2)
        for _ in range(n):
            ix = np.empty(len(bl), int)
            for g in bl.groupby("home").groups.values():
                ix[g] = rng.choice(g, len(g))
            W = draw(bl, rng, b)
            d = score(eq[ix], bl, W)[0].mean(-1) - score(hi[ix], bl, W)[0].mean(-1)
            hit += [p_swap(eq[ix], hi[ix], bl, rng, b) < .05, p_boot(d) < .05]
        print(f"{name:34} yanlış alarm (hedef 0,05): gün takas {hit[0] / n:.3f}  bootstrap {hit[1] / n:.3f}")


def main():
    meta = times()
    M = {m: read(m) for m in dict.fromkeys(m for _, _, a, b in PAIRS for m in (a, b))}
    for m, d in M.items():                   # her test penceresi her modelde tam bir kez tahmin edilmiş olmalı
        assert len(d) == len(meta) and d["sample_id"].is_unique, f"{m}: {len(d)} satır, {len(meta)} olmalı"
    ts = pd.Series(meta.loc[M[BEST_UNI]["sample_id"]].to_numpy())
    S = pd.DataFrame([{"family": f, "comparison": n, "A": a, "B": b, **compare(M[a], M[b], ts)} for f, n, a, b in PAIRS])
    S.insert(S.columns.get_loc("p") + 1, "p_holm", S.groupby("family")["p"].transform(holm))
    S.insert(S.columns.get_loc("p_boot") + 1, "p_boot_holm", S.groupby("family")["p_boot"].transform(holm))
    S.to_csv(E.RES / "stats.csv", index=False, float_format="%.5g")
    show = ["family", "comparison", "f1_A", "f1_B", "delta", "ci_low", "ci_high", "p", "p_holm", "p_boot", "p_boot_holm", "folds_up", "ci3_low", "ci3_high",
            "delta_pooled", "odds_ratio", "p_mcnemar_day"]
    print(S[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return S


def check():
    rng = np.random.default_rng(0)
    assert np.allclose(holm([.01, .04, .03, .005]), [.03, .06, .06, .02]) and np.allclose(holm([.5, .9]), [1, 1])
    # gerçek ev/gün düzeniyle sahte tablo
    m = pd.read_parquet(D.PACK / "meta.parquet", columns=["sample_id", "home", "fold", "ts", "y"]).sort_values(["fold", "sample_id"]).reset_index(drop=True)
    d = pd.DataFrame({"sample_id": m["sample_id"], "group_id": m["home"], "fold": m["fold"], "y_true": m["y"].astype(int)})
    y, ts = d["y_true"].to_numpy(), m["ts"]
    code, bl = blocks(d, ts)
    assert (d.assign(c=code, g=ts.dt.date).groupby("c")[["group_id", "g"]].nunique() == 1).all().all()
    fake = lambda acc: np.where(rng.random(len(y)) < acc, y, rng.integers(0, 3, len(y)))
    a, b = d.assign(y_pred=fake(.45)), d.assign(y_pred=fake(.3))
    # 1) blok toplamından gelen skor, sklearn ile satırlardan hesaplanan skorla aynı
    F, P = score(confusion(y, a["y_pred"].to_numpy(), code, len(bl)), bl)
    one = lambda i: E.metrics(y[i], np.eye(3)[a["y_pred"].to_numpy()[i]])["macro_f1"]
    assert np.allclose(F[0], [one((d["fold"] == k).to_numpy()) for k in range(5)]) and np.isclose(P[0], one(slice(None)))
    # 2) ağırlıklı toplam = günleri gerçekten kopyalayıp yeniden hesaplamak
    w = draw(bl, rng, 1); ix = np.repeat(np.arange(len(y)), w[0].astype(int)[code]); k0 = ix[(d["fold"].to_numpy() == 0)[ix]]
    assert np.isclose(score(confusion(y, a["y_pred"].to_numpy(), code, len(bl)), bl, w)[0][0, 0], one(k0))
    assert (pd.DataFrame(w.T).groupby(bl["home"]).sum()[0] == bl.groupby("home").size()).all()
    # 3) aynı model → fark 0, p = 1; belirgin iyi model → yakalanır; yön doğru
    r = compare(a, a, ts); assert r["delta"] == 0 and r["p"] == 1 and r["p_mcnemar_day"] == 1
    r = compare(a, b, ts); assert r["delta"] > 0 and r["ci_low"] > 0 and r["p"] < .01 and r["folds_up"] == 5 and r["odds_ratio"] > 1
    assert np.isclose(compare(b, a, ts)["delta"], -r["delta"])
    # 4) yanlış alarm oranı: iki model eşit iyi, ama hataları gün boyu sürüyor (gerçekteki gibi). Yaklaşık %5 olmalı.
    n, hit, naive = 300, 0, 0
    size = np.bincount(code)
    for s in range(n):
        C = []
        for _ in range(2):                   # her gün için ayrı isabet oranı; iki modelin ortalaması aynı
            q = np.clip(rng.normal(.45, .2, len(bl)), .02, .98)
            Y = np.stack([np.bincount(code, y == c, len(bl)) for c in range(3)], 1)
            K = Y[:, :, None] * ((1 - q)[:, None, None] / 2 * (1 - np.eye(3)) + q[:, None, None] * np.eye(3))
            C.append((K, q))
        hit += p_swap(C[0][0], C[1][0], bl, rng, 300) < .05
        x, z = ((size * p * (1 - o)).sum() for p, o in ((C[0][1], C[1][1]), (C[1][1], C[0][1])))
        naive += binomtest(round(x), round(x + z)).pvalue < .05
    print(f"yanlış alarm oranı (olması gereken 0,05): gün takas testi {hit / n:.3f}, klasik McNemar {naive / n:.3f}")
    assert .02 <= hit / n <= .08 and naive / n > .5
    print("stats --check ok")


if __name__ == "__main__":
    {"--check": check, "--calib": calibrate}.get(sys.argv[1] if sys.argv[1:] else "", main)()
