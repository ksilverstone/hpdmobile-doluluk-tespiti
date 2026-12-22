"""Final deneylerinin veri katmanı: paket okuma, kat bölmesi, eğitimden öğrenilen normalizasyon, model girdileri.

Kural (yönerge R§2.2): ölçekleme istatistiği YALNIZ o katın eğitim örneklerinden hesaplanır; doğrulama ve test
örneklerine aynı (öğrenilmiş) dönüşüm uygulanır. Test evinin verisi istatistiğe hiç girmez.

Girdiler (bir örnek = ev × 10 sn pencere, 5 hub yuvası):
    görüntü  [5, 32, 32]  kare / 255, sonra eğitim ortalaması/std'si ile ölçek; boş yuva 0 + maske
    ortam    [180, 25]    son 30 dk (yalnız geçmiş), 5 hub × 5 sensör; eksik/başka güne taşan adım 0 + maske
    ses      [5, 800]     log1p zarf, eğitimden kanal ortalaması/std'si; boş yuva 0 + maske
Elle özellikler (features): referans modeller ve early fusion için düşük seviye özet (R§4.1).
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data" / "pack"
ENV_LEN = 180  # 180 × 10 sn = 30 dk geçmiş
N_FOLDS = 5
HIST = 30  # dakika: G-39 denemesinde ses ve görüntü geçmişi (ortam penceresiyle aynı uzunluk)
# Teşhis deneyi seçimi (G-36). Boş = ana protokol (değişmedi).
#   same     : eğitim ve test AYNI evlerden, test her evin son %20'si → "model tanıdığı evde öğrenebiliyor mu?"
#   homenorm : ana bölme, ama her ev kendi ortalama/std'siyle ölçeklenir (etiket kullanılmaz)
#   hist     : ana bölme ve ölçek, ama ses ve görüntü de son 30 dk'yı görür (G-39, src/pack_hist.py)
#   p3       : ana protokolün düzeltilmiş hali = p3a eğitim takvimi + 4 öğrenme hızı (G-45). Veri/bölme aynı.
#   p3a/b/c  : eğitim düzeni düzeltmesi (G-42, src/train.py). Veri, bölme ve ölçek ana protokolle aynıdır.
PROTO = os.environ.get("PROTO", "")
assert PROTO in ("", "same", "homenorm", "hist", "p3a", "p3b", "p3c", "p3"), PROTO


def load(pack=PACK):
    """Paketi açar. Büyük diziler mmap: yalnız istenen satırlar diskten okunur (8 GB RAM'de de çalışır)."""
    pack = Path(pack)
    P = {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in
         ["img", "img_mask", "aud", "aud_mask", "env", "env_ts", "env_home"]}
    P["meta"] = pd.read_parquet(pack / "meta.parquet")
    if PROTO == "hist":
        P |= {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in ["img_hist", "img_hist_mask"]}
        P["aud_stat"] = np.load(pack / "aud_stat.npy")
        P["min_ts"] = P["meta"]["ts"].to_numpy().astype("datetime64[s]").astype("int64")
        P["min_home"] = home_code(P, np.arange(len(P["meta"])))
    return P


# İç doğrulama = eğitimde olmayan AYRI BİR EV (grup bazlı iç bölme, R§2.3 "kişi/oturum → GroupKFold").
# Neden: ilk denemede (env_tcn, kat 0) aynı evlerin son %20'siyle doğrulama F1 0,65, yeni evdeki test F1 0,29–0,39 çıktı.
# Aynı evden doğrulama, modelin "bu evi tanıma" becerisini ölçüyor; HP ve early stopping seçimi de buna göre kayıyor.
# Testte sorulan soru "hiç görmediği evde çalışır mı?" olduğu için doğrulama da hiç görülmemiş bir evden gelmeli.
# H5 seçildi: üç sınıfı da dengeli içeren (bkz. veri_ozeti) en küçük çok kişilik ev → eğitimden en az veri alır.
# H5 testteyken (kat 3) yerine H4 (aynı gerekçe, ikinci en küçük çok kişilik ev).
VAL_HOME = {0: "H5", 1: "H5", 2: "H5", 3: "H4", 4: "H5"}


def split_same(meta, gap_h=6):
    """Teşhis T1: her evin zaman sırası → eğitim | 6 sa boşluk | doğrulama | 6 sa boşluk | test (evin son %20'si).
    Test = pack'teki part=="val" satırları. Doğrulama, kalan sürenin son %20'si. Boşluk: komşu pencereler neredeyse
    aynı olduğundan bitişik parçalar kopya sızıntısı yapardı."""
    tr, va = [], []
    for _, d in meta[meta["part"] == "train"].groupby("home"):
        d = d.sort_values("ts")
        cut = d["ts"].iloc[int(len(d) * 0.8)]
        va.append(d.index[d["ts"] >= cut])
        tr.append(d.index[d["ts"] < cut - pd.Timedelta(hours=gap_h)])
    return (np.sort(np.concatenate(tr)), np.sort(np.concatenate(va)), np.flatnonzero(meta["part"].to_numpy() == "val"))


def split(meta, k):
    """k. dış kat → (eğitim, doğrulama, test) örnek indeksleri.
    Test = k. katın evleri. Doğrulama = VAL_HOME[k] evinin bütün örnekleri. Eğitim = kalan evlerin bütün örnekleri."""
    if PROTO == "same":
        return split_same(meta)
    home = meta["home"].to_numpy()
    test = meta["fold"].to_numpy() == k
    val = home == VAL_HOME[k]
    return np.flatnonzero(~test & ~val), np.flatnonzero(val), np.flatnonzero(test)


def env_window(P, rows, L=ENV_LEN):
    """Her örnek için son L ortam satırı → değer [n, L, 25] (NaN'lı), geçerlilik [n, L, 25].
    Bir adım geçersizdir: başka eve aitse, arada gün atlaması varsa (zaman farkı 10·j sn değilse) ya da ölçüm yoksa."""
    rows = np.asarray(rows)
    lag = np.arange(L - 1, -1, -1)                  # [L-1 … 0]: en eski adım başta, şimdiki adım sonda
    idx = np.clip(rows[:, None] - lag, 0, None)
    same = (P["env_home"][idx] == P["env_home"][rows][:, None]) & \
           (P["env_ts"][rows][:, None] - P["env_ts"][idx] == 10 * lag)
    x = P["env"][idx.ravel()].reshape(len(rows), L, -1)
    x = np.where(same[..., None], x, np.nan)
    return x, ~np.isnan(x)


def aud_window(P, idx, L=HIST):
    """Son L dakikanın ses özetleri [n, L, 15] (5 hub × ortalama/std/maks, eksik = NaN). env_window ile aynı kural."""
    idx = np.asarray(idx)
    lag = np.arange(L - 1, -1, -1)
    j = np.clip(idx[:, None] - lag, 0, None)
    same = (P["min_home"][j] == P["min_home"][idx][:, None]) & (P["min_ts"][idx][:, None] - P["min_ts"][j] == 60 * lag)
    return np.where(same[..., None], P["aud_stat"][j].reshape(len(idx), L, 15), np.nan)


def home_code(P, idx):
    """Örneklerin ev numarası: H1 → 0 … H6 → 5."""
    return P["meta"]["home"].to_numpy()[idx].astype(str).astype("U2").view("U1").reshape(-1, 2)[:, 1].astype(int) - 1


def fit_norm(P, tr):
    """Ölçekleme istatistikleri. Ana protokol: yalnız eğitim örnekleri. Teşhis T2 (PROTO=homenorm): her ev için ayrı,
    o evin kendi sensör değerlerinden. Etiket kullanılmaz ama test evinin girdileri kullanılır ("transductive");
    bu yüzden ana sonuç değil, ek deney olarak raporlanır."""
    if PROTO != "homenorm":
        return norm_stats(P, tr)
    code = home_code(P, np.arange(len(P["meta"])))
    per = [norm_stats(P, np.flatnonzero(code == h)) for h in range(6)]
    return {"by_home": True, **{k: np.stack([s[k] for s in per]) for k in per[0]}}


def norm_stats(P, tr):
    """Eğitim örneklerinden ölçekleme istatistikleri. Yalnız gerçekten ölçülmüş değerler (maske açık) sayılır.
    Büyük dizilerden seyreltilmiş örneklem (her 10. eğitim örneği) yeterli ve hızlı."""
    s = np.sort(tr[::10])
    e = P["env"][P["meta"]["row"].to_numpy()[s]].reshape(len(s), -1)        # [n, 25]
    a = P["aud"][s].astype("float32"); am = P["aud_mask"][s]                 # [n, 5, 800]
    im = P["img"][s].astype("float32") / 255; imm = P["img_mask"][s]
    with np.errstate(all="ignore"), warnings.catch_warnings():  # tümüyle NaN kanal → beklenen uyarı
        warnings.simplefilter("ignore", RuntimeWarning)
        st = {"env_mu": np.nanmean(e, 0), "env_sd": np.nanstd(e, 0),
              "aud_mu": np.array([a[am[:, k], k].mean() if am[:, k].any() else 0 for k in range(5)], "float32"),
              "aud_sd": np.array([a[am[:, k], k].std() if am[:, k].any() else 1 for k in range(5)], "float32"),
              "img_mu": float(im[imm].mean()), "img_sd": float(im[imm].std())}
        if PROTO == "hist":
            u, h, hm = P["aud_stat"][s].reshape(len(s), 15), P["img_hist"][s].astype("float32"), P["img_hist_mask"][s]
            st |= {"aud_mu": np.nanmean(u, 0), "aud_sd": np.maximum(np.nanstd(u, 0), 1e-3),
                   "mot_mu": float(h[:, 1][hm[:, 1]].mean()), "mot_sd": float(h[:, 1][hm[:, 1]].std())}
    # hiç ölçümü olmayan kanal (ör. RS5 nemi tümüyle takılı) → 0/1: z-skoru tanımsız olmasın
    for k in ["env_mu", "env_sd"]:
        st[k] = np.nan_to_num(st[k], nan=0.0 if k.endswith("mu") else 1.0).astype("float32")
    st["env_sd"] = np.maximum(st["env_sd"], 1e-3)
    return st


def inputs(P, idx, st):
    """Model girdileri (numpy). torch tarafı bunları olduğu gibi tensöre çevirir."""
    idx = np.asarray(idx)
    if st.get("by_home"):   # her örneğe kendi evinin istatistiği
        h = home_code(P, idx)
        st = {k: v[h] for k, v in st.items() if k != "by_home"}
    s = lambda k, shape: np.asarray(st[k], "float32").reshape(shape)
    img_m = P["img_mask"][idx]
    img = (P["img"][idx].astype("float32") / 255 - s("img_mu", (-1, 1, 1, 1))) / s("img_sd", (-1, 1, 1, 1)) * img_m[..., None, None]
    if PROTO == "hist":   # görüntü [n, 3, 5, 32, 32]: şimdiki kare, 30 dk ortalama kare, hareket; ses [n, 30, 15]
        h, hm = P["img_hist"][idx].astype("float32"), P["img_hist_mask"][idx][..., None, None]
        mean = (h[:, 0] / 255 - st["img_mu"]) / st["img_sd"] * hm[:, 0]
        mot = np.clip((h[:, 1] - st["mot_mu"]) / st["mot_sd"], -10, 10) * hm[:, 1]
        img = np.stack([img, mean, mot], 1)
        a = aud_window(P, idx)
        aud_m = ~np.isnan(a[..., ::3])                       # hub başına tek maske [n, 30, 5]
        aud = np.clip(np.nan_to_num((a - st["aud_mu"]) / st["aud_sd"]), -10, 10).astype("float32")
    else:
        aud_m = P["aud_mask"][idx]
        aud = np.clip((P["aud"][idx].astype("float32") - s("aud_mu", (-1, 5, 1))) / np.maximum(s("aud_sd", (-1, 5, 1)), 1e-3), -10, 10) * aud_m[..., None]
    e, e_m = env_window(P, P["meta"]["row"].to_numpy()[idx])
    # ±10'a kırpma: eğitimde neredeyse sabit bir kanal (ör. 400 ppm'de takılı eCO2) başka evde oynarsa z-skoru
    # yüz binlere çıkıp float16'yı taşırıyordu (inf → NaN kayıp). 10 std zaten "aşırı uç" demek; bilgi kaybı yok.
    env = np.clip(np.nan_to_num((e - s("env_mu", (-1, 1, 25))) / s("env_sd", (-1, 1, 25))), -10, 10)
    return {"img": img, "img_mask": img_m, "aud": aud, "aud_mask": aud_m, "env": env.astype("float32"), "env_mask": e_m,
            "y": P["meta"]["y"].to_numpy()[idx]}


def features(P, idx, st, chunk=20000):
    """Düşük seviye elle özellikler (referans LR ve early fusion için). Parça parça: bellek sınırlı kalır.
    görüntü: hub başına ortalama, std, 4×4 küçültülmüş kare (16), maske → 5 × 19 = 95
    ortam  : şimdiki değer, 30 dk değişim (son − ilk geçerli), 30 dk std, şimdiki maske → 25 × 4 = 100
    ses    : hub başına ortalama, std, max, maske → 5 × 4 = 20"""
    out = {"img": [], "env": [], "aud": []}
    for a in range(0, len(idx), chunk):
        X = inputs(P, idx[a:a + chunk], st)
        im, m = X["img"], X["img_mask"].astype("float32")
        extra = []
        if PROTO == "hist":   # ek: ortalama kare ve hareket haritasının hub başına ortalama/std'si → 5 × 4 = 20
            extra = [f(im[:, 1:], (3, 4)).reshape(len(im), -1) for f in (np.mean, np.std)]
            im = im[:, 0]
        small = im.reshape(len(im), 5, 4, 8, 4, 8).mean((3, 5)).reshape(len(im), 5, 16)
        out["img"].append(np.concatenate([im.mean((2, 3))[..., None], im.std((2, 3))[..., None], small, m[..., None]], 2)
                          .reshape(len(im), -1))
        out["img"][-1] = np.concatenate([out["img"][-1], *extra], 1)
        e, em = X["env"], X["env_mask"]
        first = np.argmax(em, 1)                                         # ilk geçerli adım (yoksa 0)
        e_first = np.take_along_axis(e, first[:, None, :], 1)[:, 0]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nan_to_num(np.nanstd(np.where(em, e, np.nan), 1))
        out["env"].append(np.concatenate([e[:, -1], e[:, -1] - e_first, sd, em[:, -1].astype("float32")], 1))
        au, am = X["aud"], X["aud_mask"].astype("float32")
        if PROTO == "hist":   # şimdiki dakika, 30 dk ortalaması, 30 dk en yükseği (15'er), şimdiki maske → 50
            out["aud"].append(np.concatenate([au[:, -1], au.mean(1), au.max(1), am[:, -1]], 1))
            continue
        out["aud"].append(np.concatenate([au.mean(2), au.std(2), au.max(2), am], 1))
    return {k: np.concatenate(v).astype("float32") for k, v in out.items()}


if __name__ == "__main__":
    P = load(os.environ.get("PACK_DIR", PACK))
    m = P["meta"]
    for k in range(N_FOLDS):
        tr, va, te = split(m, k)
        H = [set(m.home.iloc[ix]) for ix in (tr, va, te)]
        if PROTO == "same":   # aynı evler; her evde eğitim < doğrulama < test, arada ≥ 6 saat
            assert H[0] == H[1] == H[2] and len(H[0]) == 6
            for hh in H[0]:
                a, b, c = (m.iloc[ix].loc[m.home.iloc[ix] == hh, "ts"] for ix in (tr, va, te))
                assert b.min() - a.max() >= pd.Timedelta(hours=6) and c.min() - b.max() >= pd.Timedelta(hours=5.9), hh
            continue
        assert not (H[0] & H[1] or H[0] & H[2] or H[1] & H[2]), "eğitim/doğrulama/test evleri ayrık olmalı"
        assert len(tr) + len(va) + len(te) == len(m)
    tr, va, te = split(m, 0)
    st = fit_norm(P, tr)
    X = inputs(P, tr[:512], st)
    assert X["img"].shape == (512, 5, 32, 32) and X["env"].shape == (512, ENV_LEN, 25) and \
        X["aud"].shape == (512, 5, 800) if PROTO != "hist" else X["img"].shape == (512, 3, 5, 32, 32) and X["aud"].shape == (512, HIST, 15)
    assert abs(float(X["env"][X["env_mask"]].mean())) < 1.0          # eğitimde ≈ z-skoru
    assert np.abs(X["env"]).max() <= 10 and np.abs(X["aud"]).max() <= 10   # float16'ya sığar
    # Ortam penceresi yalnız geçmişe bakar ve ev/gün sınırını aşmaz: her evin ilk örneğinde geçmiş boş olmalı
    first = m.groupby("home").head(1).index.to_numpy()
    _, em = env_window(P, m["row"].to_numpy()[first])
    assert not em[:, :-1].any()
    if PROTO == "hist":   # ses geçmişi de aynı kural: evin ilk dakikasında yalnız şimdiki dakika dolu olabilir
        assert np.isnan(aud_window(P, first)[:, :-1]).all()
        assert np.array_equal(aud_window(P, first + 29)[:, 0], P["aud_stat"][first].reshape(-1, 15), equal_nan=True)
    F = features(P, tr[:512], st)
    assert F["img"].shape[1] == (115 if PROTO == "hist" else 95) and F["env"].shape[1] == 100 and F["aud"].shape[1] == (50 if PROTO == "hist" else 20)
    assert all(np.isfinite(v).all() for v in F.values())
    if PROTO == "homenorm":   # test evinin sensörleri de artık kendi içinde z-skoru
        X = inputs(P, te[::50], st)
        assert abs(float(X["env"][X["env_mask"]].mean())) < 0.3
    print("ok", PROTO or "ana protokol")
