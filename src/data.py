"""Final deneylerinin veri katmanı: paket okuma, kat bölmesi, eğitimden öğrenilen normalizasyon, model girdileri.

Kural (yönerge R§2.2): ölçekleme istatistiği YALNIZ o katın eğitim örneklerinden hesaplanır; doğrulama ve test
örneklerine aynı (öğrenilmiş) dönüşüm uygulanır. Test evinin verisi istatistiğe hiç girmez.

Girdiler (bir örnek = ev × 10 sn pencere, 5 hub yuvası):
    görüntü  [5, 32, 32]  kare / 255, sonra eğitim ortalaması/std'si ile ölçek; boş yuva 0 + maske
    ortam    [180, 25]    son 30 dk (yalnız geçmiş), 5 hub × 5 sensör; eksik/başka güne taşan adım 0 + maske
    ses      [5, 800]     log1p zarf, eğitimden kanal ortalaması/std'si; boş yuva 0 + maske
Elle özellikler (features): referans modeller ve early fusion için düşük seviye özet (R§4.1).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "data" / "pack"
ENV_LEN = 180  # 180 × 10 sn = 30 dk geçmiş
N_FOLDS = 5


def load(pack=PACK):
    """Paketi açar. Büyük diziler mmap: yalnız istenen satırlar diskten okunur (8 GB RAM'de de çalışır)."""
    pack = Path(pack)
    P = {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in
         ["img", "img_mask", "aud", "aud_mask", "env", "env_ts", "env_home"]}
    P["meta"] = pd.read_parquet(pack / "meta.parquet")
    return P


def split(meta, k):
    """k. dış kat → (eğitim, doğrulama, test) örnek indeksleri.
    Test = k. katın evlerinin bütün örnekleri. Eğitim/doğrulama = diğer evlerin 'train'/'val' dilimleri ('gap' atılır)."""
    test = meta["fold"].to_numpy() == k
    part = meta["part"].to_numpy()
    return np.flatnonzero(~test & (part == "train")), np.flatnonzero(~test & (part == "val")), np.flatnonzero(test)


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


def fit_norm(P, tr):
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
    # hiç ölçümü olmayan kanal (ör. RS5 nemi tümüyle takılı) → 0/1: z-skoru tanımsız olmasın
    for k in ["env_mu", "env_sd"]:
        st[k] = np.nan_to_num(st[k], nan=0.0 if k.endswith("mu") else 1.0).astype("float32")
    st["env_sd"] = np.maximum(st["env_sd"], 1e-3)
    return st


def inputs(P, idx, st):
    """Model girdileri (numpy). torch tarafı bunları olduğu gibi tensöre çevirir."""
    idx = np.asarray(idx)
    img_m = P["img_mask"][idx]
    img = (P["img"][idx].astype("float32") / 255 - st["img_mu"]) / st["img_sd"] * img_m[..., None, None]
    aud_m = P["aud_mask"][idx]
    aud = np.clip((P["aud"][idx].astype("float32") - st["aud_mu"][:, None]) / st["aud_sd"][:, None], -10, 10) * aud_m[..., None]
    e, e_m = env_window(P, P["meta"]["row"].to_numpy()[idx])
    # ±10'a kırpma: eğitimde neredeyse sabit bir kanal (ör. 400 ppm'de takılı eCO2) başka evde oynarsa z-skoru
    # yüz binlere çıkıp float16'yı taşırıyordu (inf → NaN kayıp). 10 std zaten "aşırı uç" demek; bilgi kaybı yok.
    env = np.clip(np.nan_to_num((e - st["env_mu"]) / st["env_sd"]), -10, 10)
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
        small = im.reshape(len(im), 5, 4, 8, 4, 8).mean((3, 5)).reshape(len(im), 5, 16)
        out["img"].append(np.concatenate([im.mean((2, 3))[..., None], im.std((2, 3))[..., None], small, m[..., None]], 2)
                          .reshape(len(im), -1))
        e, em = X["env"], X["env_mask"]
        first = np.argmax(em, 1)                                         # ilk geçerli adım (yoksa 0)
        e_first = np.take_along_axis(e, first[:, None, :], 1)[:, 0]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nan_to_num(np.nanstd(np.where(em, e, np.nan), 1))
        out["env"].append(np.concatenate([e[:, -1], e[:, -1] - e_first, sd, em[:, -1].astype("float32")], 1))
        au, am = X["aud"], X["aud_mask"].astype("float32")
        out["aud"].append(np.concatenate([au.mean(2), au.std(2), au.max(2), am], 1))
    return {k: np.concatenate(v).astype("float32") for k, v in out.items()}


if __name__ == "__main__":
    P = load()
    m = P["meta"]
    for k in range(N_FOLDS):
        tr, va, te = split(m, k)
        assert not set(m.home.iloc[te]) & set(m.home.iloc[tr]) and not set(m.home.iloc[te]) & set(m.home.iloc[va])
        assert (m.part.iloc[tr] == "train").all() and (m.part.iloc[va] == "val").all()
    tr, va, te = split(m, 0)
    st = fit_norm(P, tr)
    X = inputs(P, tr[:512], st)
    assert X["img"].shape == (512, 5, 32, 32) and X["env"].shape == (512, ENV_LEN, 25) and X["aud"].shape == (512, 5, 800)
    assert abs(float(X["env"][X["env_mask"]].mean())) < 1.0          # eğitimde ≈ z-skoru
    assert np.abs(X["env"]).max() <= 10 and np.abs(X["aud"]).max() <= 10   # float16'ya sığar
    # Ortam penceresi yalnız geçmişe bakar ve ev/gün sınırını aşmaz: her evin ilk örneğinde geçmiş boş olmalı
    first = m.groupby("home").head(1).index.to_numpy()
    _, em = env_window(P, m["row"].to_numpy()[first])
    assert not em[:, :-1].any()
    F = features(P, tr[:512], st)
    assert F["img"].shape[1] == 95 and F["env"].shape[1] == 100 and F["aud"].shape[1] == 20
    assert all(np.isfinite(v).all() for v in F.values())
    print("ok")
