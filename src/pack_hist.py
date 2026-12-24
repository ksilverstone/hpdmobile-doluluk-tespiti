"""30 dakikalık geçmiş özetleri (G-39 ek denemesi, PROTO=hist; G-53 pilotu, PROTO=p4b–d). Colab'da bir kez çalışır, mevcut paketten üretilir.

Neden: ses ve görüntü modelleri tek bir 10 sn'lik anı görüyordu; biri evdeyken o an karede görünme payı ev başına %8–31
(G-38). Ortam modeli zaten 30 dk geçmiş görüyor; burada ses ve görüntüye de aynı uzunlukta geçmiş verilir.

Çıktı (paket klasörüne; satır sırası meta.parquet ile aynı):
    img_hist.npy   [N, 2, 5, 32, 32] float16   0: son 30 dk'nın ortalama karesi (oda düzeni/ışık)
                                                1: hareket haritası = ardışık dakikalar arası |kare farkı| ortalaması
    img_hist_mask  [N, 2, 5] bool               pencerede en az bir geçerli kare / kare çifti var mı
    aud_stat.npy   [N, 5, 3] float32            dakikanın log1p ses zarfı: ortalama, std, maksimum (ölçüm yok = NaN)
    env_ref.npy    [N, 2, 15] float32           evin son 24 saatinin ortalaması ve std'si; 5 hub × sıcaklık, nem, ışık (G-52)
Yalnız geçmiş ve şimdiki dakika kullanılır; pencere başka eve ya da gün atlamasına taşmaz.

    python src/pack_hist.py            üretir + denetler          (PACK_DIR ile başka klasör)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import data as D

W = D.HIST   # 30 dakika


def segments(meta):
    """Aynı ev içinde dakikaları kesintisiz ilerleyen parçalar: [(başlangıç, bitiş), …]"""
    ts = meta["ts"].to_numpy().astype("datetime64[s]").astype("int64")
    cut = np.flatnonzero((np.diff(ts) != 60) | (meta["home"].to_numpy()[1:] != meta["home"].to_numpy()[:-1])) + 1
    return list(zip(np.r_[0, cut], np.r_[cut, len(meta)]))


def roll(x, m):
    """Son W satırın (geçerli olanların) ortalaması. x [T, …] tam sayı, m [T] geçerlilik → (ortalama, geçerli mi).
    Tam sayı birikimli toplam kullanılır: yuvarlama hatası birikmez."""
    x = x.astype("int32") * m[:, None, None]
    c, n = np.cumsum(x, 0, dtype="int32"), np.cumsum(m)
    c[W:] -= c[:-W].copy() if len(c) > W else 0
    n = np.r_[n[:W], n[W:] - n[:-W]]
    return c / np.maximum(n, 1)[:, None, None], n > 0


def env_reference(pack, meta):
    """Her örnek için (t − 24 sa, t] aralığının kanal ortalaması ve std'si. En az 1 saatlik (360 × 10 sn) ölçüm ister."""
    env, ts, home = (np.load(pack / f"{k}.npy", mmap_mode="r") for k in ("env", "env_ts", "env_home"))
    row, out = meta["row"].to_numpy(), np.full((len(meta), 2, 15), np.nan, "float32")
    keep = [k * 5 + j for k in range(5) for j in (1, 2, 3)]
    for h in np.unique(home):
        r = np.flatnonzero(home == h)
        d = pd.DataFrame(env[r].reshape(len(r), -1)[:, keep].astype("float64"), index=pd.to_datetime(ts[r], unit="s"))
        w, me = d.rolling("24h", min_periods=360), np.flatnonzero(home[row] == h)
        at = np.searchsorted(r, row[me])
        out[me, 0], out[me, 1] = w.mean().to_numpy()[at], w.std(ddof=0).to_numpy()[at]
    np.save(pack / "env_ref.npy", out)


def build(pack):
    P = {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in ["img", "img_mask", "aud", "aud_mask"]}
    meta = pd.read_parquet(pack / "meta.parquet")
    N = len(meta)
    out = np.lib.format.open_memmap(pack / "img_hist.npy", "w+", dtype="float16", shape=(N, 2, 5, 32, 32))
    mask, stat = np.zeros((N, 2, 5), bool), np.full((N, 5, 3), np.nan, "float32")
    for a, b in segments(meta):
        img, im = P["img"][a:b].astype("int16"), P["img_mask"][a:b]
        for k in range(5):
            mean, ok = roll(img[:, k], im[:, k])
            diff = np.zeros_like(img[:, k]); diff[1:] = np.abs(img[1:, k] - img[:-1, k])
            mot, ok2 = roll(diff, im[:, k] & np.r_[False, im[:-1, k]])
            out[a:b, 0, k], out[a:b, 1, k] = mean, mot
            mask[a:b, 0, k], mask[a:b, 1, k] = ok, ok2
    for a in range(0, N, 5000):
        x = P["aud"][a:a + 5000].astype("float32")
        s = np.stack([x.mean(2), x.std(2), x.max(2)], 2)
        stat[a:a + 5000] = np.where(P["aud_mask"][a:a + 5000][..., None], s, np.nan)
    out.flush()
    np.save(pack / "img_hist_mask.npy", mask); np.save(pack / "aud_stat.npy", stat)
    env_reference(pack, meta)


def check(pack, n=60):
    """Rastgele satırlarda birikimli toplam sonucu, tanımı doğrudan uygulayan yavaş hesapla karşılaştırılır."""
    P = {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in ["img", "img_mask", "img_hist", "img_hist_mask"]}
    meta = pd.read_parquet(pack / "meta.parquet")
    ts, home = meta["ts"].to_numpy().astype("datetime64[s]").astype("int64"), meta["home"].to_numpy()
    first = meta.groupby("home").head(1).index.to_numpy()
    for i in np.r_[first, first + 5, np.random.default_rng(0).integers(0, len(meta), n)]:
        J = [j for j in range(max(0, i - W + 1), i + 1) if home[j] == home[i] and ts[i] - ts[j] == 60 * (i - j)]
        for k in range(5):
            f = [P["img"][j, k].astype(float) for j in J if P["img_mask"][j, k]]
            g = [np.abs(P["img"][j, k].astype(float) - P["img"][j - 1, k]) for j in J
                 if j > 0 and home[j - 1] == home[i] and ts[j] - ts[j - 1] == 60 and P["img_mask"][j, k] and P["img_mask"][j - 1, k]]
            for c, v in enumerate([f, g]):
                assert P["img_hist_mask"][i, c, k] == bool(v), (i, c, k)
                ref = np.mean(v, 0) if v else np.zeros((32, 32))
                assert np.allclose(P["img_hist"][i, c, k], ref, atol=0.13), (i, c, k)   # float16 adımı 128–255'te 0,125
    env, ets, eh = (np.load(pack / f"{k}.npy", mmap_mode="r") for k in ("env", "env_ts", "env_home"))
    ref, row = np.load(pack / "env_ref.npy"), meta["row"].to_numpy()
    for i in np.r_[first, first + 5, first + 59, np.random.default_rng(1).integers(0, len(meta), n)]:
        r = row[i]; a = max(0, r - 8640); j = np.arange(a, r + 1)
        j = j[(eh[j] == eh[r]) & (ets[j] > ets[r] - 86400)]
        x = env[j].reshape(len(j), 5, 5)[:, :, 1:4].reshape(len(j), 15).astype("float64")
        for c in range(15):
            v = x[~np.isnan(x[:, c]), c]
            if len(v) < 360:
                assert np.isnan(ref[i, :, c]).all(), (i, c)
            else:
                assert np.allclose(ref[i, :, c], [v.mean(), v.std()], rtol=1e-3, atol=2e-3), (i, c, ref[i, :, c], v.mean(), v.std())
    print(f"pack_hist ok — {len(meta):,} satır, hareket ölçülen yuva %{100 * P['img_hist_mask'][:, 1].mean():.0f}")


if __name__ == "__main__":
    pack = Path(os.environ.get("PACK_DIR", D.PACK))
    build(pack)
    check(pack)
