"""Final deneyleri için örnek listesi (manifest) + Colab'a gidecek eğitim paketi → data/pack/

Neden ayrı bir paket:
  * data/processed 15 GB ve 1,31 M pencere. Art arda pencerelerin etiketi %99,95 aynı (fig03), yani yan yana pencereler
    neredeyse aynı bilgiyi taşır. Dakikada 1 pencere (STRIDE=6) alınca ~218 bin örnek kalır, bilgi kaybı çok az,
    eğitim 6 kat hızlanır. Bütün modeller AYNI örnek kümesini görür (yönerge R§2.2).
  * Colab dosyayı Drive'dan değil yerel diskten hızlı okur; ~3 GB'lık tek paket her oturumda kopyalanır.

Paket ham (ölçeklenmemiş) tutulur: normalizasyon her katta yalnız EĞİTİM evlerinden öğrenilir (R§2.2), bu yüzden
diske önceden ölçeklenmiş veri yazmak sızıntı olurdu.

Dış katlar (R§2.3, R§5 "5 dış fold"; gruplar = ev): {H1} {H3} {H4} {H5} {H2+H6}.
  H2 ve H6 tek kişilik evler (2+ sınıfı yok) → aynı katta; böylece 2+'sız test katı 2'den 1'e iner.
meta.part (her evin son %20'si + 6 sa boşluk, vizedeki iç bölme) yalnız bilgi amaçlı tutulur; finalde iç doğrulama
ayrı bir evdir (src/data.py VAL_HOME).

Çıktı (data/pack/):
    meta.parquet   sample_id, home, fold, part (train/gap/val), ts, hour, y, number, row, mask oranları
    img.npy        [N, 5, 32, 32] uint8    pencere ortası kare, 5 hub yuvası (boş = 0)
    img_mask.npy   [N, 5] bool             kare var mı (karanlık/kayıp = False)
    aud.npy        [N, 5, 800] float16     log1p ses zarfı
    aud_mask.npy   [N, 5] bool
    env.npy        [R, 5, 5] float32       BÜTÜN pencereler (stride yok): temizlenmiş + ≤1 dk doldurulmuş, eksik = NaN
    env_ts.npy     [R] int64 (saniye)      env satırının zamanı; geçmiş penceresi gün atlamasını buradan anlar
    env_home.npy   [R] int8                env satırının evi (0..5); geçmiş penceresi başka eve taşmasın
  meta.row = örneğin env.npy'deki satırı. Ortam modeli son 30 dk'yı env[row-179 : row+1] ile okur (yalnız geçmiş).

Kullanım:  python src/pack.py         (~5 dk, Mac'te)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build import ENV_COLS, HOMES, OUT, ROOT, hubs_of  # noqa: E402
from clean import clean_env, fill_short_gaps  # noqa: E402
from split import inner_split  # noqa: E402

STRIDE = 6  # 6 pencere = 1 dakika
SLOTS = 5   # en çok hub'lı ev 5 hub'lı; 4 hub'lı evde 5. yuva boş + maske
FOLD = {"H1": 0, "H3": 1, "H4": 2, "H5": 3, "H2": 4, "H6": 4}
PACK = ROOT / "data" / "pack"


def home_arrays(h, hi):
    """Bir evin seçilen örnekleri + bütün ortam satırları. Büyük diziler mmap: yalnız seçilen satırlar okunur."""
    g = pd.read_parquet(OUT / h / "labels.parquet")
    T, hubs = len(g), hubs_of(h)
    part = inner_split(g["ts"])
    idx = np.arange(0, T, STRIDE)
    n = len(idx)
    img = np.zeros((n, SLOTS, 32, 32), "uint8"); img_m = np.zeros((n, SLOTS), bool)
    aud = np.zeros((n, SLOTS, 800), "float16"); aud_m = np.zeros((n, SLOTS), bool)
    env = np.full((T, SLOTS, len(ENV_COLS)), np.nan, "float32")
    for k, hub in enumerate(hubs):
        ok = pd.read_parquet(OUT / h / f"{hub}_img.parquet")["offset"].to_numpy()[idx] >= 0
        img[:, k] = np.load(OUT / h / f"{hub}_img.npy", mmap_mode="r")[idx] * ok[:, None, None]
        img_m[:, k] = ok
        ok = pd.read_parquet(OUT / h / f"{hub}_aud.parquet")["aud_ok"].to_numpy()[idx]
        aud[:, k] = np.load(OUT / h / f"{hub}_aud.npy", mmap_mode="r")[idx] * ok[:, None]
        aud_m[:, k] = ok
        env[:, k] = fill_short_gaps(clean_env(np.load(OUT / h / f"{hub}_env.npy"), hub, ENV_COLS))
    ts = g["ts"].to_numpy()[idx]
    meta = pd.DataFrame({
        "sample_id": [f"{h}_{i:06d}" for i in idx], "home": h, "fold": FOLD[h], "part": part[idx],
        "ts": ts, "hour": pd.DatetimeIndex(ts).hour, "y": g["cls"].to_numpy()[idx], "number": g["number"].to_numpy()[idx],
        "local_row": idx, "n_hubs": len(hubs),
        "img_frac": img_m.sum(1) / len(hubs), "aud_frac": aud_m.sum(1) / len(hubs),
    })
    env_ts = g["ts"].to_numpy().astype("datetime64[s]").astype("int64")
    return meta, img, img_m, aud, aud_m, env, env_ts, np.full(T, hi, "int8")


def build():
    """Diskteki diziler önce boş açılır (open_memmap), evler tek tek doldurulur: 8 GB RAM'de bütün paketi
    bellekte tutmak gerekmez (tepe kullanım ≈ en büyük evin payı)."""
    PACK.mkdir(parents=True, exist_ok=True)
    T = [len(pd.read_parquet(OUT / h / "labels.parquet", columns=["cls"])) for h in HOMES]
    n = [len(range(0, t, STRIDE)) for t in T]
    N, R = sum(n), sum(T)
    spec = {"img": ((N, SLOTS, 32, 32), "uint8"), "img_mask": ((N, SLOTS), bool), "aud": ((N, SLOTS, 800), "float16"),
            "aud_mask": ((N, SLOTS), bool), "env": ((R, SLOTS, len(ENV_COLS)), "float32"),
            "env_ts": ((R,), "int64"), "env_home": ((R,), "int8")}
    out = {k: np.lib.format.open_memmap(PACK / f"{k}.npy", "w+", dtype=d, shape=s) for k, (s, d) in spec.items()}
    metas, a, r = [], 0, 0
    for i, h in enumerate(HOMES):
        meta, *arrs = home_arrays(h, i)
        for k, x in zip(spec, arrs):
            if k.startswith("env"):
                out[k][r:r + len(x)] = x
            else:
                out[k][a:a + len(x)] = x
        metas.append(meta.assign(row=meta["local_row"] + r))
        a, r = a + n[i], r + T[i]
        print(f"  {h}: {n[i]:,} örnek")
    for x in out.values():
        x.flush()
    meta = pd.concat(metas, ignore_index=True).drop(columns="local_row")
    meta.to_parquet(PACK / "meta.parquet")
    return meta


def check():
    """Öz-test: kat düzeni, iç bölme sırası, dizilerin hizası. Sızıntı kurallarını sayıyla doğrular."""
    m = pd.read_parquet(PACK / "meta.parquet")
    env_ts, env_home = np.load(PACK / "env_ts.npy"), np.load(PACK / "env_home.npy")
    assert m.groupby("home")["fold"].nunique().eq(1).all(), "bir ev tek katta olmalı"
    assert sorted(m["fold"].unique()) == [0, 1, 2, 3, 4]
    assert m["sample_id"].is_unique
    for h, d in m.groupby("home"):  # doğrulama, eğitimden zamanca sonra ve arada boşluk var
        assert d.loc[d.part == "train", "ts"].max() < d.loc[d.part == "val", "ts"].min(), h
    # meta.row gerçekten aynı evin aynı zamanına işaret ediyor (ortam geçmişi doğru satırdan okunacak)
    assert (env_ts[m["row"]] == m["ts"].to_numpy().astype("datetime64[s]").astype("int64")).all()
    assert (env_home[m["row"]] == m["home"].map({h: i for i, h in enumerate(HOMES)})).all()
    N = len(m)
    for name, shape in [("img", (N, 5, 32, 32)), ("aud", (N, 5, 800)), ("img_mask", (N, 5)), ("aud_mask", (N, 5))]:
        assert np.load(PACK / f"{name}.npy", mmap_mode="r").shape == shape, name
    img, msk = np.load(PACK / "img.npy", mmap_mode="r"), np.load(PACK / "img_mask.npy")
    assert img[:2000][~msk[:2000]].max() == 0, "maskesi kapalı yuva boş olmalı"
    print(f"ok — {N:,} örnek")
    print(m.groupby(["fold", "y"]).size().unstack().to_string())


if __name__ == "__main__":
    if "--check" not in sys.argv:
        build()
    check()
