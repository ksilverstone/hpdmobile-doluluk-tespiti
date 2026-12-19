"""Tam eğitimden önce doğrulama (deney günlüğü V1). Hafif: numpy + matplotlib, Mac'te < 1 dk, < 1 GB bellek.

V1a — Ham ↔ paket eşleşmesi: her evin örnek saatindeki (data/samples, build.py'nin sakladığı ham dosyalar) bütün
      paket örnekleri için
        görüntü : paketteki kare == ham PNG (aynı hub, pencere başı + build'in seçtiği saniye)  → piksel piksel eşit
        ses     : paketteki zarf ≈ log1p(ham CSV)  (float16 yuvarlaması kadar fark)
        etiket  : paketteki sınıf == ham ground-truth CSV'deki kişi sayısından türetilen sınıf
      Bir uyuşmazlık bile varsa hata verir.
V1b — Modelin gördüğü örnekler: 6 pencere (her dış kattan, farklı sınıflar) için mozaik görüntü (görüntü modellerinin
      girdisi), 30 dk ortam geçmişi (ortam modellerinin girdisi), ses zarfı ve etiket → reports/figures/final/v1_samples.png

Kullanım:  python src/verify.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from build import ENV_COLS, INTERIM, OUT, hubs_of  # noqa: E402

SAMPLES = D.ROOT / "data" / "samples"
FIG = D.ROOT / "reports" / "figures" / "final"


def cls_of(n):
    return 0 if n == 0 else (1 if n == 1 else 2)


def v1a(P):
    """Ham dosyalarla birebir karşılaştırma. Dönen: ev başına kontrol sayıları (rapora/günlüğe)."""
    m = P["meta"]
    rows = []
    for h in sorted(m["home"].unique()):
        day = sorted(p.name for p in (SAMPLES / h).iterdir() if p.name[:2] == "20")[0]
        hour = sorted(p.name for p in (SAMPLES / h / day).iterdir())[0][:2]
        t0 = pd.Timestamp(f"{day} {hour}:00:00")
        d = m[(m["home"] == h) & (m["ts"] >= t0) & (m["ts"] < t0 + pd.Timedelta("1h"))]
        gt = pd.read_csv(INTERIM / h / f"{day}_{h}_groundtruth.csv", parse_dates=["timestamp"]).set_index("timestamp")
        n_img = n_aud = n_lab = 0
        hubs = hubs_of(h)
        for _, r in d.iterrows():
            i = int(r["sample_id"].split("_")[1])        # evin kendi satırı
            s = np.flatnonzero(m["sample_id"].to_numpy() == r["sample_id"])[0]
            assert cls_of(int(gt.loc[r["ts"], "number"])) == r["y"], (h, r["ts"], "etiket")
            n_lab += 1
            for k, hub in enumerate(hubs):
                off = int(pd.read_parquet(OUT / h / f"{hub}_img.parquet", columns=["offset"])["offset"].iloc[i])
                if off >= 0:
                    t = r["ts"] + pd.Timedelta(seconds=off)
                    f = SAMPLES / h / day / t.strftime("%H%M") / f"{day}_{t.strftime('%H%M%S')}_{hub}_{h}.png"
                    raw = np.asarray(Image.open(f).convert("L"))
                    assert P["img_mask"][s, k] and (raw == P["img"][s, k]).all(), (h, hub, t, "görüntü")
                    n_img += 1
                else:
                    assert not P["img_mask"][s, k]
                ad = SAMPLES / h / f"{h}_{hub}_AUDIO" / day / r["ts"].strftime("%H%M")
                cand = sorted(ad.glob(f"{day}_{r['ts'].strftime('%H%M')}{r['ts'].second // 10}?_{hub}_{h}.csv")) if ad.exists() else []
                if cand and P["aud_mask"][s, k]:
                    raw = np.loadtxt(cand[0])[:800]
                    want = np.log1p(np.clip(raw, 0, None)).astype("float16").astype("float32")
                    assert np.allclose(P["aud"][s, k].astype("float32"), want, atol=1e-2), (h, hub, r["ts"], "ses")
                    n_aud += 1
        rows.append({"home": h, "hour": f"{day} {hour}:00", "samples": len(d), "labels_ok": n_lab,
                     "frames_ok": n_img, "audio_ok": n_aud})
    return pd.DataFrame(rows)


def mosaic_np(img):
    """models.mosaic'in numpy karşılığı (224'e büyütme hariç): 5 yuva → 3×3 ızgara, 96×96."""
    g = np.zeros((9, 32, 32), img.dtype)
    g[:5] = img
    return g.reshape(3, 3, 32, 32).transpose(0, 2, 1, 3).reshape(96, 96)


def v1b(P, seed=0):
    """Her dış kattan bir örnek + iki ek (karanlık ve sınıf çeşitliliği) → 6 satırlık şekil (İngilizce)."""
    m = P["meta"]
    rng = np.random.default_rng(seed)
    pick = []
    for k, y in zip(range(5), [2, 0, 1, 2, 1]):   # her kattan farklı sınıf
        c = np.flatnonzero((m["fold"] == k) & (m["y"] == y) & (m["img_frac"] > 0.5))
        pick.append(rng.choice(c))
    c = np.flatnonzero((m["img_frac"] == 0) & (m["y"] == 2))   # hiç karesi olmayan (karanlık) pencere
    pick.append(rng.choice(c))
    tr, _, _ = D.split(m, 0)
    st = D.fit_norm(P, np.asarray(tr))
    X = D.inputs(P, np.asarray(pick), st)
    names = ["0 (empty)", "1 person", "2+ people"]
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(len(pick), 3, figsize=(13, 2.6 * len(pick)), gridspec_kw={"width_ratios": [1, 2.2, 2.2]})
    t = np.arange(-D.ENV_LEN + 1, 1) * 10 / 60
    for r, s in enumerate(pick):
        row = m.iloc[s]
        ax[r, 0].imshow(mosaic_np(P["img"][s]), cmap="gray", vmin=0, vmax=255)
        ax[r, 0].set_title(f"{row.home} {row.ts:%Y-%m-%d %H:%M}\nlabel: {names[row.y]} (n={row.number})", fontsize=9)
        ax[r, 0].axis("off")
        e, em = X["env"][r], X["env_mask"][r]
        for j, c in enumerate(ENV_COLS):   # 1. hub yuvası, 5 sensör (z-skoru, eğitim evlerinden)
            v = np.where(em[:, j], e[:, j], np.nan)
            ax[r, 1].plot(t, v, lw=1, label=c)
        ax[r, 1].set_xlabel("minutes before window"); ax[r, 1].set_ylabel("z (hub slot 1)")
        ax[r, 1].set_title(f"Environment, last 30 min — valid steps {em.mean():.0%}", fontsize=9)
        for k in range(5):
            if X["aud_mask"][r, k]:
                ax[r, 2].plot(X["aud"][r, k], lw=0.6, label=f"hub {k + 1}")
        ax[r, 2].set_title("Audio envelope (z, log1p), 800 samples / 10 s", fontsize=9)
        if r == 0:
            ax[r, 1].legend(fontsize=7, ncol=5, loc="upper left"); ax[r, 2].legend(fontsize=7, ncol=5, loc="upper left")
    fig.suptitle("V1 — model inputs for six windows (image mosaic = 3×3 grid of hub frames; black = dark/missing)")
    fig.tight_layout()
    out = FIG / "v1_samples.png"
    fig.savefig(out, dpi=150)
    return out, m.iloc[pick][["sample_id", "home", "fold", "ts", "y", "number", "img_frac", "aud_frac"]]


if __name__ == "__main__":
    P = D.load()
    print(v1a(P).to_string(index=False))
    out, sel = v1b(P)
    print(sel.to_string(index=False)); print(out)
