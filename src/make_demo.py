"""Sunum demosu (yönerge R§12: çalışan demo) → reports/demo.html  (tek dosya, internetsiz çalışır)

    .venv/bin/python src/make_demo.py

Model çalıştırılmaz: tek modalite, gated ve yalnız-saat olasılıkları kayıtlı test tahminleridir (results/P3/oof).
Late füzyon ise sayfada CANLI hesaplanır (p = Σ α·p; src/late.py'deki blend ile aynı kural), bu yüzden bir modalite kapatılabilir
ya da ağırlığı değiştirilebilir. Sayfa düzeni: src/demo_template.html.

GÜN SEÇME KURALI (sonuçlara bakılmadan yazıldı): her evde, 1440 dakikası da etiketli ve en az iki sınıf içeren günlerin
tarih sırasında ORTADAKİ. Yedinci seçenek, slayt 14'teki örneğin (H6_178974) günüdür. Her günden 5 dakikada bir örnek.
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import errors as R  # noqa: E402  (tahminleri tek tabloda birleştiren table() ve RESULTS_DIR ayarı)
import late as L  # noqa: E402

OUT, TEMPLATE = D.ROOT / "reports" / "demo.html", Path(__file__).with_name("demo_template.html")
STEP, SLIDE = 5, "H6_178974"
ENC = {"resnet50": "ResNet-50", "vit_small": "ViT-S/16", "swin_tiny": "Swin-T", "tcn": "TCN", "patchtst": "PatchTST", "tst": "TST"}
b64 = lambda b: base64.b64encode(b).decode()
clean = lambda a, k: [None if not np.isfinite(v) else round(float(v), k) for v in a]       # JSON'da NaN olmaz


def middle_day(t, home):
    """Yukarıdaki kural: evin tam ve en az iki sınıflı günlerinin ortadaki."""
    g = t[t["home"] == home].groupby(t["ts"].dt.date)["y"].agg(["size", "nunique"])
    ok = g.index[(g["size"] == 1440) & (g["nunique"] >= 2)]
    return ok[len(ok) // 2]


def pack(t, P, home, day, label, alpha, first=0):
    """Bir günün sayfada gereken her şeyi: kareler (tek JPEG şeridi), ortam serisi, ses zarfı, etiket ve olasılıklar."""
    full = t[(t["home"] == home) & (t["ts"].dt.date == day)]
    d = full.iloc[first::STEP]; n, i = int(d["n_hubs"].iloc[0]), d["pos"].to_numpy()
    a = alpha[str(d["fold"].iloc[0])]
    # kareler: satır = an, sütun = kutu
    strip = P["img"][i][:, :n].transpose(0, 2, 1, 3).reshape(len(d) * 32, n * 32)
    buf = io.BytesIO(); Image.fromarray(strip, "L").save(buf, "JPEG", quality=88)
    # ortam: günün başından 30 dk öncesinden itibaren dakikada bir ölçüm; başka eve/güne taşan satır eksik sayılır
    row0, m = int(full["row"].iloc[0]), np.arange(-30, 1440); r = np.clip(row0 + 6 * m, 0, len(P["env"]) - 1)
    same = (P["env_home"][r] == P["env_home"][row0]) & (P["env_ts"][r] - P["env_ts"][row0] == 60 * m)
    env = np.where(same[:, None, None], P["env"][r].reshape(-1, 5, 5), np.nan)[:, :n]
    # ses: 800 değerin 40 ortalaması, gün içi en küçük–en büyük arası 0–254 (255 = kayıt yok)
    aud = P["aud"][i][:, :n].astype("float32").reshape(len(d), n, 40, 20).mean(3); ok = P["aud_mask"][i][:, :n]
    lo, hi = float(aud[ok].min()), float(aud[ok].max())
    q = np.where(ok[..., None], np.round((aud - lo) / (hi - lo) * 254), 255).astype("uint8")
    p = {k: np.rint(d[[f"{k}_p{c}" for c in range(3)]].to_numpy() * 1e5).astype(int) for k in (*R.MODS, "late", "gated", "hour")}
    # sayfanın hesaplayacağı late füzyon, kayıttakiyle aynı mı?
    w = np.array([a[k] for k in R.MODS]); mix = L.blend(np.stack([p[k] / 1e5 for k in R.MODS], 1), w)
    assert np.abs(mix - p["late"] / 1e5).max() < 3e-5 and (mix.argmax(1) == d["pred_late"]).all()
    enc = R.json.loads((R.E.RES / "runs" / f"{R.LATE}.alpha.json").read_text())["encoders_per_fold"][str(d["fold"].iloc[0])]
    return {"label": label, "home": home, "date": f"{day:%d.%m.%Y}", "first": first, "hubs": n, "alpha": [a[k] for k in R.MODS], "enc": [ENC[enc[k]] for k in R.MODS],
            "y": d["y"].tolist(), "number": d["number"].astype(int).tolist(), "p": {k: v.ravel().tolist() for k, v in p.items() if k != "late"}, "late": d["pred_late"].tolist(),
            "gate": np.round(d[[f"gate_{k}" for k in R.MODS]].to_numpy(), 2).ravel().tolist(),
            "img": "data:image/jpeg;base64," + b64(buf.getvalue()), "imgok": P["img_mask"][i][:, :n].astype(int).ravel().tolist(),
            "temp": [clean(env[:, h, 1], 1) for h in range(n)], "light": [clean(env[:, h, 3], 0) for h in range(n)], "aud": b64(q.tobytes()), "audr": [round(lo, 2), round(hi, 2)]}


def main():
    t = R.table(); P = D.load()
    alpha = json.loads((R.E.RES / "runs" / f"{R.LATE}.alpha.json").read_text())["alpha_per_fold"]
    days = [pack(t, P, h, middle_day(t, h), h, alpha) for h in sorted(t["home"].unique())]
    s = t.loc[SLIDE]; minute = s["ts"].hour * 60 + s["ts"].minute
    days.append(pack(t, P, s["home"], s["ts"].date(), "Slayt 14 örneği", alpha, minute % STEP) | {"open": minute // STEP})
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(days, separators=(",", ":"), ensure_ascii=False))
    OUT.write_text(html)
    for d in days:
        y = np.array(d["y"]); hour = np.array(d["p"]["hour"]).reshape(-1, 3).argmax(1)
        print(f"{d['label']:16s} {d['date']}  n={len(y)}  gerçek {np.bincount(y, minlength=3)}  doğru: late {(np.array(d['late']) == y).sum()}, saat {(hour == y).sum()}")
    print(f"{OUT}  {OUT.stat().st_size / 1e6:.1f} MB; late füzyon {sum(len(d['y']) for d in days)} örnekte kayıtla aynı")


if __name__ == "__main__":
    main()
