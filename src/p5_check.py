"""P5'in eğitim akışı ve seçim/skor denetimi (sahte sonuçlarla; gerçek sonuç klasörüne yazmaz).   python src/p5_check.py

1) Akış : sahte pakette bütün ayarlar ve iki senaryo için run() → dosyalar doğru mu, biten koşu atlanıyor mu?
2) Skor : gerçek ev/gün düzeninde, isabet oranı bilinen sahte tahminler → score(). İki soru: seçim test sonucuna bakıyor mu
          (tuzak: doğrulaması KÖTÜ olan ölçümde test kusursuz; seçilirse skor 1 çıkar) ve skorlar bilinen sıraya uyuyor mu?
"""
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate as E
import p5

ACC = {"saat": .35, "env": .40, "aud": .50, "img": .42, "early": .50, "gated": .60, "gated-saatsiz": .45, "gated-insansiz": .55, "gated-anlik": .50}


def flow(d):
    p5.RES, p5.EVALS, p5.STEP = d / "akis" / "P5", 2, 512
    p5.fake_pack(d, 4000); meta, B = p5.load(d)
    for c in p5.CFG:
        p5.run("yeni", c, 0, "H2", meta, B)
    for c in [c for c in p5.CFG if not c.startswith("gated-")]:
        p5.run("tanidik", c, 5, "son", meta, B)
    for c in p5.CFG:
        f = p5.RES / "runs" / f"yeni-{c}" / "k0-H2"
        j, z = json.loads(f.with_suffix(".json").read_text()), np.load(f.with_suffix(".npz"))
        assert set(meta["home"].iloc[z["te"]]) == {"H1"} and set(meta["home"].iloc[z["va"]]) == {"H2"}
        assert z["pt"].shape == (2, len(z["te"]), 3) and np.allclose(z["pt"].astype(float).sum(-1), 1, atol=5e-3) and len(j["val_macro_f1"]) == 2
        assert (j["person_auc_val"] is not None) == ("img" in p5.CFG[c]["mods"])
        print(f"  {c:15s} parametre {j['params']:,}")
    t = time.time(); p5.run("yeni", "gated", 0, "H2", meta, B); assert time.time() - t < .2, "biten koşu atlanmadı"
    print("akış denetimi ok", flush=True)


def scoring(d):
    p5.RES = d / "skor" / "P5"
    meta = pd.read_parquet(p5.D.PACK / "meta.parquet"); y, r = meta["y"].to_numpy(), np.random.default_rng(0)
    def fake(ix, a):
        t = np.where(r.random(len(ix)) < a, y[ix], r.integers(0, 3, len(ix)))
        return (.7 * np.eye(3)[t] + .1).astype("float16")
    for sc in p5.SCENARIOS:
        for c in [c for c in p5.CFG if sc == "yeni" or not c.startswith("gated-")]:
            for k, v in p5.folds(sc):
                _, va, te = p5.split(meta, sc, k, v); f = p5.RES / "runs" / f"{sc}-{c}" / f"k{k}-{v}"
                f.parent.mkdir(parents=True, exist_ok=True)
                pv, pt = np.stack([fake(va, .05), fake(va, ACC[c])]), np.stack([fake(te, 1.), fake(te, ACC[c])])
                np.savez(f.with_suffix(".npz"), va=va, te=te, pv=pv, pt=pt)
                bad = sc == "yeni" and (c, k, v) == ("aud", 0, "H2")      # bir koşu çökmüş say: seçim ve late yine çalışmalı
                f.with_suffix(".json").write_text(json.dumps({"val_macro_f1": [p5.home_f1(meta, va, p.astype("float32")) for p in pv], "collapsed": bad}))
    old = p5.table("yeni", {k: (0, None, np.flatnonzero(meta["fold"].to_numpy() == k), fake(np.flatnonzero(meta["fold"].to_numpy() == k), .1)) for k in range(5)}, meta)
    (p5.RES.parent / "P3" / "oof").mkdir(parents=True); old.to_csv(p5.RES.parent / "P3" / "oof" / "late-img+env+aud.csv", index=False)
    p5.score()
    R = pd.read_csv(p5.RES / "p5_summary.csv").set_index(["senaryo", "model"])["macro_f1"]
    T = pd.read_csv(p5.RES / "p5_stats.csv").set_index(["senaryo", "A", "B"])
    assert R.max() < .97, "seçim test sonucuna bakmış"
    for sc in p5.SCENARIOS:
        assert R[sc, "gated"] > R[sc, "aud"] > R[sc, "env"] > R[sc, "saat"] and T.loc[(sc, "füzyon", "saat"), "ci_low"] > 0
    assert T.loc[("yeni", "füzyon", "P3 late"), "delta"] > 0 and len(T) == 3 + 3 + 2
    o = pd.read_csv(p5.RES / "oof" / "p5-yeni-gated.csv"); assert len(o) == len(meta) and o["sample_id"].is_unique
    hand = np.mean([E.metrics(g["y_true"].to_numpy(), g[E.PCOLS].to_numpy())["macro_f1"] for _, g in o.groupby("fold")])
    assert abs(hand - R["yeni", "gated"]) < 1e-3
    print("skor denetimi ok", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        flow(Path(t))
    with tempfile.TemporaryDirectory() as t:
        scoring(Path(t))
    print("p5_check ok")
