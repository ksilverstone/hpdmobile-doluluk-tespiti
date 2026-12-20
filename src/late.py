"""Late fusion (karar düzeyi, R§4.2): tek modalite modellerinin olasılıkları ağırlıklı ortalanır.

    python src/late.py img_vit_small env_tcn aud_patchtst      # → oof/late-img+env+aud.csv (+ late_fixed, ~no-*)
    python src/late.py img:best env:best aud:best              # her katta iç doğrulamada en iyi kodlayıcı (E.best_encoder)

Üç modalitede yönergedeki p = α·pA + (1−α)·pB formülünün genellemesi: p = Σ α_m · p_m, Σ α_m = 1, α_m ≥ 0.
α her dış katta ayrı, yalnız o katın iç doğrulama tahminleriyle (val/) seçilir: 0,05 adımlı ızgarada doğrulama
Macro-F1'i en yüksek ağırlık. Test tahminine (oof/) bakılmaz. late_fixed: eşit ağırlık (yönergedeki sabit 0,5 referansı).
Dayanıklılık (R1): bir modalite yoksa ağırlığı kalanlara orantılı dağıtılır (~no-<modalite>).
Girdi dosyaları train.py select'in yazdığı val/<model>.csv ve oof/<model>.csv'dir.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as E  # noqa: E402

RES = E.RES


def simplex(n, step=0.05):
    """Toplamı 1 olan, 0,05 adımlı bütün ağırlık vektörleri (3 modalitede 231 aday)."""
    k = round(1 / step)
    return [np.array(c) / k for c in itertools.product(range(k + 1), repeat=n) if sum(c) == k]


def read(m, sub):
    """Bir modelin tahmin tablosu. 'img:best' → her kat için o katta seçilen kodlayıcının satırları birleştirilir."""
    if not m.endswith(":best"):
        return pd.read_csv(RES / sub / f"{m}.csv")
    mod = m.split(":")[0]
    parts = [pd.read_csv(RES / sub / f"{mod}_{E.best_encoder(mod, k)}.csv") for k in range(5)]
    return pd.concat([d[d["fold"] == k] for k, d in enumerate(parts)])


def load(models, sub):
    """Modellerin olasılıklarını aynı satır sırasına (fold, sample_id) dizer → (ortak tablo, [n, M, 3] olasılık)."""
    dfs = [read(m, sub).sort_values(["fold", "sample_id"]).reset_index(drop=True) for m in models]
    for d in dfs[1:]:
        assert (d[["fold", "sample_id"]].to_numpy() == dfs[0][["fold", "sample_id"]].to_numpy()).all(), "satırlar eşleşmiyor"
    return dfs[0], np.stack([d[E.PCOLS].to_numpy() for d in dfs], 1)


def blend(P, w, keep=None):
    """P: [n, M, 3], w: [M] → [n, 3]. keep: hangi modaliteler var (yoksa ağırlığı kalanlara orantılı dağıtılır)."""
    w = w * (np.ones(len(w)) if keep is None else keep)
    w = w / w.sum() if w.sum() > 0 else (keep / keep.sum())   # bütün ağırlık düşen modalitedeyse: kalanlara eşit
    return (P * w[None, :, None]).sum(1)


def main(models):
    names = [m.replace(":", "_").split("_", 1)[0] for m in models]
    rid = "late-" + "+".join(names)
    va, Pv = load(models, "val")
    te, Pt = load(models, "oof")
    cand, chosen = simplex(len(models)), {}
    for k in sorted(te["fold"].unique()):
        v = (va["fold"] == k).to_numpy()
        y = va["y_true"].to_numpy()[v]
        f1 = [E.metrics(y, blend(Pv[v], w))["macro_f1"] for w in cand]
        chosen[int(k)] = cand[int(np.argmax(f1))]
        print(f"kat {k}: α = {dict(zip(names, chosen[int(k)].round(2)))}  doğrulama F1 {max(f1):.4f}")
    W = np.stack([chosen[int(k)] for k in te["fold"]])                       # satır başına kendi katının α'sı
    eq = np.ones(len(models)) / len(models)
    out = {rid: (Pt * W[:, :, None]).sum(1), rid.replace("late", "late_fixed"): blend(Pt, eq)}
    for n in range(1, len(models)):
        for drop in itertools.combinations(range(len(models)), n):
            keep = np.ones(len(models)); keep[list(drop)] = 0
            tag = "~no-" + "-".join(names[i] for i in drop)
            out[rid + tag] = np.stack([blend(Pt[i:i + 1], W[i], keep)[0] for i in range(len(Pt))])
            out[rid.replace("late", "late_fixed") + tag] = blend(Pt, eq, keep)
    (RES / "oof").mkdir(parents=True, exist_ok=True)
    for mid, p in out.items():
        d = te[["sample_id", "group_id", "fold", "y_true"]].copy()
        d["y_pred"], d["model_id"] = p.argmax(1), mid
        d[E.PCOLS] = p.astype("float32")
        d.to_csv(RES / "oof" / f"{mid}.csv", index=False, float_format="%.5f")
    (RES / "runs").mkdir(parents=True, exist_ok=True)
    (RES / "runs" / f"{rid}.alpha.json").write_text(json.dumps(
        {"models": models, "encoders_per_fold": {k: {n: E.best_encoder(n, k) for n, m in zip(names, models) if m.endswith(":best")}
                                                  for k in chosen},
         "alpha_per_fold": {k: dict(zip(names, w.tolist())) for k, w in chosen.items()}}, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:   # öz-denetim: ızgara, ağırlık dağıtımı
        assert len(simplex(3)) == 231 and all(abs(w.sum() - 1) < 1e-9 for w in simplex(3))
        P = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], float)
        assert np.allclose(blend(P, np.array([.5, .5, 0]), keep=np.array([0, 1, 1])), [[0, 1, 0]])
        assert np.allclose(blend(P, np.array([1, 0, 0]), keep=np.array([0, 1, 1])), [[0, .5, .5]])
        print("late --check ok")
    else:
        main(sys.argv[1:])
