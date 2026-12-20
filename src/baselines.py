"""Basit referans modeller (yönerge R§5 "majority-class veya uygun Logistic Regression") — CPU, Mac'te ~10 dk.

    majority        eğitimin en sık sınıfı (olasılık = eğitim sınıf payları). "Hiçbir şey öğrenmeyen" alt sınır.
    lr_img          lojistik regresyon, görüntü elle özellikleri (A)
    lr_env          lojistik regresyon, ortam 30 dk özetleri (B)
    lr_aud          lojistik regresyon, ses özetleri (C)
    lr_img_env      A ⊕ B özellikleri tek modelde (en basit erken füzyon referansı)
    lr_img_env_aud  A ⊕ B ⊕ C: üç modalitenin özellikleri tek modelde (fuse_early'nin doğrusal karşılığı, G-32)
    lr_hour         yalnız günün saati. Kısayol kontrolü: model "gece = herkes evde" kuralını mı öğreniyor? (fig02)
                    Derin modeller bunu belirgin geçemiyorsa sensörlerden değil saatten öğreniyor demektir.

Her katta: ölçek ve model yalnız eğitim örneklerine fit edilir; C ∈ {0.01, 1} iç doğrulamada Macro-F1 ile seçilir
(R§3.2 "en az iki hiperparametre"); test tahmini seçilen ayarla. Sınıf ağırlığı = eğitim katından ("balanced").
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from data import N_FOLDS, features, fit_norm, load, split  # noqa: E402
from evaluate import RES, save_oof, summary  # noqa: E402

SEED = 42
CS = [0.01, 1.0]


def hour_feats(meta, idx):
    """Saat → sin/cos (23 ile 0 yan yana) + 24'lük one-hot."""
    h = meta["hour"].to_numpy()[idx]
    return np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), np.eye(24)[h]].astype("float32")


def fit_lr(Xtr, ytr, Xva, yva):
    """C'yi doğrulamada seç. Dönen: seçilen model, her C'nin doğrulama Macro-F1'i."""
    best, log = None, {}
    for C in CS:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced",
                                                               random_state=SEED))
        m.fit(Xtr, ytr)
        log[C] = f1_score(yva, m.predict(Xva), average="macro")
        if best is None or log[C] > log[best[0]]:
            best = (C, m)
    return best[1], best[0], log


def main():
    P = load()
    meta = P["meta"]
    y = meta["y"].to_numpy()
    runs = {}
    for k in range(N_FOLDS):
        t0 = time.time()
        tr, va, te = split(meta, k)
        st = fit_norm(P, tr)
        F = {s: features(P, ix, st) for s, ix in [("tr", tr), ("va", va), ("te", te)]}
        for s, ix in [("tr", tr), ("va", va), ("te", te)]:
            F[s]["hour"] = hour_feats(meta, ix)
            F[s]["img_env"] = np.c_[F[s]["img"], F[s]["env"]]
            F[s]["img_env_aud"] = np.c_[F[s]["img"], F[s]["env"], F[s]["aud"]]
        prior = np.bincount(y[tr], minlength=3) / len(tr)
        save_oof("baseline_majority", meta, te, np.tile(prior, (len(te), 1)), k)
        for name in ["img", "env", "aud", "img_env", "img_env_aud", "hour"]:
            m, C, log = fit_lr(F["tr"][name], y[tr], F["va"][name], y[va])
            save_oof(f"baseline_lr_{name}", meta, te, m.predict_proba(F["te"][name]), k)
            runs.setdefault(f"baseline_lr_{name}", {})[k] = {"C": C, "val_macro_f1": log, "n_features": F["tr"][name].shape[1]}
        print(f"kat {k}: {time.time() - t0:.0f} sn")
    (RES / "runs").mkdir(parents=True, exist_ok=True)
    (RES / "runs" / "baselines.json").write_text(json.dumps(runs, indent=1, default=str))
    cols = ["model_id", "macro_f1_pooled", "macro_f1_mean", "macro_f1_sd", "balanced_accuracy_pooled", "roc_auc_ovr_macro_pooled"]
    print(summary()[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
