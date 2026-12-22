"""Ortak çıktı sözleşmesi ve metrikler (yönerge R§5).

Her model her dış kat için test örneklerinin tahminini aynı biçimde yazar → results/oof/<model_id>.csv:
    sample_id, group_id (ev), fold, y_true, y_pred, p_class_0, p_class_1, p_class_2, model_id
Bütün metrik, istatistik ve şekiller yalnız bu dosyalardan üretilir; rapora elle sayı yazılmaz.

İki ayrı özet (R§5.1 "karıştırılmaz"):
    fold  : her katta ayrı metrik → ortalama ± örnek std (ddof=1)
    pooled: 5 katın bütün test tahminleri birleştirilip tek seferde metrik (OOF)
Ana metrik: Macro-F1. {H2+H6} katında 2+ sınıfı neredeyse yok (91 örnek, %0,2); kat metriğinde ≥%1 payı olan
sınıflar sayılır, pooled metrik hep 3 sınıflıdır.

Kullanım:  python src/evaluate.py        → results/metrics_fold.csv, results/metrics_summary.csv (+ ekran tablosu)
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))  # Colab'da Drive klasörü
CLASSES = [0, 1, 2]
PCOLS = [f"p_class_{c}" for c in CLASSES]
ARCHS = {"img": ["resnet50", "vit_small", "swin_tiny"], "env": ["tcn", "patchtst", "tst"], "aud": ["tcn", "patchtst", "tst"]}


def best_encoder(mod, fold):
    """Füzyonda kullanılacak kodlayıcı (R§2.3: kodlayıcı seçimi yalnız iç doğrulamada): bu katta, seçilen HP'deki iç
    doğrulama Macro-F1'i en yüksek tek modalite modeli. Kat bazında seçilir; 5 katın ortalaması kullanılsaydı kat 3'ün
    doğrulama evi H4 (= kat 2'nin test evi) kat 2'nin seçimine sızardı."""
    score = {}
    for arch in ARCHS[mod]:
        hp = json.loads((RES / "runs" / f"{mod}_{arch}.selected.json").read_text())[str(fold)]
        score[arch] = json.loads((RES / "runs" / f"{mod}_{arch}@hp{hp}" / f"fold{fold}.json").read_text())["best_val_macro_f1"]
    return max(score, key=score.get)


def save_oof(model_id, meta, idx, proba, fold, sub="oof", extra=None):
    """Bir katın tahminlerini modelin dosyasına ekler (aynı kat varsa üzerine yazar: yeniden koşu güvenli).
    sub="oof": dış kat test tahmini · "val": iç doğrulama tahmini (late fusion α'sı ve HP seçimi bundan).
    extra: ek sütunlar (ör. gated füzyonun örnek başına gate değeri)."""
    d = RES / sub
    d.mkdir(parents=True, exist_ok=True)
    m = meta.iloc[idx]
    df = pd.DataFrame({"sample_id": m["sample_id"].to_numpy(), "group_id": m["home"].to_numpy(), "fold": fold,
                       "y_true": m["y"].to_numpy(), "y_pred": proba.argmax(1), "model_id": model_id})
    df[PCOLS] = proba.astype("float32")
    for k, v in (extra or {}).items():
        df[k] = v
    f = d / f"{model_id}.csv"
    if f.exists():
        old = pd.read_csv(f)
        df = pd.concat([old[old["fold"] != fold], df], ignore_index=True)
    df.to_csv(f, index=False, float_format="%.5f")


def metrics(y, p):
    """y: gerçek sınıf, p: [n, 3] olasılık. Makro ortalamaya yalnız örneklerin ≥%1'ini oluşturan sınıflar girer
    (vize bölme kuralı: {H2+H6} testinde 2+ yalnız 91 örnek, %0,2 → o katın macro-F1'i 2 sınıflı). Pooled hep 3 sınıflı."""
    pred = p.argmax(1)
    lab = [c for c in CLASSES if (y == c).mean() >= 0.01]
    r = {"n": len(y), "accuracy": accuracy_score(y, pred), "balanced_accuracy": recall_score(y, pred, labels=lab, average="macro", zero_division=0),  # Macro-F1 ile aynı sınıflar (G-41)
         "macro_f1": f1_score(y, pred, labels=lab, average="macro", zero_division=0),
         "macro_precision": precision_score(y, pred, labels=lab, average="macro", zero_division=0),
         "macro_recall": recall_score(y, pred, labels=lab, average="macro", zero_division=0),
         "weighted_f1": f1_score(y, pred, labels=lab, average="weighted", zero_division=0)}
    Y = np.eye(3)[y][:, lab]
    # ROC-AUC / PR-AUC: one-vs-rest, sınıf başına hesaplanıp eşit ağırlıkla ortalanır (macro); tanımı raporda
    r["roc_auc_ovr_macro"] = roc_auc_score(Y, p[:, lab], average="macro") if len(lab) > 1 else np.nan
    r["pr_auc_macro"] = average_precision_score(Y, p[:, lab], average="macro")
    for c in CLASSES:
        r[f"f1_class_{c}"] = f1_score(y == c, pred == c, zero_division=0) if c in lab else np.nan
    return r


def evaluate(model_id):
    """Bir modelin OOF dosyası → kat tablosu ve pooled satırı."""
    df = pd.read_csv(RES / "oof" / f"{model_id}.csv")
    rows = [{"model_id": model_id, "fold": int(k), **metrics(d["y_true"].to_numpy(), d[PCOLS].to_numpy())}
            for k, d in df.groupby("fold")]
    pooled = {"model_id": model_id, "fold": "pooled", **metrics(df["y_true"].to_numpy(), df[PCOLS].to_numpy())}
    return pd.DataFrame(rows), pooled


def summary():
    """Bütün modeller: her metrik için kat ortalaması ± std ve pooled değer."""
    folds, pooled = [], []
    for f in sorted((RES / "oof").glob("*.csv")):
        a, b = evaluate(f.stem)
        folds.append(a); pooled.append(b)
    F = pd.concat(folds, ignore_index=True)
    F.to_csv(RES / "metrics_fold.csv", index=False, float_format="%.4f")
    keys = ["macro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "roc_auc_ovr_macro", "pr_auc_macro"]
    S = []
    for p in pooled:
        d = F[F["model_id"] == p["model_id"]]
        row = {"model_id": p["model_id"], "n_folds": len(d)}
        for k in keys:
            row[f"{k}_mean"], row[f"{k}_sd"], row[f"{k}_pooled"] = d[k].mean(), d[k].std(ddof=1), p[k]
        S.append(row)
    S = pd.DataFrame(S).sort_values("macro_f1_pooled", ascending=False)
    S.to_csv(RES / "metrics_summary.csv", index=False, float_format="%.4f")
    return S


if __name__ == "__main__":
    # öz-test: kusursuz tahmin = 1, sınıf eksik katta metrik tanımlı kalır
    y = np.array([0, 1, 1, 0] * 30); p = np.eye(3)[y]
    r = metrics(y, p)
    assert r["macro_f1"] == 1 and r["roc_auc_ovr_macro"] == 1 and np.isnan(r["f1_class_2"])
    S = summary()
    cols = ["model_id", "macro_f1_pooled", "macro_f1_mean", "macro_f1_sd", "balanced_accuracy_pooled", "roc_auc_ovr_macro_pooled"]
    print(S[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
