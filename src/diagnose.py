"""Teşhis (G-36): modeller yeni evde neden şans düzeyinde? Yalnız kayıtlı tahminleri okur, eğitim yapmaz.

    python src/diagnose.py <P2 klasörü> <DIAG_same klasörü> <DIAG_homenorm klasörü>

T1  Aynı ev      : model, tanıdığı evlerin sonraki günlerinde şansı ve "ev + saat" alışkanlığını geçiyor mu?
T2  Ev ölçekleme : her evi kendi seviyesine göre ölçeklemek, aynı model × kat × HP'de skoru değiştiriyor mu?
T3  Var / yok    : üç sınıf yerine "evde biri var mı?" sorusunda yeni evde bilgi var mı? (ROC-AUC, 0,5 = bilgi yok)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import evaluate as E  # noqa: E402

warnings.filterwarnings("ignore", message="y_pred contains classes")   # rastgele/az sınıflı evlerde beklenen durum
RUNS = [("img_resnet50", [0]), ("env_tcn", [0, 1]), ("aud_patchtst", [0, 1]), ("fuse_early-img+env+aud", [0, 1]),
        ("fuse_gated-img+env+aud", [0])]


def f1(y, pred):
    """E.metrics ile aynı makro kural (payı ≥%1 olan sınıflar)."""
    return E.metrics(np.asarray(y), np.eye(3)[np.asarray(pred)])["macro_f1"]


def chance(y, n=10):
    """Eşit olasılıklı rastgele tahminin Macro-F1'i."""
    rng = np.random.default_rng(0)
    return float(np.mean([f1(y, rng.integers(0, 3, len(y))) for _ in range(n)]))


def habit(meta, tr, te):
    """Sensörsüz referans: her (ev, saat) için eğitimdeki en sık sınıf. Model bunu geçemiyorsa sensörden değil,
    evin kimliğinden ve günlük rutininden öğreniyor demektir."""
    t = meta.iloc[tr].groupby(["home", "hour"])["y"].agg(lambda s: s.value_counts().idxmax())
    major = meta.iloc[tr].groupby("home")["y"].agg(lambda s: s.value_counts().idxmax())
    d = meta.iloc[te]
    return np.array([t.get((h, u), major[h]) for h, u in zip(d["home"], d["hour"])])


def t1(meta, res):
    """Skor ev ev hesaplanıp ortalanır: evler karıştırılırsa yalnız 'hangi ev' bilgisi bile skoru yükseltir."""
    tr, _, te = D.split_same(meta)
    d = meta.iloc[te]
    per = lambda pred: {h: f1(d["y"][d["home"] == h], np.asarray(pred)[(d["home"] == h).to_numpy()]) for h in sorted(d["home"].unique())}
    rows = {"rastgele": {h: chance(g["y"].to_numpy()) for h, g in d.groupby("home")}, "ev+saat alışkanlığı": per(habit(meta, tr, te))}
    for m, hps in RUNS:
        val = {hp: json.loads(f.read_text())["best_val_macro_f1"] for hp in hps
               if (f := res / "runs" / f"{m}@hp{hp}" / "fold0.json").exists()}
        if not val:
            print("eksik:", m); continue
        hp = max(val, key=val.get)   # HP yalnız doğrulamadan
        o = pd.read_csv(res / "oof_hp" / f"{m}@hp{hp}.csv").set_index("sample_id").loc[d["sample_id"]]
        rows[f"{m}@hp{hp}"] = per(o["y_pred"].to_numpy())
    T = pd.DataFrame(rows).T
    T["ort"] = T.mean(axis=1)
    T["şans farkı"] = T["ort"] - T.loc["rastgele", "ort"]
    return T


def t2(p2, hn):
    """Eşleştirilmiş fark: aynı model, kat ve HP; tek değişen ölçekleme. Karar yalnız doğrulama sütunundan."""
    rows = []
    for m, hps in RUNS:
        for hp in hps:
            for k in range(D.N_FOLDS):
                fs = [r / "runs" / f"{m}@hp{hp}" / f"fold{k}.json" for r in (p2, hn)]
                if not all(f.exists() for f in fs):
                    continue
                v = [json.loads(f.read_text())["best_val_macro_f1"] for f in fs]
                t = []
                for r in (p2, hn):
                    o = pd.read_csv(r / "oof_hp" / f"{m}@hp{hp}.csv")
                    o = o[o["fold"] == k]
                    t.append(f1(o["y_true"].to_numpy(), o["y_pred"].to_numpy()))
                rows.append({"model": m, "hp": hp, "kat": k, "val_P2": v[0], "val_ev": v[1], "test_P2": t[0], "test_ev": t[1]})
    T = pd.DataFrame(rows)
    if len(T):
        T["val_fark"], T["test_fark"] = T["val_ev"] - T["val_P2"], T["test_ev"] - T["test_P2"]
    return T


def t3(p2):
    """Kat başına ROC-AUC: skor = p(1) + p(2) = 'evde en az bir kişi var' olasılığı."""
    rows = []
    for f in sorted((p2 / "oof").glob("*.csv")):
        if "~no-" in f.name:
            continue
        o = pd.read_csv(f)
        a = [roc_auc_score(g["y_true"] > 0, g["p_class_1"] + g["p_class_2"]) for _, g in o.groupby("fold")]
        rows.append({"model": f.stem, "n_kat": len(a), "auc_ort": np.mean(a), "auc_min": min(a), "auc_max": max(a)})
    return pd.DataFrame(rows).sort_values("auc_ort", ascending=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 3000)
        assert f1(y, y) == 1 and abs(chance(y) - 1 / 3) < 0.02
        m = pd.DataFrame({"home": ["H1"] * 4 + ["H2"] * 4, "hour": [0, 0, 1, 0] * 2, "y": [2, 2, 0, 2, 1, 1, 0, 1]})
        assert (habit(m, np.array([0, 1, 2, 4, 5, 6]), np.array([3, 7])) == [2, 1]).all()
        print("diagnose --check ok"); sys.exit()
    p2, same, hn = map(Path, sys.argv[1:4])
    meta = pd.read_parquet(D.PACK / "meta.parquet")
    show = lambda T, **k: print(T.to_string(float_format=lambda v: f"{v:.3f}", **k))
    out = p2.parent / "DIAG"; out.mkdir(exist_ok=True)
    A, B, C = t1(meta, same), t2(p2, hn), t3(p2)
    for n, T in [("t1_same_home", A), ("t2_home_norm", B), ("t3_occupied_auc", C)]:
        T.to_csv(out / f"{n}.csv", float_format="%.4f")
    print("\nT1 aynı ev, test Macro-F1 (ev ev):"); show(A)
    print("\nT2 ev bazlı ölçekleme (kat ve HP ortalaması):")
    if len(B):
        show(B.groupby("model")[["val_P2", "val_ev", "val_fark", "test_P2", "test_ev", "test_fark"]].mean())
        print("kat başına ortalama val farkı:", B.groupby("kat")["val_fark"].mean().round(3).to_dict())
    print("\nT3 var/yok ROC-AUC, yeni evde (0,5 = bilgi yok):"); show(C, index=False)
