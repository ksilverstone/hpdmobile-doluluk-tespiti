"""Teşhis (G-36): modeller yeni evde neden şans düzeyinde? Yalnız kayıtlı tahminleri okur, eğitim yapmaz.

    python src/diagnose.py <P2 klasörü> <DIAG_same klasörü> <DIAG_homenorm klasörü>
    python src/diagnose.py --hist <P2 klasörü> <DIAG_hist klasörü>      (G-39: 30 dk geçmiş denemesi, karar kuralı)
    python src/diagnose.py --p3 <results klasörü>                       (G-42: eğitim düzeni düzeltmesi, karar kuralı)
    python src/diagnose.py --p4 <results klasörü> <kol>                 (G-53: bağlam pilotu; çıkış kodu 0 geçti, 3 geçmedi)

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


def hist_rule(T, ch):
    """G-39 karar kuralı (koşudan önce yazıldı), yalnız doğrulama: önce HP'ler, sonra katlar ortalanır. Model başına geçer:
    ortalama fark ≥ +0,03 · en az 4 katta pozitif · kat 3 (doğrulama evi H4, ötekiler H5) pozitif · skor ≥ rastgele + 0,05.
    ch: kat başına doğrulama evinde rastgele tahminin Macro-F1'i."""
    rows = []
    for m, d in T.groupby("model"):
        g = d.groupby("kat")[["val_P2", "val_ev", "val_fark", "test_P2", "test_ev"]].mean()
        assert len(g) == D.N_FOLDS, f"{m}: eksik kat"
        v = g["val_fark"]
        rows.append({"model": m, **g.mean(), "artan_kat": int((v > 0).sum()), "H4_fark": v[3], "rastgele": np.mean(ch),
                     "geçti": bool(v.mean() >= .03 and (v > 0).sum() >= 4 and v[3] > 0 and g["val_ev"].mean() >= np.mean(ch) + .05)})
    return pd.DataFrame(rows)


P3_MODELS = ["img_resnet50", "env_tcn", "aud_patchtst", "fuse_early-img+env+aud"]


def p3_table(res, arms=None):
    """arms: {kol: klasör}; boşsa G-42 kolları. Denemenin bütün koşuları: kol × model × HP × kat. val_best = seçilen modelin skoru (protokolün kullandığı model),
    val_late = son 10 ölçümün ortalaması (seçim yok, bu yüzden 'en iyiyi seçme' şansından etkilenmez)."""
    rows = []
    for arm, folder in (arms or {a: f"DIAG_{a}" for a in ("p3a", "p3b", "p3c")}).items():
        for f in sorted((res / folder / "runs").glob("*@hp*/fold*.json")):
            d = json.loads(f.read_text()); v = [h["val_macro_f1"] for h in d["history"]]
            rows.append({"kol": arm, "model": d["model_id"], "hp": d["hp"], "kat": d["fold"], "val_best": d["best_val_macro_f1"],
                         "val_late": np.mean(v[-10:]), "best_olcum": int(np.argmax(v)), "coktu": d["collapsed"]})
    return pd.DataFrame(rows)


def p3_rule(T, old, new):
    """G-42 karar kuralı (koşudan önce yazıldı), yalnız doğrulama. 'new' kolu 'old' yerine geçer, eğer 4 model birlikte:
    ortalama val_best farkı ≥ +0,02 · en az 3 modelde pozitif · kat 3'te (doğrulama evi H4) pozitif · val_late farkı > 0."""
    P = T[T["model"].isin(P3_MODELS)].pivot_table(index=["model", "hp", "kat"], columns="kol", values=["val_best", "val_late"])
    b, l = (P[v][new] - P[v][old] for v in ("val_best", "val_late"))
    assert b.notna().all() and set(b.index.get_level_values("model")) == set(P3_MODELS), "eksik koşu"
    per = b.groupby("model").mean()                                     # önce HP ve kat, sonra modeller ortalanır
    h4 = b[b.index.get_level_values("kat") == 3].groupby("model").mean().mean()
    r = {"karşılaştırma": f"{old} → {new}", "ort_fark": per.mean(), "artan_model": int((per > 0).sum()), "H4_fark": h4,
         "late_fark": l.groupby("model").mean().mean()}
    r["geçti"] = bool(r["ort_fark"] >= .02 and r["artan_model"] >= 3 and h4 > 0 and r["late_fark"] > 0)
    return r, per


# G-53 pilot kuralları (koşudan önce yazıldı), yalnız doğrulama: kol → (karşılaştırıldığı kol, modeller, en az ortalama
# fark, en az kaç modelde pozitif, H4 katında pozitif olma şartı)
P4_RULES = {"p4a": ("p3", P3_MODELS, .03, 3, True), "p4b": ("p4a", ["img_resnet50", "aud_patchtst", P3_MODELS[3]], .01, 2, False),
            "p4c": ("p4a", ["env_tcn", P3_MODELS[3]], .02, 2, False), "p4d": ("p4b", ["env_tcn", P3_MODELS[3]], .02, 2, False)}


def p4_table(res):
    """P3 (aynı LR'ler: hp0–1) ve P4 kollarının koşuları. Ortam TCN'nin girdisi p4a ve p4b'de aynı olduğu için p4b'de
    yeniden eğitilmez; p4d ile karşılaştırılabilsin diye p4a satırları p4b'ye kopyalanır."""
    T = p3_table(res, {"p3": "P3", **{a: f"DIAG_{a}" for a in P4_RULES}})
    T = T[T["model"].isin(P3_MODELS) & T["hp"].isin([0, 1])]
    e = T[(T["kol"] == "p4a") & (T["model"] == "env_tcn")]
    return pd.concat([T, e.assign(kol="p4b")], ignore_index=True)


def p4_rule(T, new):
    """Kural: aynı model × LR × kat eşleştirilir; önce LR ve kat, sonra modeller ortalanır. Eksik koşu varsa hata verir."""
    old, models, gain, n_up, need_h4 = P4_RULES[new]
    P = T[T["model"].isin(models) & T["kol"].isin([old, new])].pivot(index=["model", "hp", "kat"], columns="kol", values=["val_best", "val_late"])
    assert len(P) == len(models) * 2 * D.N_FOLDS and P.notna().all().all(), f"{old} → {new}: eksik koşu"
    b, l = (P[v][new] - P[v][old] for v in ("val_best", "val_late"))
    per = b.groupby("model").mean()
    h4 = b[b.index.get_level_values("kat") == 3].groupby("model").mean().mean()     # doğrulama evi H4 olan kat
    ok = per.mean() >= gain and (per > 0).sum() >= n_up and (h4 > 0 or not need_h4)
    return {"karşılaştırma": f"{old} → {new}", "ort_fark": per.mean(), "gereken": gain, "artan_model": int((per > 0).sum()),
            "gereken_model": n_up, "H4_fark": h4, "late_fark": l.groupby("model").mean().mean(), "geçti": bool(ok)}, per


if __name__ == "__main__":
    if sys.argv[1] == "--p4":
        res, new = Path(sys.argv[2]), sys.argv[3]
        T = p4_table(res); r, per = p4_rule(T, new)
        out = res / "DIAG"; out.mkdir(exist_ok=True); f = lambda v: f"{v:.3f}"
        T.to_csv(out / "p4_runs.csv", index=False, float_format="%.4f")
        pd.DataFrame([r]).to_csv(out / f"p4_rule_{new}.csv", index=False, float_format="%.4f")
        print("Doğrulama Macro-F1, LR ve kat ortalaması (val_best = kullanılan model, val_late = son 10 ölçüm):")
        print(T.groupby(["model", "kol"])[["val_best", "val_late", "best_olcum"]].mean().unstack().to_string(float_format=f, na_rep="-"))
        print("\nModel başına fark:"); print(per.to_string(float_format=f))
        print("\nKural:"); print(pd.DataFrame([r]).to_string(index=False, float_format=f))
        print("Çöken koşular:", T.loc[T["coktu"], ["kol", "model", "hp", "kat"]].values.tolist() or "yok")
        sys.exit(0 if r["geçti"] else 3)
    if sys.argv[1] == "--p3":
        res = Path(sys.argv[2]); T = p3_table(res)
        a, pa = p3_rule(T, "p3a", "p3b"); base = "p3b" if a["geçti"] else "p3a"
        out = res / "DIAG"; out.mkdir(exist_ok=True); R = [a]; per = {a["karşılaştırma"]: pa}
        c, pc = p3_rule(T, "p3b", "p3c"); R.append(c); per[c["karşılaştırma"]] = pc
        if a["geçti"] and c["geçti"]:      # p3c, p3b'nin üstüne kurulu: ancak p3b geçtiyse seçilebilir
            base = "p3c"
        # takvimin denetimi: P2'nin en iyi doğrulama skoru (aynı model × HP × kat)
        p2 = lambda r: json.loads((res / "P2" / "runs" / f"{r.model}@hp{r.hp}" / f"fold{r.kat}.json").read_text())["best_val_macro_f1"]
        S = T[(T["kol"] == "p3a") & T["model"].isin(P3_MODELS)].copy(); S["P2"] = [p2(r) for r in S.itertuples()]
        T.to_csv(out / "p3_runs.csv", index=False, float_format="%.4f"); pd.DataFrame(R).to_csv(out / "p3_rule.csv", index=False, float_format="%.4f")
        f = lambda v: f"{v:.3f}"
        print("Doğrulama Macro-F1, HP ve kat ortalaması:"); print(T.groupby(["model", "kol"])[["val_best", "val_late", "best_olcum"]].mean().unstack().to_string(float_format=f))
        print("\nTakvim (P2 → p3a, val_best):"); print(S.groupby("model")[["P2", "val_best"]].mean().to_string(float_format=f))
        print("\nModel başına fark:"); print(pd.DataFrame(per).to_string(float_format=f))
        print("\nKural:"); print(pd.DataFrame(R).to_string(index=False, float_format=f))
        print("\nÇöken koşular:", T.loc[T["coktu"], ["kol", "model", "hp", "kat"]].values.tolist() or "yok")
        print(f"\nSEÇİLEN KOL: {base}" if (S["val_best"] - S["P2"]).groupby(S["model"]).mean().mean() >= -.02 else "\nTAKVİM P2'den > 0,02 KÖTÜ: karar yok, sahibe sor")
        sys.exit()
    if sys.argv[1:] == ["--check"]:
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 3000)
        assert f1(y, y) == 1 and abs(chance(y) - 1 / 3) < 0.02
        m = pd.DataFrame({"home": ["H1"] * 4 + ["H2"] * 4, "hour": [0, 0, 1, 0] * 2, "y": [2, 2, 0, 2, 1, 1, 0, 1]})
        assert (habit(m, np.array([0, 1, 2, 4, 5, 6]), np.array([3, 7])) == [2, 1]).all()
        T = pd.DataFrame([{"model": n, "hp": 0, "kat": k, "val_P2": .3, "val_ev": .3 + d, "val_fark": d, "test_P2": 0, "test_ev": 0}
                          for n, ds in {"iyi": [.05, .05, .05, .02, -.01], "H4 düşer": [.1, .1, .1, -.01, .1], "az": [.01] * 5}.items()
                          for k, d in enumerate(ds)])
        assert hist_rule(T, [.27] * 5).set_index("model")["geçti"].to_dict() == {"H4 düşer": False, "az": False, "iyi": True}
        assert not hist_rule(T, [.30] * 5)["geçti"].any()   # rastgeleye çok yakın skor geçemez
        mk = lambda up: pd.DataFrame([{"kol": a, "model": n, "hp": 0, "kat": k, "val_best": .3 + (a == "p3b") * up[i], "val_late": .3 + (a == "p3b") * up[i]}
                                      for a in ("p3a", "p3b") for i, n in enumerate(P3_MODELS) for k in range(5)])
        assert p3_rule(mk([.05, .03, .02, -.01]), "p3a", "p3b")[0]["geçti"] and not p3_rule(mk([.1, .1, -.01, -.01]), "p3a", "p3b")[0]["geçti"]
        X = mk([.05] * 4); X.loc[(X["kol"] == "p3b") & (X["kat"] == 3), "val_best"] = .29
        assert not p3_rule(X, "p3a", "p3b")[0]["geçti"]     # H4'te düşen kol geçemez
        def fake(new, up, h4=None):   # P4 kuralı: eski kol 0,30, yeni kol model başına up kadar yüksek
            old, ms, *_ = P4_RULES[new]
            return pd.DataFrame([{"kol": a, "model": n, "hp": h, "kat": k, "val_late": .3, "val_best":
                                  .3 + (a == new) * (h4 if h4 is not None and k == 3 else up[i])}
                                 for a in (old, new) for i, n in enumerate(ms) for h in (0, 1) for k in range(5)])
        ok = lambda new, *a: p4_rule(fake(new, *a), new)[0]["geçti"]
        assert ok("p4a", [.08, .05, .02, -.01]) and not ok("p4a", [.02] * 4) and not ok("p4a", [.1, .1, -.01, -.01])
        assert not ok("p4a", [.08] * 4, -.01)                          # H4 katında düşen kol geçemez
        assert ok("p4b", [.03, .02, -.01]) and not ok("p4b", [.05, -.001, -.001])
        assert ok("p4d", [.03, .02]) and not ok("p4d", [.08, -.01]) and not ok("p4c", [.01, .02])
        try:
            p4_rule(fake("p4a", [.1] * 4).iloc[:-1], "p4a"); raise SystemExit("eksik koşu yakalanmadı")
        except AssertionError:
            pass
        print("diagnose --check ok"); sys.exit()
    if sys.argv[1] == "--hist":   # G-39: 30 dk geçmiş denemesi, P2 ile aynı model × kat × HP'de eşleştirilmiş
        p2, hi = map(Path, sys.argv[2:4])
        meta = pd.read_parquet(D.PACK / "meta.parquet")
        T = t2(p2, hi)
        R = hist_rule(T, [chance(meta["y"][meta["home"] == D.VAL_HOME[k]].to_numpy()) for k in range(D.N_FOLDS)])
        out = p2.parent / "DIAG"; out.mkdir(exist_ok=True)
        T.to_csv(out / "hist_runs.csv", index=False, float_format="%.4f"); R.to_csv(out / "hist_rule.csv", index=False, float_format="%.4f")
        print(R.to_string(index=False, float_format=lambda v: f"{v:.3f}")); sys.exit()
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
