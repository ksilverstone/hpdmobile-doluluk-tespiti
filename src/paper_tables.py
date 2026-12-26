"""Makale tabloları: sayılar elle yazılmaz, kayıtlı sonuçlardan LaTeX'e çevrilir → reports/makale/tables/*.tex

    .venv/bin/python src/paper_tables.py            tabloları yazar, sonra makaleyi denetler
Denetim (check): her \\ref'in \\label'ı, her \\cite'ın kaynağı, her şekil/tablo dosyası var mı; her şekil ve tabloya
metinde atıf yapılmış mı (yönerge R§10); süslü parantezler dengeli mi.
"""
import json
import re
from pathlib import Path

import pandas as pd

import data as D
import evaluate as E
import models as M

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results" / "P3", ROOT / "reports" / "makale"
E.RES = RES                                    # best_encoder P3 kayıtlarını okusun
NAME = {"resnet50": "ResNet-50", "vit_small": "ViT-S/16", "swin_tiny": "Swin-T", "tcn": "TCN", "patchtst": "PatchTST", "tst": "TST"}


def write(name, cols, head, rows):
    """Basit booktabs tablosu. cols: LaTeX sütun tanımı."""
    body = "\n".join(" & ".join(map(str, r)) + r" \\" if r != "rule" else r"\midrule" for r in rows)
    (OUT / "tables" / f"{name}.tex").write_text(
        "% src/paper_tables.py üretir, elle değiştirme\n"
        f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{' & '.join(head)} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


def dataset():
    """Tablo: ev başına örnek, sınıf ve modalitelerin bulunma oranı."""
    d = pd.read_csv(RES / "tables" / "dataset.csv")
    n = lambda v: f"{int(v):,}"
    rows = [[r["Home"], "--" if pd.isna(r["Test fold"]) else int(r["Test fold"]), int(r["Hubs"]), n(r["Samples"]),
             n(r["0 people"]), n(r["1 person"]), n(r["2+ people"]), *(f"{r[f'{m} available (%)']:.1f}" for m in ("Image", "Environment", "Audio"))]
            for _, r in d.iterrows()]
    rows.insert(-1, "rule")
    write("dataset", "@{}lrrrrrrrrr@{}", ["Home", "Fold", "Hubs", "Samples", "0", "1", "2+", "Img", "Env", "Aud"], rows)


def folds():
    """Tablo: her katta test/doğrulama/eğitim evleri ve füzyona giren kodlayıcılar (yalnız doğrulama evinde seçilir)."""
    d = pd.read_csv(RES / "tables" / "dataset.csv").dropna(subset=["Test fold"])
    rows = []
    for k in range(5):
        te = list(d.loc[d["Test fold"] == k + 1, "Home"])
        tr = [h for h in d["Home"] if h not in te and h != D.VAL_HOME[k]]
        rows.append([k + 1, "+".join(te), D.VAL_HOME[k], ", ".join(tr), *(NAME[E.best_encoder(m, k)] for m in ("img", "env", "aud"))])
        log = json.loads(next((RES / "runs").glob(f"fuse_gated-img+env+aud@hp*/fold{k}.json")).read_text())
        assert [NAME[a] for _, a in log["mods"]] == rows[-1][4:], "füzyon başka kodlayıcıyla eğitilmiş"
    write("folds", "@{}rlllllll@{}".replace("llll@", "lll@"), ["Fold", "Test", "Val.", "Training", "Image enc.", "Env. enc.", "Audio enc."], rows)


def settings():
    """Tablo: 13 modelin girdisi, yapısı, parametre sayısı ve denenen öğrenme hızları. Yapı bilgisi model kodundan okunur."""
    p = pd.read_csv(RES / "tables" / "main_results.csv").set_index("Configuration")["Params (M)"]
    rows = [[f"Image -- {n}", "CNN" if n == "ResNet-50" else "Transformer", r"$3\times224\times224$", "ImageNet pre-trained (timm)",
             p[f"Image – {n}"], r"$10^{-5}$--$3\cdot10^{-4}$"] for n in ("ResNet-50", "ViT-S/16", "Swin-T")]
    for mod, label in (("env", "Environment"), ("aud", "Audio")):
        L, C = M.TS_SHAPE[mod]
        for a in ("tcn", "patchtst", "tst"):
            e = M.ts_encoder(a, C, L)
            cfg = (f"{sum(isinstance(m, M.nn.Conv1d) for m in e.net)} dilated causal layers, $k=3$, $d={e.dim}$" if a == "tcn" else
                   f"{len(e.enc.layers)} layers, 4 heads, $d={e.dim}$, " + (f"patch {e.patch}" if a == "patchtst" else f"{L // e.pool} tokens"))
            rows.append([f"{label} -- {NAME[a]}", "Conv." if a == "tcn" else "Transformer", rf"${L}\times{C}$", cfg,
                         p[f"{label} – {NAME[a]}"], r"$10^{-4}$--$3\cdot10^{-3}$"])
    enc, lr2 = "3 encoder outputs", r"inherited, $\times\{1, 0.3\}$"
    F = M.FEAT_DIM
    rows += [["Fusion -- Early", "MLP", f"{F['img']}+{F['env']}+{F['aud']} features", "2 hidden layers, 256 units", p["Fusion – Early"], r"$10^{-4}$--$3\cdot10^{-3}$"],
             ["Fusion -- Intermediate", "Cross-attention", enc, "4 heads, $d=256$, residual + LayerNorm", p["Fusion – Intermediate"], lr2],
             ["Fusion -- Late", "Weighted average", "3 class probabilities", r"$\alpha$ grid with step 0.05 (231 candidates)", p["Fusion – Late"], "--"],
             ["Fusion -- Gated", "Softmax gate", enc, "element-wise gate, $d=256$", p["Fusion – Gated"], lr2]]
    for i in (13 - 4, 6, 3):
        rows.insert(i, "rule")
    rows = [r if r == "rule" else [str(v).replace("–", "--") for v in r] for r in rows]
    write("settings", "@{}llllrl@{}", ["Model", "Type", "Input", "Configuration", "Params (M)", "Learning rates"], rows)


def main_results():
    """Ana sonuç tablosu (R§11.1): her satır ayrı yapılandırma, kat ortalaması ± SD; birleşik Macro-F1 ayrı sütunda (karıştırılmaz)."""
    d = pd.read_csv(RES / "tables" / "main_results.csv", dtype=str).fillna("--")
    f = pd.read_csv(RES / "metrics_fold.csv").groupby("model_id")["macro_precision"].agg(["mean", "std"])
    ids = ["img_resnet50", "img_vit_small", "img_swin_tiny", "env_tcn", "env_patchtst", "env_tst", "aud_tcn", "aud_patchtst", "aud_tst",
           *(f"{k}-img+env+aud" for k in ("fuse_early", "fuse_intermediate", "late", "fuse_gated")), "baseline_lr_hour"]
    pm = lambda s: re.sub(r"(\S+) ± (\S+)", r"\1{\\scriptsize$\\pm$\2}", s)
    rows = []
    for i, r in d.iterrows():
        pr = f"{f.loc[ids[i], 'mean']:.3f} ± {f.loc[ids[i], 'std']:.3f}" if i < len(ids) else "--"
        v = [r["Macro-F1"], pr, *(r[c] for c in ("Balanced acc.", "Accuracy", "Weighted F1", "ROC-AUC", "PR-AUC", "Macro-F1 (pooled)", "Params (M)", "Training (min/fold)", "Inference (ms/sample)"))]
        rows.append([r["Configuration"].replace("–", "--").replace("Environment", "Env.").replace("uniform random guess", "Random guess")] + [pm(x).replace("–", "--") for x in v])
        if i in (2, 5, 8, 12):
            rows.append("rule")
    write("main_results", "@{}l*{7}{c}crrr@{}", ["Configuration", "Macro-F1", "Precision", "Recall$^{a}$", "Accuracy", "Weighted F1", "ROC-AUC", "PR-AUC", "Pooled F1", "Params", "Train", "Infer."], rows)


ABL = [("all vs env+audio", "A1: without image", "Mostly from fold H4; $+0.5$ without it"), ("all vs image+audio", "A1: without environment", "Mostly from fold H4; $-0.3$ without it"),
       ("all vs image+env", "A1: without audio", "Small gain from audio, not significant"), ("all vs image only", "A1: image only", "No clear difference"),
       ("all vs env only", "A1: environment only", "Mostly from fold H4; $+0.9$ without it"), ("all vs audio only", "A1: audio only", "Sign changes between folds"),
       ("A2 cross-attention vs concat", "A2: concatenation", "Positive, but depends on the test method"), ("A3 learned vs fixed gate", "A3: fixed equal gate", "No evidence that the gate helps"),
       ("late tuned vs equal weights", "A5: equal late weights", "No evidence that tuning $\\alpha$ helps")]


def ablation():
    """Ablasyon tablosu (R§8.2). Δ = tam model − değişik model, yüzde puan: artı = çıkarılan bileşen işe yaramış."""
    s = pd.read_csv(RES / "stats.csv").set_index("comparison"); rows = []
    full = {"A1": "Gated", "A2": "Intermediate", "A3": "Gated", "A5": "Late"}
    for k, n, why in ABL:
        r = s.loc[k]
        rows.append([full[n[:2]], n, f"{r['f1_A']:.3f}", f"{r['f1_B']:.3f}", f"${100 * r['delta']:+.1f}$", f"{int(r['folds_up'])}/5", why])
    rows.insert(6, "rule")
    write("ablation", "@{}lllrrcl@{}".replace("lllrr", "llrrr"), ["Full model", "Variant", "Full", "Variant", "$\\Delta$", "Folds", "Interpretation"], rows)


def statistics():
    """Ek: istatistik tablosunun tamamı (R§9 sütunları)."""
    s, raw = pd.read_csv(RES / "tables" / "statistics.csv"), pd.read_csv(RES / "stats.csv"); f = lambda p: "$<$0.001" if p < .001 else f"{p:.3f}"
    rows = [[re.sub(r"\s+", " ", r["Comparison"]).replace("−", "$-$"), f"${r['Δ (pp)']:+.1f}$", "$" + r["95% CI (pp)"] + "$", *(f(raw.loc[i, c]) for c in ("p", "p_holm", "p_boot")),
             r["Effect size"].split("ratio ")[1]] for i, r in s.iterrows()]
    for i in (13, 12, 6):
        rows.insert(i, "rule")
    write("statistics", "@{}lrrrrrr@{}", ["Comparison", "$\\Delta$", "95\\% CI", "$p$", "Holm $p$", "Boot. $p^{a}$", "Odds ratio"], rows)


def fold_results():
    """Ek: her yapılandırmanın beş kattaki Macro-F1'i (R§9.1)."""
    d = pd.read_csv(RES / "metrics_fold.csv").pivot(index="model_id", columns="fold", values="macro_f1"); T = "img+env+aud"
    names = [*((f"img_{a}", f"Image -- {NAME[a]}") for a in ("resnet50", "vit_small", "swin_tiny")), "rule", *((f"env_{a}", f"Env. -- {NAME[a]}") for a in ("tcn", "patchtst", "tst")), "rule",
             *((f"aud_{a}", f"Audio -- {NAME[a]}") for a in ("tcn", "patchtst", "tst")), "rule", (f"fuse_early-{T}", "Early"), (f"fuse_intermediate-{T}", "Intermediate"), (f"late-{T}", "Late"), (f"fuse_gated-{T}", "Gated"), "rule",
             ("fuse_gated-env+aud", "Gated, env. + audio"), ("fuse_gated-img+aud", "Gated, image + audio"), ("fuse_gated-img+env", "Gated, image + env."), (f"fuse_concat-{T}", "Concatenation"),
             (f"fuse_gated_fixed-{T}", "Fixed gate"), (f"late_fixed-{T}", "Late, equal weights"), "rule", ("baseline_lr_hour", "Hour-only LR")]
    write("fold_results", "@{}lccccccc@{}", ["Configuration", "H1", "H3", "H4", "H5", "H2+H6", "Mean", "SD"],
          [n if n == "rule" else [n[1], *(f"{v:.3f}" for v in (*d.loc[n[0]], d.loc[n[0]].mean(), d.loc[n[0]].std(ddof=1)))] for n in names])


def journal(no):
    """Deney günlüğünün bir satırı. İlk turun (P2) dosyaları Drive'da olduğu için o sayılar buradan okunur."""
    return next(l for l in (ROOT / "docs" / "DENEY_GUNLUGU.md").read_text().splitlines() if l.startswith(f"| {no} "))


def sci(v):
    """0.0003 → 3e-4 (LaTeX)."""
    m, e = f"{v:.0e}".split("e"); return rf"${m}\cdot10^{{{int(e)}}}$"


def hyper():
    """Ek: her katta doğrulama evinde seçilen öğrenme hızı (füzyonda ölçek, late'te ağırlık) ve saklanan epoch (1'den sayılır)."""
    T, R, rows = "img+env+aud", RES / "runs", []
    def line(m, name):
        ch, o = json.loads((R / f"{m}.selected.json").read_text()), []
        for k in range(5):
            r = json.loads((R / f"{m}@hp{ch[str(k)]}" / f"fold{k}.json").read_text()); ep = max(r["history"], key=lambda e: e["val_macro_f1"])["epoch"] + 1
            o.append(f"{sci(r['lr']) if not isinstance(r['lr'], dict) else {.001: r'$\times 1$', .0003: r'$\times 0.3$'}[round(r['lr']['fusion_layers'], 6)]} / {ep}")
        rows.append([name, *o])
    for mod, lab, archs in (("img", "Image", ("resnet50", "vit_small", "swin_tiny")), ("env", "Env.", ("tcn", "patchtst", "tst")), ("aud", "Audio", ("tcn", "patchtst", "tst"))):
        for a in archs:
            line(f"{mod}_{a}", f"{lab} -- {NAME[a]}")
        rows.append("rule")
    for m, name in ((f"fuse_early-{T}", "Early"), (f"fuse_intermediate-{T}", "Intermediate"), (f"fuse_gated-{T}", "Gated"), ("fuse_gated-env+aud", "Gated, env. + audio"), ("fuse_gated-img+aud", "Gated, image + audio"),
                    ("fuse_gated-img+env", "Gated, image + env."), (f"fuse_concat-{T}", "Concatenation"), (f"fuse_gated_fixed-{T}", "Fixed gate")):
        line(m, name)
    al = json.loads((R / f"late-{T}.alpha.json").read_text())["alpha_per_fold"]
    rows += ["rule", ["Late, $\\alpha$ image / env. / audio", *(" / ".join(f"{al[str(k)][q]:.2f}" for q in ("img", "env", "aud")) for k in range(5))]]
    write("hyper", "@{}lccccc@{}", ["Configuration", "H1", "H3", "H4", "H5", "H2+H6"], rows)


def first_round():
    """Ek: ilk eğitim turu (P2) ile ana sonuçlar (P3), test Macro-F1. P2 günlükten (G-33, G-37), P3 metrics_fold.csv'den."""
    T = "img+env+aud"; M1 = pd.read_csv(RES / "metrics_fold.csv").groupby("model_id")["macro_f1"].mean(); a, b = journal("G-33"), journal("G-37")
    b = b[b.index("P2'nin eksikleri"):]
    get = lambda s, k: tuple(float(v.replace(",", ".")) for v in re.search(rf"(?<![\w~]){k} (0,\d+)\*{{0,2}} ?/ ?\*{{0,2}}(0,\d+)", s).groups())
    L = [(a, f"{m}_{x}", f"{m}_{x}", f"{lab} -- {NAME[x]}") for m, lab, xs in (("img", "Image", ("resnet50", "vit_small", "swin_tiny")), ("env", "Env.", ("tcn", "patchtst", "tst")), ("aud", "Audio", ("tcn", "patchtst", "tst"))) for x in xs]
    L += [(b, k, m, n) for k, m, n in (("early", f"fuse_early-{T}", "Fusion -- Early"), ("intermediate", f"fuse_intermediate-{T}", "Fusion -- Intermediate"), ("late", f"late-{T}", "Fusion -- Late"), ("gated", f"fuse_gated-{T}", "Fusion -- Gated"),
                                       ("concat", f"fuse_concat-{T}", "Concatenation"), ("gated_fixed", f"fuse_gated_fixed-{T}", "Fixed gate"), ("late_fixed", f"late_fixed-{T}", "Late, equal weights"))]
    L += [(a, "baseline_lr_hour", "baseline_lr_hour", "Hour-only LR")]
    d = {n: (*get(s, k), M1[m]) for s, k, m, n in L}; rows = [[n, f"{v[1]:.3f}", f"{v[2]:.3f}", f"{float(f'{v[2]:.3f}') - v[1]:+.3f}".replace("-", "$-$"), f"{v[0]:.3f}"] for n, v in d.items()]
    for i in (16, 13, 9, 6, 3):
        rows.insert(i, "rule")
    write("first_round", "@{}lcccc@{}", ["Configuration", "First round", "Final", "Change", "First round, pooled"], rows)
    return d


EXTRA = [  # (deney, değişiklik ve kapsam, ölçü, önceden yazılan kural, sonuç, karar, günlük satırı, günlükte aynen bulunması gereken sayılar)
    ("Same-home test", "All 6 homes in training; test: last 20\\% of each home", "Test", "$\\geq 0.395$ (random + 0.10)", "Image 0.348, env. 0.370, audio 0.353; gated 0.415, early 0.448", "Unimodal: not met", "G-37", ["ResNet-50 0,348", "ses PatchTST 0,353", "env TCN 0,370", "gated 0,415", "early 0,448", "(0,395)"]),
    ("Home-wise scaling", "Each home scaled with its own unlabelled statistics; 35 runs", "Val.", "$\\geq +0.020$", "$+0.0196$ per run, $+0.021$ per model", "Borderline, not adopted", "G-37", ["35 koşunun ortalaması +0,0196", "4 modelin ortalaması +0,021"]),
    ("30 min history", "Image and audio see 30 min instead of 10 s; 25 runs", "Val.", "$\\geq +0.030$ and $\\geq$ random + 0.05", "Audio $+0.020$, early $+0.034$, image $+0.043$; level below the limit", "Not met", "G-40", ["(+0,020, 3/5", "(+0,034, 4/5", "(+0,043, 5/5", "Hiçbir model kuralı geçmedi"]),
    ("Home-balanced loss", "Classes balanced inside every training home; 4 models", "Val.", "$\\geq +0.020$", "$+0.010$", "Not met", "G-44", ["p3a→p3b ort. +0,010 (eşik +0,02)"]),
    ("Hub shuffling", "Random hub order in training; 4 models", "Val.", "$\\geq +0.020$", "$+0.004$", "Not met", "G-44", ["p3b→p3c ort. +0,004"]),
    ("Hour of day", "Hour given to 4 deep models; 40 runs", "Val.", "$\\geq +0.030$", "$+0.025$ (test $+0.028$)", "Not met", "G-54", ["+0,025, gereken +0,030", "ort. +0,028"]),
]


def extra():
    """Ek: ana sonuçlara girmeyen ek deneyler, önceden yazılan kurallarıyla. Sayılar günlükteki satırda aranır."""
    for r in EXTRA:
        assert all(s in journal(r[6]) for s in r[7]), f"günlükle uyuşmuyor: {r[0]}"
    write("extra", "@{}" + "".join(c if c == "l" else rf">{{\raggedright\arraybackslash}}p{{{c}in}}" for c in ("1.0", "1.75", "l", "1.05", "1.5", "0.7")) + "@{}", ["Experiment", "Change and scope", "Score", "Rule written before", "Result", "Decision"], [r[:6] for r in EXTRA])


WHY = {"H1_044550": "Night; audio within the quietest 5\\% of the home", "H3_170010": "Image was right but had weight 0.05 in late fusion", "H4_113484": "Dark, no camera frame", "H5_010332": "Dark, no camera frame",
       "H6_215868": "Dark, no camera frame", "H6_178974": "Loud empty home; one audio hub working", "H6_163512": "Image was right but had weight 0 in late fusion", "H4_089406": "Light 7.7 SD from the training homes; all modalities wrong"}


def cases():
    """Hata örnekleri (R§5.1): kuralla seçilen 8 hata; gerçek, tahmin, güven, modalitelerin tahmini ve kapı ağırlıkları."""
    d = pd.read_csv(RES / "errors" / "cases.csv", parse_dates=["ts"]); c = ("0", "1", "2+")
    assert set(d["sample_id"]) == set(WHY)
    rows = [[chr(97 + i), r["home"], f"{r['ts']:%a %H:%M}", c[r["y"]], f"{c[r['pred_late']]} ({r['conf']:.2f})", " / ".join(c[r[f"pred_{m}"]] for m in ("img", "env", "aud")),
             " / ".join(f"{r[f'gate_{m}']:.2f}" for m in ("img", "env", "aud")), WHY[r["sample_id"]]] for i, r in d.iterrows()]
    rows.insert(5, "rule")
    write("cases", "@{}lllclccl@{}", ["", "Home", "Time", "True", "Late (conf.)", "Image / env. / audio", "Gate weights", "Observation"], rows)


def facts():
    """Bulgular metnindeki sayıların denetimi: beklenen ifade kayıtlardan yeniden kurulur ve metinde aynen aranır.
    R1 (dayanıklılık) dışında: onun kat dosyaları Drive'da, ortalamalar günlükten (G-49)."""
    t = (OUT / "makale.tex").read_text(); t = t[t.index(r"\section{Bulgular}"):t.index(r"\section{Tartışma}")]
    n = lambda v, k=3: f"{v:.{k}f}".replace(".", ",")
    pp = lambda v: "$" + f"{v:+.1f}".replace(".", "{,}") + "$"
    pc = lambda v: rf"\%{100 * v:.0f}"
    F = pd.read_csv(RES / "metrics_fold.csv"); g = F.groupby("model_id"); M1, SD = g["macro_f1"].mean(), g["macro_f1"].std(ddof=1); A = g["roc_auc_ovr_macro"].mean()
    X, T = F.pivot(index="model_id", columns="fold", values="macro_f1"), "img+env+aud"
    S = pd.read_csv(RES / "stats.csv").set_index("comparison"); d = 100 * S["delta"]
    C = pd.read_csv(RES / "tables" / "training_curves.csv").set_index("model_id"); C12 = C[~C.index.str.contains("concat|fixed|gated-img.aud|gated-img.env$|gated-env")]
    def val(m):
        ch = json.loads((RES / "runs" / f"{m}.selected.json").read_text())
        return [max(e["val_macro_f1"] for e in h) for h in hist(m, ch)]
    hist = lambda m, ch: [json.loads((RES / "runs" / f"{m}@hp{ch[str(k)]}" / f"fold{k}.json").read_text())["history"] for k in range(5)]
    V = {m: sum(val(m)) / 5 for m in ("img_resnet50", "img_vit_small", "env_tcn", "aud_tst", "aud_tcn", "aud_patchtst")}
    ln3 = sum(min(e["val_loss"] for e in h) < 1.0986 for m in C12.index for h in hist(m, json.loads((RES / "runs" / f"{m}.selected.json").read_text())))
    e = lambda f, **k: pd.read_csv(RES / "errors" / f"{f}.csv", **k)
    W, K, G, R = e("within_home"), e("darkness").query("frame == 'none'").set_index("home"), e("gates").set_index(["group", "gate"])["mean"], pd.read_csv(RES / "tables" / "roc_pr.csv")
    Q, CM, AG, B = e("class_gain").pivot(index="fusion", columns="class", values="delta_pp_fold_mean"), e("confusion_late", index_col=0), e("modality_agreement").query("fold == 'all'").set_index("modalities_right"), e("by_condition").set_index(["slice", "value"])
    P = e("class_shares").set_index(["source", "home"]); r = R[(R["model_id"] == f"late-{T}") & (R["class"] == "0 people")].iloc[0]
    L, E1, I, GT = (f"late-{T}", f"fuse_early-{T}", f"fuse_intermediate-{T}", f"fuse_gated-{T}")
    ex = lambda k: 100 * pd.Series(X.loc[GT] - X.loc[k]).drop(2).mean()          # H4 katı dışarıda
    assert len(C12) == 12 and V["aud_tst"] == min(V[k] for k in V if k.startswith("aud")) and S["p_holm"][:13].min() > .05 and (S["folds_up"][13:] == 0).all()
    want = [rf"{n(M1['baseline_lr_hour'])} $\pm$ {n(SD['baseline_lr_hour'])}", f"60 eğitimin {C12['folds_min_val_loss_in_first_3'].sum()}'", f"yalnız {ln3}'ünde",
            f"(gated füzyonda {int(C.loc[GT].filter(like='kept').min())}--{int(C.loc[GT].filter(like='kept').max())})",
            rf"({n(M1['img_resnet50'])} $\pm$ {n(SD['img_resnet50'])})", f"H4'te {n(X.loc['img_resnet50', 2])}, öteki katlarda {n(X.loc['img_resnet50'].drop(2).min())}--{n(X.loc['img_resnet50'].drop(2).max())}",
            f"ViT-S/16 {n(M1['img_vit_small'])}, Swin-T {n(M1['img_swin_tiny'])}", f"{n(A.filter(like='img_').drop(A.filter(like='fuse').index, errors='ignore').min(), 2)}--{n(A[['img_resnet50', 'img_vit_small', 'img_swin_tiny']].max(), 2)}",
            f"({n(V['img_vit_small'])}'e karşı {n(V['img_resnet50'])})", rf"TCN {n(M1['env_tcn'])} $\pm$ {n(SD['env_tcn'])}, TST {n(M1['env_tst'])}, PatchTST {n(M1['env_patchtst'])}",
            f"({n(A[['env_tcn', 'env_patchtst', 'env_tst']].min(), 2)}--{n(A[['env_tcn', 'env_patchtst', 'env_tst']].max(), 2)})", f"({n(V['env_tcn'])})", f"Testte {100 * (V['env_tcn'] - M1['env_tcn']):.0f} puan",
            rf"TST {n(M1['aud_tst'])} $\pm$ {n(SD['aud_tst'])}", f"PatchTST {n(M1['aud_patchtst'])}, TCN {n(M1['aud_tcn'])}", f"ROC-AUC {n(A['aud_tst'], 2)}'", f"({n(V['aud_tst'])})",
            f"son turda {n(C.loc[['aud_tcn', 'aud_patchtst', 'aud_tst'], 'final_train_loss'].min(), 2)}--{n(C.loc[['aud_tcn', 'aud_patchtst', 'aud_tst'], 'final_train_loss'].max(), 2)}",
            f"Late {n(M1[L])}, early {n(M1[E1])}, intermediate {n(M1[I])}, gated {n(M1[GT])}", f"{pp(d.iloc[0])}, {pp(d.iloc[1])}, {pp(d.iloc[2])} ve {pp(d.iloc[3])}",
            f"({pp(Q['0 people'].max())} ile {pp(Q['0 people'].min())} puan)", f"({pp(Q['2+ people'].min())} ile {pp(Q['2+ people'].max())} puan)", f"yalnız {pc(CM.iloc[0, 0] / CM.iloc[0].sum())}'ini tanır, {pc(CM.iloc[0, 2] / CM.iloc[0].sum())}'sına",
            f"birleşik tahminlerde {n(r['roc_auc_pooled'], 2)}, kat ortalamasında {n(r['roc_auc_fold_mean'], 2)}", f"{pc(AG.loc[0, 'share'])}'unda üç", f"pencerelerin {pc(AG.loc[1, 'late_accuracy'])}'ünü",
            f"görüntü çıkarılınca skor {n(M1[GT])}'den {n(M1['fuse_gated-env+aud'])}'a, ortam çıkarılınca {n(M1['fuse_gated-img+aud'])}'ye", f"yalnız ses çıkarılınca {n(M1['fuse_gated-img+env'])}'ya",
            f"{pp(d['all vs env+audio'])}'den {pp(ex('fuse_gated-env+aud'))}'e, ortamınki {pp(d['all vs image+audio'])}'ten {pp(ex('fuse_gated-img+aud'))}'e",
            f"Çapraz dikkat {n(M1[I])}, yan yana koyma {n(M1[f'fuse_concat-{T}'])} alır ({pp(d['A2 cross-attention vs concat'])} puan)", f"Skorlar {n(M1[GT])} ve {n(M1[f'fuse_gated_fixed-{T}'])}'dır ({pp(d['A3 learned vs fixed gate'])} puan)",
            f"Seçilen ağırlık {n(M1[L])}, eşit ağırlık {n(M1[f'late_fixed-{T}'])} alır ({pp(d['late tuned vs equal weights'])} puan)",
            f"A2 ({n(S.loc['A2 cross-attention vs concat', 'p_boot_holm'])})", f"karşılaştırması ({n(S.loc['all vs image+audio', 'p_boot_holm'])})",
            *(f"{pp(d[k])} puan" for k in ("best fusion vs hour only", "best unimodal vs hour only")), *("$[" + ";\\,".join(f"{100 * S.loc[k, c]:.1f}".replace(".", "{,}") for c in ("ci_low", "ci_high")) + "]$" for k in ("H1 best fusion vs best unimodal", "best fusion vs hour only", "best unimodal vs hour only")),
            f"ortalamasında {n(W['auc_occupied_late'].mean(), 2)}'dir; yalnız-saat modelinde {n(W['auc_occupied_hour'].mean(), 2)}'dur", f"H6'da tahminlerin {pc(P.loc[('late', 'H6'), '2'])}'i", f"gerçekte {pc(P.loc[('true', 'H1'), '0'])}'i boş olan H1'de {pc(P.loc[('late', 'H1'), '0'])}'sı",
            *(f"{h}'{s} {pc(K.loc[h, 'share_2plus_late'])} ({q}{pc(K.loc[h, 'share_2plus_true'])})" for h, s, q in (("H4", "te", "gerçekte "), ("H5", "te", ""), ("H6", "da", ""))),
            f"yalnız {pc((W['n_conf60'] * W['acc_conf60'].fillna(0)).sum() / W['n_conf60'].sum())}'i doğrudur", f"({pc(W.set_index('home').loc['H6', 'acc_conf60'])}), H3'te {pc(W.set_index('home').loc['H3', 'acc_conf60'])}'",
            f"hataların {pc(B.loc[('minutes since label change', '>60'), 'share_of_errors'])}'ü", "görüntü için {}, ortam için {}, ses için {}'dir".format(*(n(G['all', k], 2) for k in ("img", "env", "aud"))),
            f"ağırlığı {n(G['any camera frame', 'img'], 2)}'den {n(G['no camera frame', 'img'], 2)}'e iner, ortamınki {n(G['any camera frame', 'env'], 2)}'dan {n(G['no camera frame', 'env'], 2)}'ye", f"sapmanın ({n(SD[GT])})"]
    assert max(abs(G["gated correct", k] - G["gated wrong", k]) for k in ("img", "env", "aud")) < .015
    bad = [w for w in want if w not in t]
    assert not bad, "metinde kayıtla uyuşmayan sayı:\n" + "\n".join(bad)
    print(f"ok — Bulgular'daki {len(want)} ifade kayıtlarla aynı")
    # Özet + Tartışma + Sonuç
    full = (OUT / "makale.tex").read_text(); ab = full[full.index(r"\begin{abstract}") + 16:full.index(r"\end{abstract}")]
    sec = {"Özet": ab, "Tartışma": full[full.index(r"\section{Tartışma}"):full.index(r"\section[Sonuç]")], "Sonuç": full[full.index(r"\section[Sonuç]"):full.index(r"\bibliographystyle")]}
    sig = lambda f: pd.read_csv(RES.parent / f); H, Bg, D4 = sig("SIGNAL/ev_kisayolu.csv"), sig("SIGNAL/baglam.csv").set_index("girdi")["ort"], sig("DIAG/p4_adim1.csv")
    uni = [m for m in M1.index if m.split("_")[0] in ("img", "env", "aud")]; fus = [L, E1, I, GT]; hour = M1["baseline_lr_hour"]
    up = D4.groupby("kol")[["val", "test"]].mean().diff().loc["p4a"]; best = D4.loc[D4[D4.kol == "p4a"].groupby(["model", "kat"])["val"].idxmax()].groupby("model")["test"].mean()
    cnt = Bg.filter(like="saat+"); h4 = H["yalniz_ev"][:4]; rng = lambda s, k=3: f"{n(s.min(), k)}--{n(s.max(), k)}"
    ci = "$[" + ";\\,".join(f"{100 * S.iloc[0][c]:.1f}".replace(".", "{,}") for c in ("ci_low", "ci_high")) + "]$"
    assert len(uni) == 9 and len(cnt) == 8 and (best < hour).all() and hour == M1.max() and H["yalniz_ev"][4] > 1 and up["val"] < .030
    want = [("Özet", w) for w in (f"modelleri {rng(M1[uni])}, füzyonlar {rng(M1[fus])} Macro-F1", f"regresyon {n(hour)}'dir", f"{pp(d.iloc[0])} yüzde puandır", ci, f"{int(P.loc['true', 'n'].sum()):,} örnek".replace(",", ".") if "n" in P else "218.655 örnek")]
    want += [("Tartışma", w) for w in (f"ROC-AUC'si {rng(A[uni], 2)}'dur", f"{n(H['bilgisiz'][0], 2)}'dan {rng(h4, 2)}'e indirir", f"Macro-F1'ini {n(up['val'])} artırmış", f"artış {n(up['test'])}'dir", f"tablosu ise {rng(cnt, 2)} alır", f"{pc(AG.loc[0, 'share'])}'unda birlikte")]
    want += [("Sonuç", w) for w in (f"Macro-F1 {rng(M1[uni])}, rastgele", f"Füzyonun ({rng(M1[fus])})", f"{pp(d.iloc[0])} puan", ci, f"({pp(d['A2 cross-attention vs concat'])} puan)", f"yalnız {pc(CM.iloc[0, 0] / CM.iloc[0].sum())}'i doğru", f"kullanan model {n(hour)} ile")]
    bad = [w for w in want if w[1] not in sec[w[0]]]; words = len(ab.split())
    assert not bad, f"kayıtla uyuşmayan sayı: {bad}"
    assert 150 <= words <= 250, f"özet {words} sözcük"
    print(f"ok — Özet ({words} sözcük), Tartışma ve Sonuç'taki {len(want)} ifade kayıtlarla aynı")


def check():
    """Makalenin derlemeden yakalanabilecek hataları."""
    t = re.sub(r"(?<!\\)%.*", "", (OUT / "makale.tex").read_text())
    bib = set(re.findall(r"@\w+\{([^,]+),", (OUT / "refs.bib").read_text()))
    cites = {c.strip() for g in re.findall(r"\\cite\{([^}]+)\}", t) for c in g.split(",")}
    labels, refs = re.findall(r"\\label\{([^}]+)\}", t), set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", t))
    files = [OUT / "tables" / f"{x}.tex" for x in re.findall(r"\\input\{tables/([^}]+)\}", t)] + \
            [ROOT / "reports/figures/final" / x for x in re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", t)]
    assert cites == bib, f"kaynak uyuşmuyor: {cites ^ bib}"
    assert len(labels) == len(set(labels)) and refs <= set(labels), f"etiketsiz atıf: {refs - set(labels)}"
    assert not (u := [x for x in labels if x[:4] in ("fig:", "tab:") and x not in refs]), f"metinde anılmayan: {u}"
    assert not (miss := [f for f in files if not f.exists()]), miss
    assert t.count("{") == t.count("}") and t.count("$") % 2 == 0
    env = re.findall(r"\\(begin|end)\{([^}]+)\}", t)
    stack = []
    for k, e in env:
        stack.append(e) if k == "begin" else (_ for _ in ()).throw(AssertionError(e)) if stack.pop() != e else None
    assert not stack
    todo = [l.strip() for l in (OUT / "makale.tex").read_text().splitlines() if "TODO" in l]
    print("EKSİK:", *todo, sep="\n  ") if todo else None
    print(f"ok — {len(bib)} kaynak, {len(files)} şekil/tablo dosyası, ~{len(re.sub(r'\\\\[a-zA-Z]+|[{}$&]', ' ', t).split())} sözcük")


if __name__ == "__main__":
    for f in (dataset, folds, settings, main_results, ablation, statistics, fold_results, hyper, first_round, extra, cases, facts, check):
        f()
