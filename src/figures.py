"""Sonuç grafikleri (yönerge R§5.1, R§8, R§9, R§11) → reports/figures/final/{fig8_training_curves,fig8b_ablation_curves,fig9_performance,roc_pr,ablation,forest}.{pdf,png}

    RESULTS_DIR=results/P3 python src/evaluate.py    önce metrik tabloları
    python src/figures.py                            sonra grafikler (+ results/P3/tables/*.csv)

Girdi: metrics_fold.csv, stats.csv, kayıtlı test tahminleri ve koşu kayıtları (runs/*/fold*.json). Hiçbir sayı elle yazılmaz.
Renk anlamı bütün makalede aynı (schemes.py): sarı = görüntü, pembe = ortam, mor = ses, koyu = füzyon, gri = referans.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

os.environ.setdefault("RESULTS_DIR", str(Path(__file__).resolve().parents[1] / "results" / "P3"))
sys.path.insert(0, str(Path(__file__).parent))
import evaluate as E  # noqa: E402
from schemes import COL, INK, MUTED, plt, save  # noqa: E402
from stats import PAIRS, read  # noqa: E402

REF, GRID = "#8b8a85", "#e4e3df"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False, "axes.titlesize": 8, "axes.titleweight": "bold"})
T = "img+env+aud"
MODELS = [("img_resnet50", "ResNet-50", "img"), ("img_vit_small", "ViT-S/16", "img"), ("img_swin_tiny", "Swin-T", "img"),
          ("env_tcn", "TCN", "env"), ("env_patchtst", "PatchTST", "env"), ("env_tst", "TST", "env"),
          ("aud_tcn", "TCN", "aud"), ("aud_patchtst", "PatchTST", "aud"), ("aud_tst", "TST", "aud"),
          (f"fuse_early-{T}", "Early", "fuse"), (f"fuse_intermediate-{T}", "Intermediate", "fuse"), (f"late-{T}", "Late", "fuse"), (f"fuse_gated-{T}", "Gated", "fuse"),
          ("baseline_lr_hour", "Hour-only LR", "ref")]
GROUP = {"img": "Image", "env": "Environment", "aud": "Audio", "fuse": "Fusion", "ref": "Reference"}
C = {k: v[0] for k, v in COL.items()} | {"fuse": INK, "ref": REF}
FOLD = ["H1", "H3", "H4", "H5", "H2+H6"]


def chance():
    """Girdiye bakmadan üç sınıfı eşit olasılıkla söyleyen tahminin beklenen Macro-F1'i (kat ortalaması): F1_c = 2pq/(p+q), q = 1/3."""
    y = read("env_tcn"); r = []
    for _, d in y.groupby("fold"):
        p = d["y_true"].value_counts(normalize=True)
        p = p[p >= .01]
        r.append((2 * p / 3 / (p + 1 / 3)).mean())
    return np.mean(r)


def selected(m):
    """Modelin beş kattaki seçilmiş koşularının kaydı (seçim: o katın doğrulama evinde en iyi öğrenme hızı)."""
    ch = json.loads((E.RES / "runs" / f"{m}.selected.json").read_text())
    return [json.loads((E.RES / "runs" / f"{m}@hp{ch[str(k)]}" / f"fold{k}.json").read_text()) for k in range(5)]


def cost(m):
    """Kat başına (parametre M, eğitim dk, çıkarım ms/örnek). Late füzyon ayrıca eğitilmez: o katta seçilen üç tekli modelin toplamı."""
    if m.startswith("late"):
        a = json.loads((E.RES / "runs" / f"{m}.alpha.json").read_text())
        return np.array([np.sum([cost(f"{mo}_{arch}")[k] for mo, arch in a["encoders_per_fold"][str(k)].items()], 0) for k in range(5)])
    return np.array([[d["params_total"] / 1e6, d["train_sec"] / 60, d["infer_ms_per_sample"]] for d in selected(m)])


def curves(cells, name, f1_rows, h):
    """Fig. 8: eğitim/doğrulama kaybı, epoch başına; kalın çizgi 5 katın ortalaması, bant en düşük–en yüksek kat.
    Üçgen: katların seçilen (doğrulama Macro-F1'i en yüksek) epoch'u. f1_rows: altta doğrulama Macro-F1'i çizilecek gruplar."""
    nr, nc = len(cells), len(cells[0]); fig, ax = plt.subplots(nr + bool(f1_rows), nc, figsize=(7.16, h), layout="constrained", sharex=True, squeeze=False)
    R, x = [], np.arange(1, 21)
    for i, row in enumerate(cells):
        for j, (m, n, g) in enumerate(row):
            H = [d["history"] for d in selected(m)]; q = ax[i, j]
            assert all(len(v) == 20 for v in H), m
            tr, va, f1 = (np.array([[e[k] for e in v] for v in H]) for k in ("train_loss", "val_loss", "val_macro_f1"))
            for v, ls in ((tr, "-"), (va, (0, (3, 1.2)))):
                q.fill_between(x, v.min(0), v.max(0), color=C[g], alpha=.16, lw=0); q.plot(x, v.mean(0), color=C[g], ls=ls, lw=1.5)
            q.axhline(np.log(3), color=MUTED, lw=.8, ls=":")
            best = f1.argmax(1) + 1; u, c = np.unique(best, return_counts=True)
            q.scatter(u, np.full(len(u), .06), marker="^", s=9 * c, color=INK, transform=q.get_xaxis_transform(), zorder=5, clip_on=False)
            q.set_title(n if g == "fuse" else f"{GROUP[g]} – {n}", fontsize=7); lim = (.04, 9); assert lim[0] < min(tr.min(), va.min()) and max(tr.max(), va.max()) < lim[1], (m, tr.min(), va.max())
            q.set(yscale="log", ylim=lim, yticks=[.1, .3, 1, 3], yticklabels=["0.1", "0.3", "1", "3"]); q.minorticks_off(); q.grid(axis="y")
            R.append((m, tr[:, -1].mean(), va.min(1).mean(), va[:, -1].mean(), np.median(va.argmin(1) + 1), (va.argmin(1) < 3).sum(), *best))
            if f1_rows:
                b = ax[-1, j]; b.plot(x, f1.mean(0), color=C[g], lw=1.5, ls=["-", (0, (4, 1.5)), (0, (1, 1.2))][i], label=n); b.set_ylim(.1, .5)
    for q in ax[-1]:
        q.set(xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
    for i in range(nr):
        ax[i, 0].set_ylabel("Loss (log scale)")
    if f1_rows:
        ax[-1, 0].set_ylabel("Validation Macro-F1")
        for q, t in zip(ax[-1], f1_rows):
            q.set_title(f"{t}: validation score", fontsize=7); q.grid(axis="y"); q.legend(fontsize=5.6, loc="lower center", ncol=3, handlelength=1.7, columnspacing=.7, handletextpad=.4, borderaxespad=.1)
    fig.supxlabel("Loss: solid = training, dashed = validation home; line = mean of 5 folds, band = min–max; dotted = loss of a uniform guess (ln 3).\n"
                  "Triangles: epochs kept in the five folds (highest validation Macro-F1; size = number of folds).", fontsize=6.3, color=MUTED)
    save(fig, name)
    return pd.DataFrame(R, columns=["model_id", "final_train_loss", "min_val_loss", "final_val_loss", "median_epoch_of_min_val_loss", "folds_min_val_loss_in_first_3", *[f"kept_epoch_fold{k}" for k in range(5)]])


def performance(F, ch):
    """Fig. 9: her yapılandırmanın kat ortalaması ± SD'si ve tek tek katları. SD yayılımı gösterir, güven aralığı değildir."""
    fig, ax = plt.subplots(figsize=(7.16, 2.45), layout="constrained")
    x, pos = 0, {}
    for i, (m, _, g) in enumerate(MODELS):
        x += 1 + .7 * (i > 0 and MODELS[i - 1][2] != g); pos.setdefault(g, []).append(x)
        v = F.loc[F["model_id"] == m].sort_values("fold")["macro_f1"].to_numpy()
        assert len(v) == 5, m
        ax.bar(x, v.mean(), .66, color=C[g], alpha=.32, zorder=2); ax.plot([x - .33, x + .33], [v.mean()] * 2, color=C[g], lw=2, zorder=3)
        ax.errorbar(x, v.mean(), v.std(ddof=1), color=INK if g != "fuse" else MUTED, lw=1, capsize=2.5, zorder=4)
        ax.scatter(x + np.linspace(-.2, .2, 5), v, s=9, color=C[g], edgecolor="white", lw=.5, zorder=5)
        ax.text(x, .012, f"{v.mean():.2f}", ha="center", fontsize=6.5, color=INK, zorder=6)
    ax.axhline(ch, color=MUTED, lw=1, ls="--", zorder=1); ax.text(1.006, ch, f"random\nguess\n{ch:.3f}", transform=ax.get_yaxis_transform(), fontsize=6.5, color=MUTED, va="center")
    P = [p for g in pos.values() for p in g]
    ax.set_xticks(P, [n for _, n, _ in MODELS], rotation=30, ha="right", rotation_mode="anchor"); ax.tick_params(axis="x", length=0)
    for g, p in pos.items():
        ax.text(np.mean(p), .56, GROUP[g], ha="center", fontsize=7.5, fontweight="bold", color=INK)
    ax.set(ylim=(0, .59), xlim=(.4, x + .6), ylabel="Test Macro-F1 (unseen homes)"); ax.grid(axis="y")
    save(fig, "fig9_performance")


def roc_pr():
    """ROC ve PR eğrileri (tek sütun), sınıf başına bire-karşı-hepsi, beş katın birleşik test tahminleri. Paneldeki sayılar:
    birleşik AUC (üst) ve AP (alt), lejant sırasıyla."""
    names = ["0 people", "1 person", "2+ people"]
    S = [("Late fusion", f"late-{T}", INK, "-"), ("Env. TCN", "env_tcn", C["env"], "-"), ("Hour-only LR", "baseline_lr_hour", REF, (0, (4, 1.5)))]
    fig, ax = plt.subplots(2, 3, figsize=(3.5, 2.75), layout="constrained", sharey=True)
    R, num = [], {}
    for n, m, col, ls in S:
        d = pd.read_csv(E.RES / "oof" / f"{m}.csv")
        for c in range(3):
            y, p = (d["y_true"] == c).to_numpy(), d[f"p_class_{c}"].to_numpy()
            auc, ap = roc_auc_score(y, p), average_precision_score(y, p); 
            k = [(roc_auc_score(g["y_true"] == c, g[f"p_class_{c}"]), average_precision_score(g["y_true"] == c, g[f"p_class_{c}"])) for _, g in d.groupby("fold") if .01 <= (g["y_true"] == c).mean() < 1]
            R.append((m, names[c], auc, ap, *np.mean(k, 0), len(k), y.mean()))
            fpr, tpr, _ = roc_curve(y, p); ax[0, c].plot(fpr, tpr, color=col, ls=ls, lw=1.2, label=n); num.setdefault((0, c), []).append(auc); num.setdefault((1, c), []).append(ap)
            pr, rc, _ = precision_recall_curve(y, p); i = np.unique(np.linspace(0, len(pr) - 1, 4000).astype(int))
            ax[1, c].plot(rc[i], pr[i], color=col, ls=ls, lw=1.2)
            ax[0, c].set_title(names[c], fontsize=6.5)
            if m == S[-1][1]:
                ax[0, c].plot([0, 1], [0, 1], color=MUTED, lw=.9, ls=":"); ax[1, c].axhline(y.mean(), color=MUTED, lw=.9, ls=":")
    for i, (xl, yl) in enumerate([("False positive rate", "True positive rate"), ("Recall", "Precision")]):
        for c, b in enumerate(ax[i]):
            b.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], xticklabels=["0", ".5", "1"], yticks=[0, .5, 1], yticklabels=["0", ".5", "1"]); b.grid(True); b.tick_params(labelsize=6)
            b.set_xlabel(xl, fontsize=6); b.set_ylabel(yl if c == 0 else "", fontsize=6)
            b.text(.97, .95 if i else .05, ("AP " if i else "AUC ") + " / ".join(f"{v:.2f}"[1:] for v in num[i, c]), fontsize=5.6, ha="right", va="top" if i else "bottom", color=INK, bbox={"fc": "white", "ec": "none", "pad": .6, "alpha": .85})
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=6, handlelength=1.6)
    save(fig, "roc_pr")
    return pd.DataFrame(R, columns=["model_id", "class", "roc_auc_pooled", "average_precision_pooled", "roc_auc_fold_mean", "average_precision_fold_mean", "folds_with_class", "class_share"])


LABEL = {"H1 best fusion vs best unimodal": "Late − best unimodal (main)", "early vs best unimodal": "Early − best unimodal", "intermediate vs best unimodal": "Intermediate − best unimodal",
         "gated vs best unimodal": "Gated − best unimodal", "A2 cross-attention vs concat": "A2  Cross-attention − concatenation", "A3 learned vs fixed gate": "A3  Learned − fixed gate",
         "all vs env+audio": "A1  All − (env. + audio)", "all vs image+audio": "A1  All − (image + audio)", "all vs image+env": "A1  All − (image + env.)", "all vs image only": "A1  All − image only",
         "all vs env only": "A1  All − env. only", "all vs audio only": "A1  All − audio only", "late tuned vs equal weights": "A5  Tuned − equal late weights",
         "best fusion vs hour only": "Late − hour-only LR", "best unimodal vs hour only": "Best unimodal − hour-only LR"}


def ablation(S):
    """Ablation: tam model − değiştirilmiş model, kat kat. Sıfırın sağı = bileşen işe yaramış. Kat başına 1 nokta, çizgi = ortalama."""
    f1 = lambda m: np.array([E.metrics(d["y_true"].to_numpy(), np.eye(3)[d["y_pred"].to_numpy()])["macro_f1"] for _, d in read(m).groupby("fold")])
    rows = [(LABEL[n], 100 * (f1(a) - f1(b))) for _, n, a, b in PAIRS if LABEL[n].startswith("A")]
    rows.sort(key=lambda r: r[0][:2])
    fig, ax = plt.subplots(figsize=(7.16, 3.2), layout="constrained")
    mk, lim = ["o", "s", "^", "D", "v"], (-21, 13)
    assert all(lim[0] < d.min() and d.max() < lim[1] for _, d in rows)      # eksen dışında kalan nokta olmasın
    for i, (n, d) in enumerate(rows):
        assert np.isclose(d.mean(), 100 * S.set_index("comparison")["delta"][[k for k, v in LABEL.items() if v == n][0]], atol=.02), n
        ax.plot([d.mean()] * 2, [i - .3, i + .3], color=INK, lw=2.2, zorder=3, label="mean of 5 folds" if i == 0 else None)
        for k in range(5):
            ax.scatter(d[k], i + (k - 2) * .11, s=17, marker=mk[k], color=REF, edgecolor="white", lw=.5, zorder=4, label=FOLD[k] if i == 0 else None)
        ax.text(lim[1] + .6, i, f"{d.mean():+.1f}  ({(d > 0).sum()}/5)".replace("-", "−"), va="center", fontsize=7, color=INK)
    ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(range(len(rows)), [r[0] for r in rows]); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.text(lim[1] + .6, -.85, "mean (folds > 0)", fontsize=6.5, color=MUTED, va="center")
    ax.set(xlabel="Δ Macro-F1, percentage points (right of 0: the full model is better)", xlim=lim); ax.grid(axis="x")
    fig.legend(*ax.get_legend_handles_labels(), title="Test home", title_fontsize=7, loc="outside right center", fontsize=6.5)
    save(fig, "ablation")
    return pd.DataFrame([[n, *d, d.mean(), d.std(ddof=1)] for n, d in rows], columns=["comparison", *FOLD, "mean_pp", "sd_pp"])


def forest(S):
    """15 karşılaştırmanın farkı ve %95 güven aralığı (gün bootstrap'ı), yanında ham ve Holm düzeltmeli p (gün takas testi)."""
    fig, ax = plt.subplots(figsize=(7.16, 3.15)); fig.subplots_adjust(left=.31, right=.71, top=.92, bottom=.13)
    y, ticks = 0, []
    fam = {"ana": "Planned: fusion", "A1": "Planned: modality contribution", "A5": "Planned: late weights", "saat": "Exploratory: vs. hour-only"}
    fp = lambda p: "<0.001" if p < .001 else f"{p:.3f}" if p < .1 else f"{p:.2f}"
    for f, d in S.groupby("family", sort=False):
        ax.text(-.74, y, fam[f], transform=ax.get_yaxis_transform(), fontsize=7, fontweight="bold", color=INK, va="center", ha="left", clip_on=False); y += 1
        for r in d.itertuples():
            a, b, c = 100 * r.ci_low, 100 * r.delta, 100 * r.ci_high; col = REF if f == "saat" else INK
            ax.plot([a, c], [y, y], color=col, lw=1.6); ax.scatter(b, y, s=22, color=col, edgecolor="white", lw=.6, zorder=3)
            for x, s in zip((1.03, 1.42, 1.57), (f"{b:+.1f}  [{a:+.1f}, {c:+.1f}]".replace("-", "−"), fp(r.p), fp(r.p_holm))):
                ax.text(x, y, s, transform=ax.get_yaxis_transform(), fontsize=6.8, va="center", ha="left", color=INK)
            ticks.append((y, LABEL[r.comparison].replace("A1  ", ""))); y += 1
        y += .35
    for x, s in zip((1.03, 1.42, 1.57), ("Δ  [95% CI]", "p", "Holm p")):
        ax.text(x, -1, s, transform=ax.get_yaxis_transform(), fontsize=7, fontweight="bold", va="center", ha="left")
    ax.axvline(0, color=MUTED, lw=1); ax.set_yticks(*zip(*ticks)); ax.tick_params(axis="y", length=0); ax.set_ylim(y - .3, -.6)
    ax.set_xlabel("Δ Macro-F1 (percentage points)"); ax.grid(axis="x"); ax.spines["left"].set_visible(False)
    save(fig, "forest")


def tables(F, S, ch):
    """Makale tabloları: ana sonuç (kat ort. ± SD ve birleşik ayrı) ve istatistik (yönergedeki sütunlar)."""
    P = pd.read_csv(E.RES / "metrics_summary.csv").set_index("model_id"); R = []
    for m, n, g in MODELS:
        d, r = F[F["model_id"] == m], {"Configuration": f"{GROUP[g]} – {n}"}
        for k, lab in [("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced acc."), ("weighted_f1", "Weighted F1"), ("roc_auc_ovr_macro", "ROC-AUC"), ("pr_auc_macro", "PR-AUC")]:
            r[lab] = f"{d[k].mean():.3f} ± {d[k].std(ddof=1):.3f}"
        r["Macro-F1 (pooled)"] = f"{P.loc[m, 'macro_f1_pooled']:.3f}"
        if g != "ref":
            c = cost(m); lo, hi = c[:, 0].min(), c[:, 0].max()
            r |= {"Params (M)": f"{lo:.2f}" if hi - lo < .005 else f"{lo:.2f}–{hi:.2f}", "Training (min/fold)": f"{c[:, 1].mean():.1f}", "Inference (ms/sample)": f"{c[:, 2].mean():.2f}"}
        R.append(r)
    R.append({"Configuration": "Reference – uniform random guess", "Macro-F1": f"{ch:.3f}"})
    St = pd.DataFrame({"Comparison": S["comparison"].map(LABEL), "Metric": "Macro-F1 (mean of 5 folds)", "Δ (pp)": (100 * S["delta"]).round(1), "95% CI (pp)": [f"[{100 * a:.1f}, {100 * b:.1f}]" for a, b in zip(S["ci_low"], S["ci_high"])],
                       "Test": "paired day-swap permutation", "p": S["p"], "Holm p": S["p_holm"], "Bootstrap p (sensitivity)": S["p_boot"], "Effect size": [f"{d:.1f} pp; odds ratio {o:.2f}" for d, o in zip(100 * S["delta"], S["odds_ratio"])],
                       "N / unit": [f"{n:,} windows / {k} home-days" for n, k in zip(S["n_windows"], S["n_days"])]})
    return {"main_results": pd.DataFrame(R), "statistics": St}


if __name__ == "__main__":
    F, S, ch = pd.read_csv(E.RES / "metrics_fold.csv"), pd.read_csv(E.RES / "stats.csv"), chance()
    performance(F, ch); forest(S)
    g3 = [MODELS[i:i + 3] for i in (0, 3, 6)]; fu = [m for m in MODELS if m[2] == "fuse" and not m[0].startswith("late")]
    cv = curves([[g[i] for g in (*g3, fu)] for i in range(3)], "fig8_training_curves", ["Image", "Environment", "Audio", "Fusion"], 4.2)
    ab = [(f"fuse_concat-{T}", "A2: concatenation", "fuse"), (f"fuse_gated_fixed-{T}", "A3: fixed gate", "fuse")] + [(f"fuse_gated-{a}", f"A1: {b}", "fuse") for a, b in (("img+env", "image + env."), ("img+aud", "image + audio"), ("env+aud", "env. + audio"))]
    cv = pd.concat([cv, curves([ab], "fig8b_ablation_curves", None, 2.1)])
    out = {"training_curves": cv, "roc_pr": roc_pr(), "ablation": ablation(S), **tables(F, S, ch)}
    (E.RES / "tables").mkdir(exist_ok=True)
    for k, d in out.items():
        d.to_csv(E.RES / "tables" / f"{k}.csv", index=False, float_format="%.4f"); print(f"\n== {k}\n{d.round(3).to_string(index=False)}")
