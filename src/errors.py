"""Hata analizi ve gate değerleri (yönerge R§4.3, R§5.1): model nerede, hangi koşulda ve neden yanılıyor?

    RESULTS_DIR=results/P3 python src/errors.py          → results/P3/errors/*.csv, reports/figures/final/err_*.png
    python src/errors.py --check                         öz-denetim (sahte tablo)

Girdi: kayıtlı test tahminleri (oof/*.csv) + data/pack. Model çalıştırılmaz.
İncelenen model: late füzyon (doğrulama skoru en yüksek füzyon, G-49). Gate değerleri aynı örneklerde gated füzyondan.

ÖRNEK SEÇME KURALI (G-57; örneklere bakılmadan yazıldı, "işimize gelen örneği seçtiniz" denmesin diye):
  hata   = late tahmini ≠ gerçek etiket;  güven = late'in en yüksek sınıf olasılığı.
  5 TİPİK örnek : her katın (test evi) en sık hata türü (gerçek → tahmin) bulunur; o hataların güveni ortanca olanı alınır.
  3 EN EMİN hata: her gerçek sınıf için (0, 1, 2+) güveni en yüksek hata.
  Eşitlikte sample_id'si küçük olan; aynı örnek iki kez seçilirse sıradaki. Elle değiştirme yok.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("RESULTS_DIR", str(Path(__file__).resolve().parents[1] / "results" / "P3"))
sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import evaluate as E  # noqa: E402
from build import OUT as PROC, hubs_of  # noqa: E402
from eda import CLS_COLOR, INK, LIGHT, MUTED, plt  # noqa: E402  (aynı renkler ve yazı ayarları)

T = "img+env+aud"
LATE, GATED = f"late-{T}", f"fuse_gated-{T}"
FUSIONS = {"early": f"fuse_early-{T}", "intermediate": f"fuse_intermediate-{T}", "gated": GATED, "late": LATE}
UNI, HOUR = "env_tcn", "baseline_lr_hour"
MODS = {"img": "Image", "env": "Environment", "aud": "Audio"}
NAME = ["0 people", "1 person", "2+ people"]
OUT, FIG = E.RES / "errors", D.ROOT / "reports" / "figures" / "final"


def read(model):
    """Modelin test tahminleri, sample_id ile indeksli. 'img:best' = her katta füzyona giren görüntü kodlayıcısı (diğerleri de)."""
    f = lambda n: pd.read_csv(E.RES / "oof" / f"{n}.csv").set_index("sample_id")
    if ":best" not in model:
        return f(model)
    mod = model.split(":")[0]
    enc = json.loads((E.RES / "runs" / f"{LATE}.alpha.json").read_text())["encoders_per_fold"]
    d = {a: f(f"{mod}_{a}") for a in {v[mod] for v in enc.values()}}
    return pd.concat([d[v[mod]].query(f"fold == {k}") for k, v in enc.items()])


def table():
    """Örnek başına tek tablo: etiket, bütün modellerin tahmini, gate, güven ve hata nedenini aramak için koşullar."""
    t = pd.read_parquet(D.PACK / "meta.parquet").set_index("sample_id")
    t["pos"] = np.arange(len(t))                                             # pack dizilerindeki satır
    for name, m in [*FUSIONS.items(), ("env_tcn", UNI), ("hour", HOUR), *[(k, f"{k}:best") for k in MODS]]:
        d = read(m).loc[t.index]
        assert (d["y_true"] == t["y"]).all(), m
        t[f"pred_{name}"] = d["y_pred"]
        t[[f"{name}_p{c}" for c in range(3)]] = d[E.PCOLS].to_numpy()
        if name == "gated":
            t[[f"gate_{k}" for k in MODS]] = d[[f"gate_{k}" for k in MODS]].to_numpy()
    t["conf"] = t[[f"late_p{c}" for c in range(3)]].max(axis=1)
    t["wrong"] = t["pred_late"] != t["y"]
    # son etiket değişiminden (ya da kaydın başından) bu yana geçen dakika: geçiş anları zor mu?
    change = (t["y"] != t.groupby("home")["y"].shift()) | (t.groupby("home")["ts"].diff() > pd.Timedelta(minutes=2))
    t["since"] = (t["ts"] - t["ts"].where(change).groupby(t["home"]).ffill()).dt.total_seconds() / 60
    # yazarların kamera etiketi (YOLO): 1 = karede insan var, 0 = yok, −1 = bilgi yok; hub'ların en büyüğü
    for h, i in t.groupby("home").groups.items():
        row = i.str[3:].astype(int)
        z = np.stack([pd.read_parquet(PROC / h / f"{u}_img.parquet", columns=["zone"])["zone"].to_numpy()[row] for u in hubs_of(h)])
        t.loc[i, "camera_person"] = z.max(0)
    return t


def pick(t):
    """Yukarıdaki kuralla 8 hatalı örnek → sample_id listesi ve seçilme nedeni."""
    e = t[t["wrong"]].reset_index().sort_values(["conf", "sample_id"])
    out = []
    def take(d, why):
        d = d[~d["sample_id"].isin([s for s, _ in out])]
        out.append((d["sample_id"].iloc[(len(d) - 1) // 2] if why.startswith("typical") else
                    d.sort_values(["conf", "sample_id"], ascending=[False, True])["sample_id"].iloc[0], why))
    for k, d in e.groupby("fold"):
        a, b = d.groupby(["y", "pred_late"]).size().idxmax()
        take(d[(d["y"] == a) & (d["pred_late"] == b)], f"typical, fold {k}")
    for c, d in e.groupby("y"):
        take(d, f"most confident, true {NAME[c]}")
    return out


def rates(d, name):
    """Bir dilimde doğruluk ve dengeli doğruluk (dilimin ≥ %1'i olan sınıfların recall ortalaması; şans = 1/sınıf sayısı)."""
    y, p = d["y"].to_numpy(), d[f"pred_{name}"].to_numpy()
    lab = [c for c in range(3) if (y == c).mean() >= .01]
    return (y == p).mean(), np.mean([(p[y == c] == c).mean() for c in lab]), len(lab)


def slices(t):
    """Hata hangi koşulda artıyor? Her koşul ayrı satır; late, en iyi tekli ve yalnız saat yan yana."""
    cut = lambda s, b, n: pd.cut(s, b, labels=n, right=False)
    by = {"home": t["home"],
          "hour": cut(t["hour"], [0, 6, 12, 18, 24], ["00-06", "06-12", "12-18", "18-24"]),
          "cameras with a frame": cut(t["img_frac"], [0, .01, .5, 1.01], ["none", "<50%", ">=50%"]),
          "minutes since label change": cut(t["since"], [0, 10, 60, 1e9], ["<10", "10-60", ">60"]),
          "true class": t["y"].map(dict(enumerate(NAME))),
          "camera says person": t["camera_person"].map({-1: "unknown", 0: "no", 1: "yes"}),
          "late confidence": cut(t["conf"], [0, .4, .5, .6, 1.01], ["<0.4", "0.4-0.5", "0.5-0.6", ">=0.6"])}
    R = []
    for k, g in by.items():
        for v, d in t.groupby(g, observed=True):
            r = {"slice": k, "value": v, "n": len(d), "share_of_errors": d["wrong"].sum() / t["wrong"].sum()}
            for m in ("late", "env_tcn", "hour"):
                r[f"acc_{m}"], r[f"balacc_{m}"], r["n_classes"] = rates(d, m)
            R.append(r)
    return pd.DataFrame(R)


def class_gain(t):
    """Sınıf bazında kazanç/kayıp: füzyonun F1'i − en iyi teklinin F1'i, yüzde puan. Kat ortalaması ve birleşik ayrı (R§5.1)."""
    R = []
    for m in FUSIONS:
        for c in range(3):
            f = lambda d, n: E.f1_score(d["y"] == c, d[f"pred_{n}"] == c, zero_division=0)
            g = [100 * (f(d, m) - f(d, "env_tcn")) for _, d in t.groupby("fold") if (d["y"] == c).mean() >= .01]
            R.append({"fusion": m, "class": NAME[c], "delta_pp_fold_mean": np.mean(g), "delta_pp_fold_sd": np.std(g, ddof=1),
                      "folds": len(g), "folds_up": int(np.sum(np.array(g) > 0)), "delta_pp_pooled": 100 * (f(t, m) - f(t, "env_tcn"))})
    return pd.DataFrame(R)


def shares(t):
    """Her evde gerçek ve tahmin edilen sınıf payları: model evi tek sınıfa mı yığıyor?"""
    return pd.concat({n: t.groupby("home")[c].value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(3), fill_value=0)
                      for n, c in [("true", "y"), ("late", "pred_late"), ("env_tcn", "pred_env_tcn")]}, names=["source"])


def agreement(t):
    """Üç modalitenin kaçı doğru? 'Hiçbiri' ise hiçbir birleştirme kurtaramaz; late'in bulduğu pay yanında."""
    k = sum((t[f"pred_{m}"] == t["y"]).astype(int) for m in MODS)
    R = [{"fold": f, "modalities_right": n, "share": (kk == n).mean(), "late_accuracy": (~d["wrong"])[kk == n].mean()}
         for f, d in [("all", t), *t.groupby("fold")] for kk in [k.loc[d.index]] for n in range(4)]
    return pd.DataFrame(R)


def gates(t):
    """Gate dağılımı: genel, kat bazında ve kamera karesi olan/olmayan (karanlık) pencerelerde ayrı. Nedensel açıklama değildir."""
    g, R = [f"gate_{k}" for k in MODS], []
    groups = [("all", t), *[(f"fold {k}", d) for k, d in t.groupby("fold")], ("no camera frame", t[t["img_frac"] == 0]), ("any camera frame", t[t["img_frac"] > 0]),
              *[(f"fold {k}, {n}", x) for k, d in t.groupby("fold") for n, x in [("no frame", d[d["img_frac"] == 0]), ("frame", d[d["img_frac"] > 0])]],
              ("gated correct", t[t["pred_gated"] == t["y"]]), ("gated wrong", t[t["pred_gated"] != t["y"]])]
    for n, d in groups:
        for k in g:
            q = d[k].quantile([.05, .5, .95]).to_numpy()
            R.append({"group": n, "gate": k[5:], "n": len(d), "mean": d[k].mean(), "sd": d[k].std(), "p05": q[0], "median": q[1], "p95": q[2]})
    return pd.DataFrame(R)


def darkness(t):
    """'Karanlık = 2+ kişi' kısayolu: kamera karesi olmayan ve olan pencerelerde 2+ sınıfının gerçek ve tahmin payı, ev ev."""
    d = t.assign(frame=np.where(t["img_frac"] == 0, "none", "any")).groupby(["home", "frame"])
    return pd.DataFrame({"n": d.size(), **{f"share_2plus_{n}": d[c].agg(lambda v: (v == 2).mean()) for n, c in
                         [("true", "y"), ("late", "pred_late"), ("env_tcn", "pred_env_tcn"), ("img", "pred_img"), ("aud", "pred_aud")]}})


def ranking(t):
    """Her evin İÇİNDE sıralama gücü (ROC-AUC; 0,5 = bilgi yok) ve güvenin anlamı. AUC eşikten ve sınıf payından etkilenmez:
    AUC yüksek ama doğruluk düşükse sorun yanlış eşiktir; AUC ≈ 0,5 ise model o evde ayırt edici bilgi bulamamıştır."""
    auc = lambda y, p: E.roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan
    R = []
    for h, d in t.groupby("home"):
        r, two = {"home": h, "n": len(d)}, d[d["y"] > 0]
        for m in ("late", *MODS, "gated", "hour"):
            r[f"auc_occupied_{m}"] = auc(d["y"] > 0, 1 - d[f"{m}_p0"])
            r[f"auc_2plus_vs_1_{m}"] = auc(two["y"] == 2, two[f"{m}_p2"] - two[f"{m}_p1"]) if (two["y"] == 2).mean() >= .01 else np.nan
        sure = d["conf"] >= .6
        R.append(r | {"env_conf": d[[f"env_p{c}" for c in range(3)]].max(axis=1).mean(), "env_accuracy": (d["pred_env"] == d["y"]).mean(),
                      "conf_right": d.loc[~d["wrong"], "conf"].mean(), "conf_wrong": d.loc[d["wrong"], "conf"].mean(),
                      "n_conf60": sure.sum(), "acc_conf60": (~d.loc[sure, "wrong"]).mean(), "largest_pred_share": d["pred_late"].value_counts(normalize=True).max()})
    return pd.DataFrame(R)


def signals(t, ids, P):
    """Seçilen örneklerin ham içeriği + iki sayı: ses düzeyinin o evdeki yüzdelik sırası ve ortamın eğitim evlerinden uzaklığı."""
    R, X = [], {}
    for s in ids:
        r = t.loc[s]; i, n = int(r["pos"]), int(r["n_hubs"])
        env, _ = D.env_window(P, [int(r["row"])])
        aud = np.where(P["aud_mask"][i][:n, None], P["aud"][i][:n].astype("float32"), np.nan)
        X[s] = {"img": P["img"][i][:n], "img_ok": P["img_mask"][i][:n], "env": env[0].reshape(D.ENV_LEN, 5, 5)[:, :n], "aud": aud}
        same = np.sort(t.index[t["home"] == r["home"]].map(t["pos"]))[::20]   # evin her 20. örneği: sıra için yeterli
        lev = P["aud"][same][:, :n].astype("float32").mean(2); ok = P["aud_mask"][same][:, :n]
        lev = np.where(ok, lev, np.nan); now = aud.mean(1)
        rank = [np.nanmean(lev[:, k] < now[k]) for k in range(n) if ok[:, k].any() and np.isfinite(now[k])]
        tr = D.split(P["meta"], int(r["fold"]))[0][::10]                     # yalnız eğitim evleri, model ölçeklemesiyle aynı
        e = P["env"][P["meta"]["row"].to_numpy()[tr]].reshape(len(tr), 25)
        z = np.abs((P["env"][int(r["row"])].reshape(25) - np.nanmean(e, 0)) / np.maximum(np.nanstd(e, 0), 1e-3))[:5 * n]
        R.append({"sample_id": s, "audio_pct_in_home": np.mean(rank) if rank else np.nan, "env_max_abs_z": np.nanmax(z) if np.isfinite(z).any() else np.nan})
    return pd.DataFrame(R).set_index("sample_id"), X


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{e}", dpi=300)
    plt.close(fig)


def fig_confusion(t):
    """Birleşik OOF karışıklık matrisleri, satır yüzdesi (gerçek sınıfın yüzde kaçı nereye gitti)."""
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.65), layout="constrained")
    for a, (m, n) in zip(ax, [("late", "Late fusion"), ("env_tcn", "Env. TCN"), ("hour", "Hour-only LR")]):
        C = pd.crosstab(t["y"], t[f"pred_{m}"]).reindex(index=range(3), columns=range(3), fill_value=0).to_numpy()
        R = 100 * C / C.sum(1, keepdims=True)
        a.imshow(R, cmap="Blues", vmin=0, vmax=100); a.grid(False)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if R[i, j] > 55 else INK)
        a.set(xticks=range(3), yticks=range(3), xticklabels=["0", "1", "2+"]); a.set_title(n, fontsize=7); a.set_xlabel("Predicted people", fontsize=6.5); a.tick_params(labelsize=6.5, length=0)
        a.set_yticklabels([f"{x}\nn = {k:,}" for x, k in zip(("0", "1", "2+"), C.sum(1))] if a is ax[0] else [])
    ax[0].set_ylabel("True people (row = 100%)", fontsize=6.5)
    save(fig, "err_confusion")


def fig_shares(S):
    """Ev başına gerçek ve tahmin edilen sınıf payı."""
    homes = S.loc["true"].index; fig, ax = plt.subplots(figsize=(3.5, 3.3), layout="constrained")
    for i, h in enumerate(homes):
        for j, (s, lab) in enumerate([("true", "true"), ("late", "late"), ("env_tcn", "env. TCN")]):
            y, left = i * 4 + j, 0
            for c in range(3):
                v = 100 * S.loc[(s, h), c]
                ax.barh(y, v, left=left, height=.82, color=CLS_COLOR[c], edgecolor="white", lw=1.2, label=NAME[c] if i + j == 0 else None)
                if v >= 8:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=5.6, color=INK)
                left += v
    ax.set_yticks([i * 4 + j for i in range(len(homes)) for j in range(3)], [f"{h}  {x}" for h in homes for x in ("true", "late fusion", "env. TCN")], fontsize=6)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlim(0, 100); ax.set_xlabel("Share of windows (%)", fontsize=6.5); ax.tick_params(axis="x", labelsize=6)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=6.5)
    save(fig, "err_class_shares")


def fig_gates(t):
    """Gate dağılımı: kat (test evi) başına, kamera karesi var/yok. Kutu = %25–75, çizgi = ortanca, bıyık = %5–95."""
    fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.75), sharey=True, layout="constrained")
    homes = t.groupby("fold")["home"].unique().map("+".join)
    for a, (k, n) in zip(ax, MODS.items()):
        for j, (lab, col, sel) in enumerate([("camera frame available", "#8fb8e8", t["img_frac"] > 0), ("no camera frame", LIGHT, t["img_frac"] == 0)]):
            v = [t.loc[sel & (t["fold"] == f), f"gate_{k}"] for f in homes.index]
            b = a.boxplot(v, positions=np.arange(5) + (j - .5) * .36, widths=.3, whis=(5, 95), showfliers=False, patch_artist=True, medianprops={"color": INK, "lw": .9}, whiskerprops={"lw": .7}, capprops={"lw": .7}, boxprops={"lw": .7})
            for q in b["boxes"]:
                q.set(facecolor=col, edgecolor=MUTED)
            a.plot([], [], "s", color=col, label=lab)
        a.axhline(1 / 3, color=MUTED, lw=1, ls="--")
        a.set(xticks=range(5), xticklabels=[h.replace("+", "+\n") for h in homes], ylim=(0, .7)); a.set_title(n, fontsize=7); a.tick_params(labelsize=5.8); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Mean gate weight", fontsize=6.5); ax[1].set_xlabel("Test home (dashed: equal weights, 1/3)", fontsize=6.5)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, fontsize=6.5)
    save(fig, "err_gates")


def fig_cases(t, ids, X, C, name, first="a"):
    """Hata kartları (çift sütun, baskı boyutunda): kareler, son 30 dk sıcaklık ve ışık, 10 sn ses, model olasılıkları ve gate."""
    fig = plt.figure(figsize=(7.16, 1.5 * len(ids) + .3)); top = 1 - .3 / fig.get_figheight()
    G = fig.add_gridspec(len(ids), 5, width_ratios=[1.55, 1, 1, 1, 1.45], left=.005, right=.99, bottom=.3 / fig.get_figheight(), top=top - .12 / fig.get_figheight(), hspace=.62, wspace=.62)
    small = lambda a, y: (a.set_title(y, fontsize=6, fontweight="normal", pad=2), a.tick_params(labelsize=5.5, length=2, pad=1.5), a.margins(x=.01))
    for i, s in enumerate(ids):
        r, x = t.loc[s], X[s]; n, last = len(x["img"]), i == len(ids) - 1
        g = G[i, 0].subgridspec(2, 3, wspace=.06, hspace=.06)
        for k in range(5):
            a = fig.add_subplot(g[k // 3, k % 3]); a.grid(False); a.set(xticks=[], yticks=[])
            if k < n and x["img_ok"][k]:
                a.imshow(x["img"][k], cmap="gray", vmin=0, vmax=255)
            else:
                a.set_facecolor("#f1f0ec"); a.set(xlim=(0, 1), ylim=(0, 1), box_aspect=1)
                a.text(.5, .5, "no hub" if k >= n else "no\nframe", ha="center", va="center", fontsize=5.5, color=MUTED)
        y = G[i, 0].get_position(fig).y1 + .2 / fig.get_figheight()
        fig.text(.005, y, f"({chr(ord(first) + i)}) {s}, {r['ts']:%a %H:%M}.  True: {NAME[r['y']]}  →  late fusion: {NAME[r['pred_late']]} ({r['conf']:.2f})", fontsize=6.8, fontweight="bold", color=INK)
        m = np.arange(-D.ENV_LEN + 1, 1) / 6
        for j, (c, lab) in enumerate([(1, "Temperature (°C)"), (3, "Light (lux)")]):
            a = fig.add_subplot(G[i, 1 + j]); a.plot(m, x["env"][:, :, c], color=MUTED, lw=.7); small(a, lab)
            if c == 3 and np.nanmax(x["env"][:, :, c], initial=0) == 0:
                a.set_ylim(-.5, 10)                            # tümü 0 lux: eksen anlamsız ±0,04'e yakınlaşmasın
            if not np.isfinite(x["env"][:, :, c]).any():
                a.text(.5, .5, "no data", transform=a.transAxes, ha="center", fontsize=6, color=MUTED)
            if last:
                a.set_xlabel("min (line = hub)", fontsize=6, labelpad=1)
        a = fig.add_subplot(G[i, 3]); a.plot(np.arange(80) / 8, x["aud"].reshape(n, 80, 10).mean(2).T, color=MUTED, lw=.6); small(a, "Audio, log(1 + x)")
        if last:
            a.set_xlabel("s (line = hub)", fontsize=6, labelpad=1)
        a = fig.add_subplot(G[i, 4]); rows = [("late", "Late"), ("img", "Image"), ("env", "Env."), ("aud", "Audio"), ("gated", "Gated"), ("hour", "Hour")]
        for q, (k, lab) in enumerate(rows):
            left = 0
            for c in range(3):
                v = r[f"{k}_p{c}"]; a.barh(q, v, left=left, color=CLS_COLOR[c], height=.82, edgecolor="white", lw=.6)
                if v >= .14:
                    a.text(left + v / 2, q, f"{v:.2f}", ha="center", va="center", fontsize=5.2, color=INK)
                left += v
        small(a, "Class probability (gate weight)")
        a.set_yticks(range(6), [f"{lab}{' (%.2f)' % r[f'gate_{k}'] if k in MODS else ''}" for k, lab in rows], fontsize=5.8)
        a.invert_yaxis(); a.grid(False); a.set(xlim=(0, 1), xticks=[0, .5, 1])
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=CLS_COLOR[c]) for c in range(3)], NAME, ncol=3, loc="upper right", bbox_to_anchor=(.99, 1), fontsize=6.5, borderaxespad=.1)
    save(fig, name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = table()
    out = {"confusion_late": pd.crosstab(t["y"], t["pred_late"]), "by_condition": slices(t).set_index("slice"), "class_gain": class_gain(t).set_index("fusion"),
           "class_shares": shares(t), "modality_agreement": agreement(t).set_index("fold"), "gates": gates(t).set_index("group"), "within_home": ranking(t).set_index("home"), "darkness": darkness(t),
           "error_types": t[t["wrong"]].groupby(["fold", "y", "pred_late"]).agg(n=("conf", "size"), median_conf=("conf", "median"))}
    fig_confusion(t); fig_shares(out["class_shares"]); fig_gates(t)
    P = D.load()
    chosen = pick(t); ids = [s for s, _ in chosen]
    sig, X = signals(t, ids, P)
    keep = ["home", "fold", "ts", "y", "pred_late", "conf", "number", "since", "img_frac", "aud_frac", "camera_person", *[f"pred_{k}" for k in (*MODS, "gated", "hour")],
            *[f"gate_{k}" for k in MODS], *[f"{m}_p{c}" for m in ("late", *MODS) for c in range(3)]]
    C = t.loc[ids, keep].join(sig); C.insert(0, "why", [w for _, w in chosen]); out["cases"] = C
    fig_cases(t, ids[:5], X, C, "err_cases_typical"); fig_cases(t, ids[5:], X, C, "err_cases_confident", "f")
    for k, d in out.items():
        d.to_csv(OUT / f"{k}.csv", float_format="%.4f")
        print(f"\n== {k}\n{(d.T if k in ('cases', 'within_home') else d).round(3).to_string()}")


def check():
    """Sahte tabloyla: seçim kuralı beklenen örnekleri veriyor mu, dilim ve pay hesapları elle hesapla aynı mı?"""
    n = 60
    t = pd.DataFrame({"home": np.repeat(["H1", "H3", "H4", "H5", "H2"], 12), "fold": np.repeat(range(5), 12), "y": [0, 1, 2] * 20}, index=[f"s{i:02d}" for i in range(n)])
    t.index.name = "sample_id"
    t["pred_late"] = 1; t.loc["s58", "pred_late"] = 0; t["conf"] = np.arange(n) / 100; t["wrong"] = t["pred_late"] != t["y"]
    p = pick(t)
    assert len(p) == 8 and len({s for s, _ in p}) == 8 and all(t.loc[s, "wrong"] for s, _ in p)
    # kat 0: 0→1 ve 2→1 eşit sık (4'er); ilki (0→1) seçilir: s00 s03 s06 s09'un alt ortancası s03
    assert p[0][0] == "s03" and [t.loc[s, "fold"] for s, _ in p[:5]] == list(range(5))
    assert [s for s, _ in p[5:]] == ["s57", "s58", "s59"]   # sınıf 0, 1 ve 2'nin en emin hatası
    a, b, k = rates(t, "late")
    assert k == 3 and np.isclose(a, 19 / 60) and np.isclose(b, .95 / 3)   # 0'ın ve 2'nin recall'u 0, 1'inki 19/20
    print("ok")


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
