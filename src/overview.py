"""Veri seti ve ön işleme şekilleri (yönerge R§11, Fig. 1–2) → reports/figures/final/fig{1_dataset_overview,2_preprocessing}.{pdf,png}

    python src/overview.py        (+ results/P3/tables/dataset.csv)

Vizedeki Türkçe şekillerin final sürümü: İngilizce, ve bütün 10 sn pencereler yerine modellerin gerçekten gördüğü
örnekler (dakikada 1 pencere, data/pack). Sayılar paketten ve stats.json'dan okunur, elle yazılmaz.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import models as M  # noqa: E402
from build import ENV_COLS, HOMES, OUT, hubs_of  # noqa: E402
from clean import MAX_GAP, clean_env, fill_short_gaps  # noqa: E402
from schemes import COL, INK, MUTED, PLAIN, arrow, box, plt, save  # noqa: E402

CLS, CLS_COL = ["0 people", "1 person", "2+ people"], ["#2a78d6", "#eb6834", "#1baf7a"]   # sınıf renkleri eda.py ile aynı
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False})
FOLD0 = 0     # Fig. 2'deki ölçekleme örneği: kat 0 (test H1, doğrulama H5, eğitim H2, H3, H4, H6)


def availability(P):
    """Örnek başına: hub'ların kaçında görüntü/ortam/ses var (pay) ve her modalite en az bir hub'da var mı."""
    m = P["meta"]
    env = ~np.isnan(P["env"][m["row"].to_numpy()]).all(2)          # hub'da en az bir ortam sensörü ölçüm vermiş
    A = {"Image": np.asarray(P["img_mask"]), "Environment": env, "Audio": np.asarray(P["aud_mask"])}
    share = pd.DataFrame({k: v.sum(1) / m["n_hubs"].to_numpy() for k, v in A.items()})
    share["All three\n(any hub)"] = np.all([v.any(1) for v in A.values()], 0)
    return share


def dataset_table(P, share):
    """Makalenin veri dağılımı tablosu: ev başına dönem, pencere, örnek, sınıf ve bulunurluk."""
    m, R = P["meta"], []
    for h, d in m.groupby("home"):
        L = json.loads((OUT / h / "stats.json").read_text())["labels"]
        c = d["y"].value_counts().reindex(range(3), fill_value=0)
        R.append({"Home": h, "Test fold": int(d["fold"].iloc[0]) + 1, "Period": f"{d['ts'].min():%Y-%m-%d} – {d['ts'].max():%Y-%m-%d}", "Labelled days": L["days"], "Hubs": int(d["n_hubs"].iloc[0]),
                  "10 s windows": L["rows"], "Samples": len(d), **{CLS[k]: int(c[k]) for k in range(3)}, **{f"{k.split(chr(10))[0]} available (%)": round(100 * v, 1) for k, v in share.loc[d.index].mean().items()}})
    T = pd.DataFrame(R); num = ["Labelled days", "Hubs", "10 s windows", "Samples", *CLS]
    T.loc[len(T)] = {"Home": "Total", **T[num].sum(), **{f"{k.split(chr(10))[0]} available (%)": round(100 * v, 1) for k, v in share.mean().items()}}
    T[num] = T[num].astype(int)
    assert T.iloc[-1]["Samples"] == len(m) == T.iloc[-1][CLS].sum()
    return T


def examples(P, share, home="H4"):
    """Örnek kayıt kuralı (elle seçim yok): evin, bütün hub'larında üç modalitesi de olan örneklerinden, her sınıfta zaman sırasında ortadaki.
    H4: üç sınıfı da olan, 5 hub'lı ve dolayısıyla karşılaştırmaya uygun ilk küçük ev."""
    m = P["meta"]; ok = (m["home"] == home) & (share.iloc[:, :3] == 1).all(axis=1)
    return [m.index[ok & (m["y"] == c)][(ok & (m["y"] == c)).sum() // 2] for c in range(3)]


def fig1(P, share):
    m = P["meta"]
    fig = plt.figure(figsize=(7.16, 5.7), layout="constrained")
    top, bot = fig.subfigures(2, 1, height_ratios=[1, 1.75])
    a, b = top.subplots(1, 2, width_ratios=[1.35, 1])
    # (a) sınıf dağılımı
    C = m.groupby(["home", "y"]).size().unstack(fill_value=0) / 1000; left = np.zeros(6)
    for c in range(3):
        v = C[c].to_numpy(); a.barh(range(6), v, left=left, height=.68, color=CLS_COL[c], edgecolor="white", lw=.8, label=CLS[c])
        for i, x in enumerate(v):
            if x > 3:
                a.text(left[i] + x / 2, i, f"{100 * x / C.iloc[i].sum():.0f}%", ha="center", va="center", color="white" if c != 1 else INK, fontsize=6.3)
        left += v
    for i, x in enumerate(left):
        few = int(1000 * C[2].iloc[i]); a.text(x + .6, i, f"{x:.1f}k" + (f" (2+: {few})" if few < 3000 else ""), va="center", fontsize=6.5, color=INK)
    fold = m.groupby("home")["fold"].first() + 1
    a.set(yticks=range(6), yticklabels=[f"{h} (fold {fold[h]})" for h in C.index], xlabel="Samples (thousands, one 10 s window per minute)", xlim=(0, 67))
    a.invert_yaxis(); a.tick_params(axis="y", length=0); a.set_title(f"(a) Class distribution, N = {len(m):,}", pad=14)
    a.legend(ncol=3, fontsize=6.3, loc="lower left", bbox_to_anchor=(-.02, .97), handlelength=1, columnspacing=1.2, borderaxespad=0)
    # (b) eksik veri ve eşleşme
    H = 100 * share.groupby(m["home"].to_numpy()).mean(); H.loc["All"] = 100 * share.mean()
    b.imshow(H, cmap="Greys", vmin=0, vmax=130, aspect="auto")
    for (i, j), v in np.ndenumerate(H.to_numpy()):
        b.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.8, color="white" if v > 75 else INK)
    b.set(xticks=range(4), xticklabels=H.columns, yticks=range(7), yticklabels=H.index); b.tick_params(length=0); b.spines[:].set_visible(False)
    b.axhline(5.5, color="white", lw=2); b.axvline(2.5, color="white", lw=2); b.set_title("(b) Available data (%)")
    # (c) örnek kayıtlar
    ids = examples(P, share); ax = bot.subplots(3, 8, width_ratios=[1] * 5 + [1.75] * 3)
    bot.suptitle("(c) Example records of home H4 (all five hubs complete; the middle sample in time of each class)", x=.01, ha="left", fontsize=7.5, fontweight="bold")
    E = D.env_window(P, m["row"].to_numpy()[ids])[0].reshape(3, D.ENV_LEN, 5, 5); t = np.arange(-D.ENV_LEN + 1, 1) / 6
    for r, i in enumerate(ids):
        for k in range(5):
            q = ax[r, k]; q.imshow(P["img"][i, k], cmap="gray", vmin=0, vmax=255); q.set(xticks=[], yticks=[]); q.spines[:].set_visible(False)
            if r == 0:
                q.set_title(f"Hub {k + 1}", fontweight="normal", fontsize=6.5, loc="center")
        ax[r, 0].set_ylabel(f"{CLS[m['y'][i]]}\n{m['ts'][i]:%a %H:%M}", fontsize=6.8, color=INK, fontweight="bold")
        for k in range(5):
            for q, j in ((ax[r, 5], ENV_COLS.index("temp_c")), (ax[r, 6], ENV_COLS.index("light_lux"))):
                q.plot(t, E[r, :, k, j], color=COL["env"][0], lw=.9, alpha=.85)
            ax[r, 7].plot(np.arange(.125, 10, .25), np.asarray(P["aud"][i, k], "float32").reshape(40, 20).mean(1), color=COL["aud"][0], lw=.9, alpha=.85)
        for q in ax[r, 5:]:
            q.tick_params(labelsize=5.8, labelbottom=r == 2, length=2)
    for q, n in zip(ax[0, 5:], ("Temperature (°C)", "Light (lux)", "Audio, log(1 + x)*")):
        q.set_title(n, fontweight="normal", fontsize=6.5, loc="center")
    for q, x in zip(ax[2, 5:], ("last 30 min", "last 30 min", "10 s window (s)\n*0.25 s means")):
        q.set_xlabel(x, fontsize=6.3)
    save(fig, "fig1_dataset_overview")
    return m.loc[ids, ["sample_id", "ts", "y", "number"]]


def fig2(P, i_img):
    """Üstte veri akışı; altta her modaliteden gerçek örnek: ham → model girdisi (kat 0'ın eğitim evlerinden öğrenilen ölçekle)."""
    S = [json.loads((OUT / h / "stats.json").read_text()) for h in HOMES]
    tot = lambda mod, k: sum(v.get(k, 0) for s in S for n, v in s.items() if n.endswith("/" + mod))
    tr, _, _ = D.split(P["meta"], FOLD0); st = D.fit_norm(P, tr)
    fig = plt.figure(figsize=(7.16, 4.75)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, 7.16), ylim=(0, 4.75)); ax.axis("off")
    steps = [("1. Raw files", f"{tot('img', 'files') / 1e6:.1f} M frames (1 / s)\n{tot('env', 'raw_rows') / 1e6:.1f} M sensor rows (10 s)\n{tot('aud', 'files') / 1e6:.1f} M audio files (10 s)"),
             ("2. Align", f"one 10 s grid per home\n{sum(s['labels']['rows'] for s in S):,} windows\nframe nearest to centre"),
             ("3. Clean", f"impossible or stuck\nvalues → missing; gaps\n≤ {MAX_GAP * 10 // 60} min interpolated"),
             ("4. Sample", f"one window per minute\n{len(P['meta']):,} samples\n(neighbours nearly equal)"),
             ("5. Split", "by home: 5 test folds,\n1 separate validation\nhome"),
             ("6. Scale", "z-score fitted on\ntraining homes only;\nclip ±10; missing → 0")]
    w = [1.2, 1.17, 1.05, 1.2, .98, 1.05]; x = .06; prev = None
    for (n, s), k in zip(steps, w):
        l, r, y = box(ax, x + k / 2, 4.3, k, .74, n, ""); ax.texts[-1].set_position((x + k / 2, 4.55))
        ax.text(x + k / 2, 4.22, s, ha="center", va="center", fontsize=5.7, color=MUTED, linespacing=1.3, zorder=3)
        if prev:
            arrow(ax, (prev, y), (l, y))
        prev, x = r, x + k + .08
    for y, n in ((2.95, "Raw"), (1.15, "Model input")):
        ax.text(.1, y, n, rotation=90, va="center", ha="center", fontsize=8, fontweight="bold", color=INK)
    P_ = lambda l, b, w_, h: fig.add_axes([l / 7.16, b / 4.75, w_ / 7.16, h / 4.75])
    # görüntü
    ax.text(1.27, 3.72, "Image: hub frames → mosaic", ha="center", fontsize=7.3, fontweight="bold", color=INK)
    for k in range(5):
        q = P_(.32 + (k % 3) * .66, 2.95 - (k // 3) * .66, .6, .6); q.imshow(P["img"][i_img, k], cmap="gray", vmin=0, vmax=255); q.set_axis_off()
    ax.text(1.95, 2.56, "32 × 32 px\neach", ha="center", va="center", fontsize=6.3, color=MUTED)
    X = D.inputs(P, [i_img], st)["img"]; mos = M.mosaic(torch.from_numpy(X.astype("float32")))[0, 0].numpy()
    q = P_(.42, .33, 1.5, 1.5); h = q.imshow(mos, cmap="gray"); q.set(xticks=[0, 223], yticks=[0, 223], xticklabels=[1, 224], yticklabels=[1, 224]); q.tick_params(labelsize=5.8, length=2)
    c = fig.colorbar(h, cax=P_(1.98, .33, .06, 1.5)); c.ax.tick_params(labelsize=5.8, length=2); c.outline.set_visible(False); c.ax.set_title("z", fontsize=6.3, loc="center", fontweight="normal")
    # ortam: H6 BS2 nemi, imkânsız değer + kısa ve uzun boşluk
    hub, i0, j = "BS2", 236027, ENV_COLS.index("rh_percent"); sl = slice(i0 - 90, i0 + 90)
    raw = np.load(OUT / "H6" / f"{hub}_env.npy"); cln = fill_short_gaps(clean_env(raw, hub, ENV_COLS))[sl, j]; raw = raw[sl, j]; t = np.arange(180) / 6
    ax.text(3.73, 3.72, "Environment: humidity, 30 min", ha="center", fontsize=7.3, fontweight="bold", color=INK)
    q = P_(2.8, 2.32, 1.85, 1.24); q.plot(t, raw, "o", ms=1.8, color=COL["env"][0]); q.set(yscale="log", ylabel="Relative humidity (%)", ylim=(5, 9000)); bad = np.flatnonzero(raw > 100)
    assert len(bad) == 1 and np.nanmin(raw) > 5      # hiçbir ölçüm eksen dışında kalmasın
    q.annotate(f"{raw[bad[0]]:.0f} % (impossible)", (t[bad[0]], raw[bad[0]]), (t[bad[0]] + 1.2, raw[bad[0]]), fontsize=6, va="center", color=INK)
    k_h = hubs_of("H6").index(hub) * 5 + j; z = (cln - st["env_mu"][k_h]) / st["env_sd"][k_h]; fill = np.isnan(np.where(raw > 100, np.nan, raw)) & ~np.isnan(z)
    q2 = P_(2.8, .33, 1.85, 1.5); q2.plot(t[~fill], z[~fill], "o", ms=1.8, color=COL["env"][0], label="measured"); q2.plot(t[fill], z[fill], "D", ms=2.4, color=INK, label="interpolated")
    for u in np.flatnonzero(np.isnan(z)):
        q2.axvspan(t[u] - 1 / 12, t[u] + 1 / 12, color="#d5d3cd", lw=0, label="missing (0 + mask)" if u == np.flatnonzero(np.isnan(z))[0] else None)
    lo, hi = np.nanmin(z), np.nanmax(z); q2.set(xlabel="Time (min)", ylabel="z-score", ylim=(lo - .1 * (hi - lo), hi + .55 * (hi - lo))); q2.legend(fontsize=5.6, loc="upper left", handletextpad=.4, borderaxespad=.2, labelspacing=.3)
    # ses: ham → log1p → z (kat 0 eğitim evleri, norm_stats'taki seyreltme: her 10. örnek)
    s = np.sort(tr[::50]); A, mk = P["aud"][s].astype("float32"), P["aud_mask"][s]; r = np.expm1(A[mk].astype("float64")).ravel(); zz = D.inputs(P, s, st)["aud"][mk].ravel()
    ax.text(5.98, 3.72, "Audio: envelope values", ha="center", fontsize=7.3, fontweight="bold", color=INK)
    for q, v, xl, rng in ((P_(5.2, 2.32, 1.85, 1.24), r / 1e6, "Raw envelope value (millions)", None), (P_(5.2, .33, 1.85, 1.5), zz, "z-score of log(1 + x)", (-10, 10))):
        q.hist(v, bins=80, range=rng, color=COL["aud"][0], weights=np.full(len(v), 100 / len(v))); q.set(yscale="log", xlabel=xl, ylabel="Share of values (%)")
        q.text(.97, .95, f"skewness {skew(v):.1f}".replace("-", "−") + f"\nmean {v.mean():.2f}, SD {v.std():.2f}", transform=q.transAxes, ha="right", va="top", fontsize=6.2, color=INK); q.set_ylim(top=q.get_ylim()[1] * (1 if rng is None else 300))
    for q in fig.axes[1:]:
        q.tick_params(labelsize=5.8); q.xaxis.label.set_size(6.3); q.yaxis.label.set_size(6.3); q.yaxis.labelpad = 1; q.xaxis.labelpad = 1
    save(fig, "fig2_preprocessing")
    print(f"Fig. 2: uzun boşluk {np.isnan(z).sum()} adım, doldurulan {fill.sum()}, imkânsız {len(bad)}; ses çarpıklığı {skew(r):.1f} → {skew(zz):.1f}")


if __name__ == "__main__":
    P = D.load(); share = availability(P); T = dataset_table(P, share)
    T.to_csv(D.ROOT / "results" / "P3" / "tables" / "dataset.csv", index=False); print(T.T.to_string())
    ex = fig1(P, share); print(ex.to_string()); fig2(P, ex.index[1])
