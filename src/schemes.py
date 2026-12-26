"""Mimari şemalar (yönerge R§4, R§11: Fig. 3 genel mimari, Fig. 4–7 dört füzyon) → reports/figures/final/fig{3..7}_*.{pdf,png}

    python src/schemes.py

Şemalardaki boyutlar elle yazılmaz: `facts` modelleri 'meta' aygıtında kurar (ağırlık yok, hesap yok, yalnız şekiller) ve
sayıları koddan okur. Model değişirse şema da değişir. Yazılar İngilizce (R§11). Fig. 3 IEEE çift sütunu (7,16 inç); Fig. 4–7 tek sütun
(3,5 inç) ve yukarıdan aşağı akar, böylece yazılar baskıda küçülmeden (≥ 6 punto) okunur.
Koyu kutu = birleşim noktası (R§4 "birleşim noktası mimari şemada gösterilmelidir").
"""
import sys
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import late as L  # noqa: E402
import models as M  # noqa: E402
import train as T  # noqa: E402

FIG = D.ROOT / "reports" / "figures" / "final"
INK, MUTED, PLAIN = "#0b0b0b", "#52514e", "#f1f0ec"
# modalite renkleri (dataviz paleti; sınıf renkleri olan mavi/turuncu/yeşilden bilerek farklı) ve açık dolguları
COL = {"img": ("#f2a600", "#fdf1d6"), "env": ("#ee7fac", "#fce9f1"), "aud": ("#6a4ce2", "#e9e4fb")}
NAME = {"img": "Image", "env": "Environment", "aud": "Audio"}
ARCH = {"img": ["resnet50", "vit_small", "swin_tiny"], "env": ["tcn", "patchtst", "tst"], "aud": ["tcn", "patchtst", "tst"]}
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def facts():
    """Koddan okunan boyutlar: girdi, gömme (embedding), token, başlık. 'meta' aygıtı şekli hesaplar, sayı üretmez."""
    B, F = 2, {}
    with torch.device("meta"):
        b = {"img": torch.empty(B, 5, 32, 32), "env": torch.empty(B, D.ENV_LEN, D.ENV_C), "env_mask": torch.empty(B, D.ENV_LEN, D.ENV_C, dtype=torch.bool),
             "aud": torch.empty(B, 5, 800), "aud_mask": torch.empty(B, 5, dtype=torch.bool)}
        F["mosaic"] = tuple(M.mosaic(b["img"]).shape[1:])
        F["ts"] = {m: tuple(M.ts_input(b, m).shape[1:]) for m in ("env", "aud")}
        for m, archs in ARCH.items():
            for a in archs:
                enc = M.ImageEncoder(a, pretrained=False) if m == "img" else M.ts_encoder(a, F["ts"][m][1], F["ts"][m][0])
                e, t = enc(b["img"] if m == "img" else M.ts_input(b, m))
                F[m, a] = {"emb": e.shape[1], "tokens": t.shape[1]}
        encs = [("env", "tcn"), ("aud", "tcn"), ("aud", "tst")]          # görüntü ağırlığı indirmemek için; birleşim boyutları aynı
        for kind in ("intermediate", "gated"):
            f = M.Fusion(encs, kind)
            F[kind] = {"d": f.proj[0].out_features, "head": f.head[1].in_features}
        F["heads"], F["gate"] = M.Fusion(encs, "intermediate").att[0].num_heads, (f.gate.in_features, f.gate.out_features)
        F["early"] = [x.in_features for x in M.EarlyFusion(["img", "env", "aud"]).net if isinstance(x, torch.nn.Linear)]
    F["feat"], F["alphas"], F["drop"] = M.FEAT_DIM, len(L.simplex(3)), T.DROP_P
    return F


def canvas(h, w=7.16):
    """Eksen birimi = inç: kutu ve yazı boyutları baskıdaki gerçek boyutlardır."""
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, w), ylim=(0, h)); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", mod=None, fuse=False, fs=(7.5, 6.3)):
    """Kutu (x, y = orta nokta). mod: modalite rengi; fuse: birleşim noktası (koyu). Dönüş: (sol, sağ, y)."""
    edge, face = COL[mod] if mod else (MUTED, PLAIN)
    if fuse:
        edge, face = INK, "#2b2a28"
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=face, ec=edge, lw=1.1, zorder=2))
    n = sub.count("\n") + 1 if sub else 0
    c = "white" if fuse else INK
    ax.text(x, y + .058 * n, title, ha="center", va="center", fontsize=fs[0], fontweight="bold", color=c, zorder=3)
    if sub:
        ax.text(x, y - .075, sub, ha="center", va="center", fontsize=fs[1], color=c if fuse else MUTED, zorder=3, linespacing=1.25)
    return x - w / 2, x + w / 2, y


def arrow(ax, a, b, mod=None, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=1.1, shrinkA=0, shrinkB=1, zorder=1,
                                 color=COL[mod][0] if mod else MUTED, ls=(0, (3, 2)) if dashed else "-"))


def note(ax, x, y, s, **k):
    ax.text(x, y, s, **{"ha": "center", "va": "center", "fontsize": 6.3, "color": MUTED, **k})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for e in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{e}", dpi=300)
    plt.close(fig)


ROWS = ("img", "env", "aud")
CAND = "a / b / c: the three candidate encoders, in the order of Fig. 3"
X = dict(zip(ROWS, (.6, 1.75, 2.9)))                                 # tek sütunda her modalite bir dikey şerit
cbox = partial(box, fs=(7, 6))
opts = lambda F, m, k: " / ".join(str(F[m, a][k]) for a in ARCH[m])


def overall(F):
    """Fig. 3: üç girdi → ön işleme → modalite başına üç aday kodlayıcı → dört füzyondan biri → sınıf."""
    fig, ax = canvas(3.4)
    c, s, _ = F["mosaic"]
    raw = {"img": "up to 5 hubs, 32 × 32 px\n1 gray frame per window", "env": f"up to 5 hubs × 5 sensors\nlast 30 min ({D.ENV_LEN} steps)", "aud": "up to 5 hubs × 800 values\n10 s sound envelope"}
    pre = {"img": f"3 × 3 mosaic of hubs\n{c} × {s} × {s}", "env": f"values + mask\n{F['ts']['env'][0]} × {F['ts']['env'][1]}", "aud": f"log1p, values + mask\n{F['ts']['aud'][0]} × {F['ts']['aud'][1]}"}
    enc = {"img": "ResNet-50 | ViT-S/16 | Swin-T\n(ImageNet pre-trained)", "env": "TCN | PatchTST | TST\n(from scratch)", "aud": "TCN | PatchTST | TST\n(from scratch)"}
    for x, t in [(.72, "Input (per 10 s window)"), (2.06, "Preprocessing"), (3.58, "Encoder (3 candidates)"), (5.12, "Fusion (one of four)"), (6.55, "Output")]:
        note(ax, x, 3.22, t, fontsize=7, color=INK)
    for m, y in zip(ROWS, (2.65, 1.8, .95)):
        a = box(ax, .72, y, 1.3, .6, NAME[m], raw[m], m)
        b = box(ax, 2.06, y, 1.14, .6, "z-score", pre[m], m)
        e = box(ax, 3.58, y, 1.72, .6, f"{NAME[m]} encoder", enc[m], m)
        arrow(ax, (a[1], y), (b[0], y), m); arrow(ax, (b[1], y), (e[0], y), m)
        arrow(ax, (e[1], y), (4.62, y), m)
    ax.add_patch(FancyBboxPatch((4.62, .65), 1.0, 2.3, boxstyle="round,pad=0,rounding_size=0.05", fc="#2b2a28", ec=INK, zorder=2))
    for y, t in zip((2.57, 2.05, 1.53, 1.01), ("Early*\n(Fig. 4)", "Intermediate\n(Fig. 5)", "Late\n(Fig. 6)", "Gated\n(Fig. 7)")):
        ax.text(5.12, y, t, color="white", ha="center", va="center", fontsize=7, fontweight="bold", zorder=3)
    o = box(ax, 6.55, 1.8, 1.02, .82, "Occupancy", "softmax over\n0 / 1 / 2+ people")
    arrow(ax, (5.62, 1.8), (o[0], 1.8))
    note(ax, 3.58, .25, "z-score statistics are fitted on the training homes only.  The encoder used in fusion is selected per fold on the validation home.\n"
                        f"*Early fusion joins hand-crafted low-level features before any encoder.  Early, intermediate and gated fusion are trained with\n"
                        f"modality dropout: each modality is hidden with probability {F['drop']}, at most one at a time.", linespacing=1.35)
    save(fig, "fig3_overall_architecture")


def early(F):
    """Fig. 4: kodlayıcıdan önce, düşük seviye özellikler yan yana → tek ortak ağ."""
    fig, ax = canvas(2.62, 3.5)
    sub = {"img": "per hub: mean, SD,\n4 × 4 thumbnail,\nmask", "env": "per channel: value,\n30-min change,\nSD, mask", "aud": "per hub: mean,\nSD, max, mask"}
    a, b, _ = F["early"]
    for m, x in X.items():
        cbox(ax, x, 2.27, 1.08, .6, NAME[m], sub[m], m)
        arrow(ax, (x, 1.97), (1.75 + (x - 1.75) * .5, 1.71), m)
    cbox(ax, 1.75, 1.5, 1.7, .42, "Concatenate", " + ".join(str(F["feat"][m]) for m in ROWS) + f" = {a} features", fuse=True)
    note(ax, 2.67, 1.5, "fusion point:\nbefore any\nencoder", color=INK, ha="left", fontsize=6)
    cbox(ax, 1.75, .88, 2.2, .5, "Joint encoder", f"linear {a} → {b}, GELU, dropout 0.2\nlinear {b} → {b}, GELU, dropout 0.2")
    cbox(ax, 1.75, .25, 2.2, .4, "Output", f"linear {b} → {M.N_CLASSES}, softmax: 0 / 1 / 2+ people")
    arrow(ax, (1.75, 1.29), (1.75, 1.13)); arrow(ax, (1.75, .63), (1.75, .45))
    save(fig, "fig4_early_fusion")


def intermediate(F):
    """Fig. 5: her modalitenin token'ları öteki iki modalitenin token'larına bakar (cross-attention)."""
    d, n = F["intermediate"]["d"], F["intermediate"]["head"]
    fig, ax = canvas(3.3, 3.5)
    KV = {"img": {"img": -.2, "env": .08, "aud": .3}, "env": {"img": -.28, "env": 0, "aud": .28}, "aud": {"img": -.3, "env": -.08, "aud": .2}}   # ok uçları çakışmasın
    for m, x in X.items():
        cbox(ax, x, 3.0, 1.08, .5, NAME[m], f"encoder, tokens:\n{opts(F, m, 'tokens')}", m)
        cbox(ax, x, 2.45, 1.08, .28, f"tokens → {d}", "", m); arrow(ax, (x, 2.75), (x, 2.59), m)
        for k, x2 in X.items():                                     # düz: kendi token'ı (Q); kesikli: ötekilere K, V olarak
            arrow(ax, (x, 2.31), (x2 + KV[k][m], 1.87), m, dashed=k != m)
        cbox(ax, x, 1.6, 1.08, .54, "Cross-attention", f"{F['heads']} heads; add & norm;\nmean over tokens", fuse=True)
        arrow(ax, (x, 1.33), (1.75 + (x - 1.75) * .5, 1.12), m)
    cbox(ax, 1.75, .85, 2.6, .52, "Concatenate and classify", f"3 × {d} = {n}, dropout 0.2, linear {n} → {M.N_CLASSES},\nsoftmax: 0 / 1 / 2+ people")
    arrow(ax, (.12, .43), (.42, .43)); note(ax, .47, .43, "query (own tokens)", ha="left", fontsize=6)
    arrow(ax, (1.55, .43), (1.85, .43), dashed=True); note(ax, 1.9, .43, "key / value (other modalities)", ha="left", fontsize=6)
    note(ax, 1.75, .28, "dark boxes: fusion point", color=INK, fontsize=6)
    note(ax, 1.75, .12, CAND, fontsize=6)
    save(fig, "fig5_intermediate_fusion")


def late(F):
    """Fig. 6: üç bağımsız modelin olasılıkları ağırlıklı toplanır; yeni eğitim yok."""
    fig, ax = canvas(2.75, 3.5)
    for m, x in X.items():
        cbox(ax, x, 2.45, 1.08, .5, NAME[m], "separate model:\nencoder + own head", m)
        cbox(ax, x, 1.85, 1.08, .4, f"$p_{{{m}}}$", "3 probabilities", m); arrow(ax, (x, 2.2), (x, 2.05), m)
        x2 = 1.75 + (x - 1.75) * .5
        arrow(ax, (x, 1.65), (x2, 1.34), m)
        note(ax, (x + x2) / 2 + (-.2 if m == "img" else .2), 1.47, rf"$\alpha_{{{m}}}$", fontsize=7.5, color=INK)
    cbox(ax, 1.75, 1.11, 1.7, .46, "Decision fusion", "p = Σ α$_m$ p$_m$,  α$_m$ ≥ 0,  Σ α$_m$ = 1", fuse=True)
    note(ax, 2.67, 1.08, "fusion point:\nafter the\ndecisions", color=INK, ha="left", fontsize=6)
    cbox(ax, 1.75, .52, 1.7, .4, "Output", "arg max: 0 / 1 / 2+ people"); arrow(ax, (1.75, .88), (1.75, .72))
    note(ax, 1.75, .15, f"No joint training. α is chosen per fold on the validation home:\ngrid with step 0.05 ({F['alphas']} candidates), best Macro-F1.", fontsize=6)
    save(fig, "fig6_late_fusion")


def gated(F):
    """Fig. 7: her örnek ve her özellik boyutu için öğrenilen ağırlık; ağırlıklar modaliteler arasında 1'e toplanır."""
    d, (gi, go) = F["gated"]["d"], F["gate"]
    fig, ax = canvas(3.3, 3.5)
    for m, x in X.items():
        cbox(ax, x, 3.0, 1.08, .5, NAME[m], f"encoder, embedding:\n{opts(F, m, 'emb')}", m)
        cbox(ax, x, 2.4, 1.08, .4, f"$h_{{{m}}}$", f"linear → {d}", m); arrow(ax, (x, 2.75), (x, 2.6), m)
        arrow(ax, (x, 2.2), (.8 + (x - 1.75) * .35, 1.76), m)
        arrow(ax, (x, 2.2), (2.7 + (x - 1.75) * .35, 1.76), m, dashed=True)
    s = cbox(ax, .8, 1.5, 1.3, .52, "Gated sum", f"z = Σ w$_m$ ⊙ h$_m$\n({d} values)", fuse=True)
    g = cbox(ax, 2.7, 1.5, 1.36, .52, "Learnable gate", f"linear {gi} → {go},\nsoftmax over modalities")
    arrow(ax, (g[0], 1.5), (s[1], 1.5)); note(ax, 1.735, 1.59, "$w_m$", color=INK, fontsize=7)
    note(ax, 2.7, 1.08, "Σ w$_m$ = 1 in every dimension;\na missing modality gets weight 0", fontsize=6)
    cbox(ax, .8, .75, 1.4, .52, "Output", f"dropout 0.2, linear {F['gated']['head']} → {M.N_CLASSES},\nsoftmax: 0 / 1 / 2+"); arrow(ax, (.8, 1.24), (.8, 1.01))
    note(ax, 2.7, .72, "Two modalities: identical to\ng = sigmoid(W[h$_A$; h$_B$] + b),\nz = g ⊙ h$_A$ + (1 − g) ⊙ h$_B$", fontsize=6, linespacing=1.35)
    note(ax, 1.75, .28, "dark box: fusion point.  solid: weighted values;  dashed: gate input", color=INK, fontsize=6)
    note(ax, 1.75, .12, CAND, fontsize=6)
    save(fig, "fig7_gated_fusion")


if __name__ == "__main__":
    F = facts()
    print(F)
    for f in (overall, early, intermediate, late, gated):
        f(F)
