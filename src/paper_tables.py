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
    print(f"ok — {len(bib)} kaynak, {len(files)} şekil/tablo dosyası, ~{len(re.sub(r'\\\\[a-zA-Z]+|[{}$&]', ' ', t).split())} sözcük")


if __name__ == "__main__":
    dataset(); folds(); settings(); check()
