"""Tek komutla bir deney: model × dış kat × hiperparametre ayarı. Colab'da GPU ile çalışır; Mac'te --smoke ile CPU denemesi.

    python src/train.py img_vit_small --fold 0 --hp 0
    python src/train.py fuse_gated --mods img:vit_small,env:tcn,aud:patchtst --fold 0 --hp 0
    python src/train.py all-folds img_vit_small          # 5 kat × 2 HP, biteni atlar
    python src/train.py select img_vit_small             # her katta doğrulamada iyi olan HP → results/oof, results/val

Model kimlikleri:
    img_{resnet50,vit_small,swin_tiny}   env_{tcn,patchtst,tst}   aud_{tcn,patchtst,tst}   (tek modalite)
    img_<arch>_frozen                    (A4: dondurulmuş görüntü kodlayıcı)
    fuse_early --mods img,env,aud        (düşük seviye özellik → ortak MLP)
    fuse_intermediate · fuse_concat (A2) · fuse_gated · fuse_gated_fixed (A3)  (--mods ile 2 ya da 3 kodlayıcı)
    Füzyon koşusunun kimliği modaliteleri taşır: fuse_gated-img+env+aud, fuse_gated-img+env (A1 ikilileri) …
    *_nodrop                             (R1: modality dropout'suz eğitim)

Kayıt (R§3.2): her koşu → <RESULTS_DIR>/runs/<model>@hp<h>/fold<k>.json (ayarlar, parametre sayısı, epoch geçmişi,
eğitim/çıkarım süresi, GPU). Tahminler: oof_hp/ ve val_hp/ (HP başına) → `select` ile oof/ ve val/.
Kopmaya dayanıklılık: her epoch sonunda checkpoint (<CKPT_DIR>); yarım kalan koşu kaldığı yerden sürer,
biten (model, kat, HP) yeniden çalıştırılmaz.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import evaluate as E  # noqa: E402
import models as M  # noqa: E402

SEED = 42
RES = E.RES
CKPT = Path(os.environ.get("CKPT_DIR", D.ROOT / "checkpoints"))
if D.PROTO:   # teşhis koşusu ana sonuçların (P2) ya da checkpoint'lerin üstüne yazamasın
    assert RES.name == CKPT.name == f"DIAG_{D.PROTO}", f"RESULTS_DIR ve CKPT_DIR 'DIAG_{D.PROTO}' ile bitmeli"
DEV = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# İki makul ayar (R§3.2). Ön eğitimli görüntü kodlayıcıya küçük LR (öğrendiğini bozmasın), sıfırdan eğitilen
# zaman serisi modellerine daha büyük LR.
HP = {"pretrained": [{"lr": 1e-4}, {"lr": 3e-4}], "scratch": [{"lr": 3e-4}, {"lr": 1e-3}]}
EPOCH_SAMPLES = 60_000   # bir "epoch" = eğitimden rastgele 60 bin örnek (komşu pencereler benzer; tam tur gereksiz)
MAX_EPOCHS, PATIENCE = 15, 3
DROP_P = 0.1             # modality dropout: her modalite örnek başına %10 olasılıkla düşer; aynı anda en fazla biri
KEYS = {"img": ["img"], "env": ["env", "env_mask"], "aud": ["aud", "aud_mask"]}


def parse_mods(mods):
    """'img:vit_small,env:tcn,aud:patchtst' → [('img','vit_small'), …];  early için 'img,env,aud' → [('img',None), …]"""
    if not mods:
        return []
    return [tuple(m.split(":")) if ":" in m else (m, None) for m in mods.split(",")]


def run_id(model_id, mods):
    """Füzyon koşusunun kimliği hangi modalitelerin birleştiğini taşır (A1 ikilileri üçlüyle karışmasın)."""
    return f"{model_id}-{'+'.join(m for m, _ in mods)}" if mods else model_id


def spec(model_id, mods=()):
    """Model kimliği → (yapıcı, girdi anahtarları, LR grubu, modality dropout açık mı, birleşen modaliteler)."""
    nodrop = model_id.endswith("_nodrop")
    base = model_id.removesuffix("_nodrop").removesuffix("_aug")
    if base.startswith(("img_", "env_", "aud_")):
        mod, arch = base.split("_", 1)
        frozen = arch.endswith("_frozen")
        arch = arch.removesuffix("_frozen")
        return (lambda: M.Unimodal(mod, arch, freeze=frozen), KEYS[mod], "pretrained" if mod == "img" else "scratch",
                False, [mod])
    names = [m for m, _ in mods]
    assert 2 <= len(names) <= 3 and len(set(names)) == len(names), f"füzyon 2 ya da 3 farklı modalite ister: {mods}"
    if base == "fuse_early":
        return lambda: M.EarlyFusion(names), ["feat"], "scratch", not nodrop, names
    kind = {"fuse_intermediate": "intermediate", "fuse_concat": "concat", "fuse_gated": "gated",
            "fuse_gated_fixed": "gated"}[base]
    keys = sorted({k for m in names for k in KEYS[m]})
    return (lambda: M.Fusion(mods, kind, fixed_gate=base == "fuse_gated_fixed"), keys,
            "pretrained" if "img" in names else "scratch", not nodrop, names)


def param_groups(model, hp):
    """Optimizer parametre grupları. Görüntü içeren füzyonda iki grup (G-32): ön eğitimli görüntü kodlayıcısı
    HP["pretrained"][hp] ile, sıfırdan başlayan her şey (ortam/ses kodlayıcıları, izdüşüm, dikkat, gate, başlık)
    HP["scratch"][hp] ile. Tek LR olsaydı ortam/ses kodlayıcıları tek modalite eğitimlerinin 3–10 katı küçük LR ile
    eğitilirdi → füzyon, kendi kodlayıcılarından daha az eğitilmiş kodlayıcılarla kıyaslanırdı (A1 karışırdı)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not isinstance(model, M.Fusion) or "img" not in model.mods:
        group = "pretrained" if isinstance(model, M.Unimodal) and model.enc.mod == "img" else "scratch"
        return [{"params": params, "lr": HP[group][hp]["lr"]}]
    img = [p for e in model.encs if e.mod == "img" for p in e.parameters() if p.requires_grad]
    ids = {id(p) for p in img}
    return [{"params": img, "lr": HP["pretrained"][hp]["lr"]},
            {"params": [p for p in params if id(p) not in ids], "lr": HP["scratch"][hp]["lr"]}]


def tensors(P, idx, st, keys, names=("img", "env"), chunk=20000):
    """Bir kümenin girdileri → CPU tensörleri (float16 / bool). Kat başına bir kez hazırlanır; GPU'ya batch'le gider."""
    out = {k: [] for k in keys}
    for a in range(0, len(idx), chunk):
        ix = idx[a:a + chunk]
        X = D.inputs(P, ix, st) if keys != ["feat"] else None
        if "feat" in keys:
            f = D.features(P, ix, st)
            out["feat"].append(torch.from_numpy(np.concatenate([f[m] for m in names], 1)))
            continue
        for k in keys:
            v = X[k]
            out[k].append(torch.from_numpy(v if v.dtype == bool else v.astype("float16")))
    T = {k: torch.cat(v) for k, v in out.items()}
    T["y"] = torch.from_numpy(P["meta"]["y"].to_numpy()[idx]).long()
    return T


def augment_img(x, p_drop=0.2):
    """Görüntü veri çeşitlendirmesi (yalnız eğitimde, G-25). x: [B, 5, 32, 32] z-ölçekli kare, eksik kare = 0.
    Her hub karesine ayrı ayrı: kontrast ×[0,6; 1,4], parlaklık ±0,5 (z biriminde), %20 olasılıkla kareyi gizle.
    Neden: görüntü modelleri eğitim evlerinin ışık/oda düzenini ezberliyor (V3, G-22); ışığı oynatmak ve bazen bir
    kamerayı saklamak, modeli tek bir kameranın parlaklığına yaslanmaktan uzaklaştırır. Eksik kare 0 kalır."""
    B, H = x.shape[:2]
    present = x.flatten(2).abs().amax(2) > 0
    keep = torch.rand(B, H, device=x.device) >= p_drop
    c = 0.6 + 0.8 * torch.rand(B, H, 1, 1, device=x.device)
    b = torch.rand(B, H, 1, 1, device=x.device) - 0.5
    return (x * c + b) * (present & keep)[..., None, None]


def batches(T, order, bs):
    for a in range(0, len(order), bs):
        ix = order[a:a + bs]
        yield {k: (v[ix].to(DEV, non_blocking=True).float() if v.dtype == torch.float16 else v[ix].to(DEV))
               for k, v in T.items()}


@torch.no_grad()
def predict(model, T, bs, drop=None):
    """Olasılıklar (+ gated ise örnek başına gate [n, N]). drop = modalite sıraları, ör. (0,) ya da (0, 2) → o
    modaliteler bütün örneklerde yok (R1 dayanıklılık testi)."""
    model.eval()
    P, G, L = [], [], 0.0
    for batch in batches(T, torch.arange(len(T["y"])), bs):
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            if isinstance(model, (M.Fusion, M.EarlyFusion)):
                d = None
                if drop:
                    d = torch.zeros(len(batch["y"]), len(model.mods), dtype=torch.bool, device=DEV)
                    d[:, list(drop)] = True
                out, info = model(batch, drop=d)
            else:
                out, info = model(batch)
        L += F.cross_entropy(out.float(), batch["y"], reduction="sum").item()
        P.append(out.float().softmax(1).cpu())
        if "gate" in info:
            G.append(info["gate"].float().cpu())
    return torch.cat(P).numpy(), (torch.cat(G).numpy() if G else None), L / len(T["y"])


def run(model_id, fold, hp, mods=(), smoke=False, overfit=False):
    """overfit=True (doğrulama V2, "ezber testi"): eğitimden 512 sabit örnek, 40 epoch, early stopping yok; aynı 512
    örnekte eğitim doğruluğu ölçülür. Öğrenme yolu (veri → model → kayıp → güncelleme) doğruysa ≥ %95 olmalı.
    Sonuç RESULTS_DIR/verify/ altına yazılır; checkpoint ve tahmin dosyası yazılmaz."""
    rid = run_id(model_id, mods)
    tag = f"{rid}@hp{hp}"
    dry = smoke or overfit
    log_f = RES / "runs" / tag / f"fold{fold}.json"
    if log_f.exists() and not dry:
        print(f"atlandı (bitti): {tag} kat {fold}")
        return
    torch.manual_seed(SEED + fold); np.random.seed(SEED + fold)
    # 'img:best' → bu katın iç doğrulamasında en iyi görüntü kodlayıcısı (E.best_encoder); log'a gerçek ad yazılır
    mods = [(m, E.best_encoder(m, fold) if a == "best" else a) for m, a in mods]
    build, keys, group, mdrop, names = spec(model_id, mods)
    aug = model_id.endswith("_aug") and "img" in keys
    lr = HP[group][hp]["lr"]
    P = D.load(os.environ.get("PACK_DIR", D.PACK))
    meta = P["meta"]
    tr, va, te = D.split(meta, fold)
    if smoke:  # Mac'te kod yolu denemesi: küçük alt küme
        tr, va, te = tr[::200], va[::200], te[::200]
    if overfit:
        tr = np.sort(np.random.default_rng(SEED).choice(tr, 512, replace=False))
        va, te = tr, tr[:64]
    # Ezber testinde her model aynı optimizasyon bütçesini alır: batch 64 × 150 epoch = 1.200 adım. İlk denemede
    # (batch 256/128, 40 epoch = 80–160 adım) sıfırdan eğitilen zaman serisi modelleri %60–81'de kaldı; bu adım sayısı
    # ön eğitimsiz bir ağın 512 örneği ezberlemesi için yetersizdi (G-17).
    max_ep, ep_samples, patience = (150, len(tr), 10**9) if overfit else ((1 if smoke else MAX_EPOCHS), EPOCH_SAMPLES, PATIENCE)
    st = D.fit_norm(P, tr)
    t0 = time.time()
    Ttr, Tva, Tte = (tensors(P, ix, st, keys, names) for ix in (tr, va, te))
    t_data = time.time() - t0

    model = build().to(DEV)
    bs = 64 if overfit else (128 if "img" in keys else 256)
    groups = param_groups(model, hp)
    if len(groups) > 1:   # görüntülü füzyon: ön eğitimli görüntü kodlayıcı küçük LR, geri kalan (sıfırdan) büyük LR
        lr = {"img_encoder": groups[0]["lr"], "rest": groups[1]["lr"]}
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = max_ep * ((min(ep_samples, len(tr)) + bs - 1) // bs) + 1
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    w = torch.tensor(len(tr) / (3 * np.bincount(meta["y"].to_numpy()[tr], minlength=3).clip(1)), dtype=torch.float32,
                     device=DEV)   # sınıf ağırlığı yalnız eğitim katından (R§5)

    ck = CKPT / tag / f"fold{fold}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    hist, best, best_state, start, bad = [], -1.0, None, 0, 0
    if ck.exists() and not dry:   # yarım kalan koşuyu sürdür
        c = torch.load(ck, map_location=DEV, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        hist, best, best_state, start, bad = c["hist"], c["best"], c["best_state"], c["epoch"] + 1, c["bad"]
        print(f"sürdürülüyor: {tag} kat {fold}, epoch {start}")

    t_train = 0.0
    for ep in range(start, max_ep):
        if bad >= patience:
            break
        t1 = time.time()
        model.train()
        g = torch.Generator().manual_seed(SEED * 100 + fold * 10 + ep)
        order = torch.randperm(len(tr), generator=g)[:ep_samples]
        tl, n = 0.0, 0
        for batch in batches(Ttr, order, bs):
            if aug:
                batch["img"] = augment_img(batch["img"])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                if isinstance(model, (M.Fusion, M.EarlyFusion)):
                    d = None
                    if mdrop:   # her modalite %10 olasılıkla düşer; r ∈ [i·p, (i+1)·p) → i. modalite (en fazla biri)
                        r = torch.rand(len(batch["y"]), 1, device=DEV)
                        i = torch.arange(len(names), device=DEV)
                        d = (r >= i * DROP_P) & (r < (i + 1) * DROP_P)
                    out, _ = model(batch, drop=d)
                else:
                    out, _ = model(batch)
                loss = F.cross_entropy(out.float(), batch["y"], weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item() * len(batch["y"]); n += len(batch["y"])
        t_train += time.time() - t1
        pv, _, vl = predict(model, Tva, bs * 2)
        m = E.metrics(Tva["y"].numpy(), pv)
        hist.append({"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_macro_f1": m["macro_f1"],
                     "val_accuracy": m["accuracy"], "sec": time.time() - t1})
        print(f"{tag} kat {fold} ep {ep}: train {tl / n:.4f}  val {vl:.4f}  F1 {m['macro_f1']:.4f}")
        if m["macro_f1"] > best:   # early stopping: iç doğrulama Macro-F1
            best, bad = m["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if not dry:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist,
                        "best": best, "best_state": best_state, "epoch": ep, "bad": bad}, ck)

    if overfit:   # son epoch modeli (en iyi değil): ezberin ulaştığı nokta
        pv, _, _ = predict(model, Ttr, bs * 2)
        y = Ttr["y"].numpy()
        hit = pv.argmax(1) == y
        # Bilgi taşıyan örnek: modelin kullandığı modalitelerden en az biri ölçülmüş. Hiç karesi olmayan (karanlık)
        # pencerelerin girdisi birebir aynıdır (hepsi 0); farklı etiketli aynı girdiyi hiçbir model ezberleyemez.
        # İlk V2 koşusunda görüntü modelleri %82,6'da kaldı = tam bu tavan (512 örneğin 138'i karesiz) → ölçüt buna göre.
        mt = meta.iloc[tr]
        info = np.zeros(len(tr), bool)
        for mo in names:
            info |= (mt[f"{mo}_frac"].to_numpy() > 0) if mo != "env" else True
        out = {"model_id": rid, "mods": mods, "hp": hp, "lr": lr, "fold": fold, "n": len(tr), "epochs": max_ep,
               "train_accuracy": float(hit.mean()), "n_informative": int(info.sum()),
               "informative_accuracy": float(hit[info].mean()),
               "first_loss": hist[0]["train_loss"], "last_loss": hist[-1]["train_loss"],
               "passed": bool(hit[info].mean() >= 0.95), "train_sec": t_train,
               "device": torch.cuda.get_device_name() if DEV == "cuda" else DEV}
        acc = out["informative_accuracy"]
        (RES / "verify").mkdir(parents=True, exist_ok=True)
        (RES / "verify" / f"overfit_{tag}.json").write_text(json.dumps(out, indent=1))
        print(f"ezber: {tag}  bilgili örneklerde doğruluk {acc:.3f} ({out['n_informative']}/{len(tr)}), tümü {out['train_accuracy']:.3f}  kayıp {out['first_loss']:.3f} → {out['last_loss']:.3f}  "
              f"{'GEÇTİ' if out['passed'] else 'KALDI'}")
        return out
    model.load_state_dict(best_state)
    t2 = time.time()
    pv, gv, _ = predict(model, Tva, bs * 2)
    pt, gt, _ = predict(model, Tte, bs * 2)
    t_inf = (time.time() - t2) / (len(va) + len(te)) * 1000
    gx = lambda g: None if g is None else {f"gate_{m}": g[:, i] for i, m in enumerate(names)}
    E.save_oof(tag, meta, va, pv, fold, sub="val_hp", extra=gx(gv))
    E.save_oof(tag, meta, te, pt, fold, sub="oof_hp", extra=gx(gt))
    if len(names) > 1:   # R1 dayanıklılık: testte bir (ya da iki) modalite tamamen yok
        from itertools import combinations
        for n in range(1, len(names)):
            for dm in combinations(range(len(names)), n):
                p, g, _ = predict(model, Tte, bs * 2, drop=dm)
                E.save_oof(f"{tag}~no-{'-'.join(names[i] for i in dm)}", meta, te, p, fold, sub="oof_hp", extra=gx(g))
    tot, trn = M.n_params(model)
    enc = [model.enc] if hasattr(model, "enc") else list(getattr(model, "encs", []))
    log = {"encoders": [{"modality": e.mod, "arch": type(e.enc).__name__,
                         "pretrained": getattr(e.enc, "pretrained_name", "none (trained from scratch)"),
                         "frozen": not any(p.requires_grad for p in e.parameters()), "embedding_dim": e.dim,
                         "input": {"img": "5×32×32 → 3×3 mosaic 96×96 → 224×224×3", "env": "180 steps × (25 values + 25 masks)",
                                   "aud": "800 steps × (5 values + 5 masks)"}[e.mod] + (" [30-min history, G-39]" if D.PROTO == "hist" and e.mod != "env" else ""),
                         "pooling": "timm default head pooling" if e.mod == "img" else "mean over time/tokens"} for e in enc],
           "model_id": rid, "mods": mods, "hp": hp, "lr": lr, "fold": fold, "seed": SEED + fold,
           "params_total": tot, "params_trainable": trn, "batch_size": bs, "epoch_samples": ep_samples,
           "max_epochs": max_ep, "patience": patience, "val_home": "all (same-home, time split)" if D.PROTO == "same" else D.VAL_HOME[fold], "proto": D.PROTO or "P2", "optimizer": "AdamW(wd=0.05)", "schedule": "OneCycle",
           "loss": "cross-entropy, class weights from training fold", "modality_dropout": f"p={DROP_P} per modality, at most one dropped" if mdrop else "none",
           "augmentation": "img: per-hub contrast ×U(0.6,1.4), brightness +U(-0.5,0.5) z, hub drop p=0.2" if aug else "none",
           "best_val_macro_f1": best, "history": hist, "train_sec": t_train, "data_prep_sec": t_data,
           "infer_ms_per_sample": t_inf, "device": torch.cuda.get_device_name() if DEV == "cuda" else DEV,
           "n_train": len(tr), "n_val": len(va), "n_test": len(te), "torch": torch.__version__}
    if not dry:
        log_f.parent.mkdir(parents=True, exist_ok=True)
        log_f.write_text(json.dumps(log, indent=1))
        torch.save(best_state, ck.with_name(f"fold{fold}_best.pt"))
        ck.unlink(missing_ok=True)
    print(f"bitti: {tag} kat {fold}  val F1 {best:.4f}  test F1 {E.metrics(Tte['y'].numpy(), pt)['macro_f1']:.4f}")
    return log


def select(model_id):
    """Her dış katta iç doğrulama Macro-F1'i yüksek olan HP'yi seç (test sonucuna bakılmaz, R§2.3)
    → oof/<model_id>.csv ve val/<model_id>.csv. Robustness varyantları (~noA, ~noB) aynı seçimi izler."""
    import pandas as pd
    chosen = {}
    for k in range(D.N_FOLDS):
        f1 = {}
        for hp in range(2):
            j = RES / "runs" / f"{model_id}@hp{hp}" / f"fold{k}.json"
            if j.exists():
                f1[hp] = json.loads(j.read_text())["best_val_macro_f1"]
        if f1:
            chosen[k] = max(f1, key=f1.get)
    for sub, src in [("oof", "oof_hp"), ("val", "val_hp")]:
        suffixes = {f.name.split("@hp", 1)[1][1:].removesuffix(".csv") for f in (RES / src).glob(f"{model_id}@hp*.csv")}
        for suffix in sorted(suffixes):
            parts = []
            for k, hp in chosen.items():
                f = RES / src / f"{model_id}@hp{hp}{suffix}.csv"
                if f.exists():
                    d = pd.read_csv(f)
                    parts.append(d[d["fold"] == k].assign(model_id=model_id + suffix))
            if parts:
                (RES / sub).mkdir(parents=True, exist_ok=True)
                pd.concat(parts).to_csv(RES / sub / f"{model_id}{suffix}.csv", index=False, float_format="%.5f")
    (RES / "runs" / f"{model_id}.selected.json").write_text(json.dumps(chosen))
    print(f"{model_id}: seçilen HP {chosen}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")                         # model kimliği | all-folds | select
    ap.add_argument("model", nargs="?")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--hp", type=int, default=0)
    ap.add_argument("--mods", help="füzyon: img:vit_small,env:tcn,aud:patchtst  (early: img,env,aud)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overfit", action="store_true")
    r = ap.parse_args()
    if r.cmd == "aug-check":   # augment_img öz-denetimi: şekil korunur, eksik kare 0 kalır, değerler değişir
        x = torch.randn(64, 5, 32, 32); x[:, 2] = 0
        y = augment_img(x)
        assert y.shape == x.shape and (y[:, 2] == 0).all() and not torch.equal(x, y)
        dropped = (y.flatten(2).abs().amax(2) == 0)[:, [0, 1, 3, 4]].float().mean().item()
        assert 0.1 < dropped < 0.3, dropped
        print(f"aug-check ok (gizlenen kare oranı {dropped:.2f})")
    elif r.cmd == "select":
        select(r.model)
    elif r.cmd == "all-folds":
        for k in range(D.N_FOLDS):
            for hp in range(2):
                run(r.model, k, hp, parse_mods(r.mods))
        select(run_id(r.model, parse_mods(r.mods)))
    else:
        run(r.cmd, r.fold, r.hp, parse_mods(r.mods), smoke=r.smoke, overfit=r.overfit)
