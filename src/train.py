"""Tek komutla bir deney: model × dış kat × hiperparametre ayarı. Colab'da GPU ile çalışır; Mac'te --smoke ile CPU denemesi.

    python src/train.py img_vit_small --fold 0 --hp 0
    python src/train.py fuse_gated --mods img:vit_small,env:tcn,aud:patchtst --fold 0 --hp 0
    python src/train.py all-folds img_vit_small          # 5 kat × 2 HP, biteni atlar
    PROTO=p3 python src/train.py all-folds img_vit_small # 5 kat × 4 LR (+ kenarda çıkan katta 1 ek LR), sonra seçim
    PROTO=p3 python src/train.py lr-table                # LR arama tablosu (yalnız doğrulama)
    PROTO=p3 python src/train.py all-folds fuse_gated --mods img:best,env:best,aud:best   # 5 kat × 2 ayar (G-47)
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
    want = "P3" if D.PROTO == "p3" else f"DIAG_{D.PROTO}"
    assert RES.name == CKPT.name == want, f"RESULTS_DIR ve CKPT_DIR '{want}' ile bitmeli"
DEV = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# İki makul ayar (R§3.2). Ön eğitimli görüntü kodlayıcıya küçük LR (öğrendiğini bozmasın), sıfırdan eğitilen
# zaman serisi modellerine daha büyük LR.
HP = {"pretrained": [{"lr": 1e-4}, {"lr": 3e-4}], "scratch": [{"lr": 3e-4}, {"lr": 1e-3}]}
EPOCH_SAMPLES = 60_000   # bir "epoch" = eğitimden rastgele 60 bin örnek (komşu pencereler benzer; tam tur gereksiz)
MAX_EPOCHS, PATIENCE = 15, 3
# Eğitim düzeni düzeltmesi (G-42). Her kol bir öncekine TEK değişiklik ekler:
#   p3a = takvim : 240 bin örnek, her 12 binde bir doğrulama (20 ölçüm), sabır yok; LR takvimi tam bu süreye kurulu,
#                  yani her koşuda LR sonuna kadar iner. Kullanılan model yine doğrulamada en iyi ölçümdeki modeldir.
#   p3b = p3a + ev dengeli kayıp (home_balance): evi tanımak kayıpta hiçbir kazanç sağlamaz.
#   p3c = p3b + hub karıştırma (permute_hubs): model "1 numaralı kutu şu odadadır" diye ezberleyemez.
P3 = D.PROTO in ("p3", "p3a", "p3b", "p3c") or D.P4   # P4 pilotu (G-53): takvim ve LR'ler p3a ile aynı, yalnız girdi farklı
if P3:
    EPOCH_SAMPLES, MAX_EPOCHS, PATIENCE = 12_000, 20, 10**9
# Öğrenme hızı araması (G-43, G-45): 4 temel değer (hp0–3) + kenar için 2 yedek (hp4 en küçük, hp5 en büyük).
# hp0–1 P2 ve p3a ile aynı sırada kalır ki biten p3a koşuları yeniden kullanılabilsin.
N_HP = 2
if D.PROTO == "p3":
    N_HP = 4
    HP = {"pretrained": [{"lr": v} for v in (1e-4, 3e-4, 1e-5, 3e-5, 3e-6, 1e-3)],
          "scratch": [{"lr": v} for v in (3e-4, 1e-3, 1e-4, 3e-3, 3e-5, 1e-2)]}
DROP_P = 0.1             # modality dropout: her modalite örnek başına %10 olasılıkla düşer; aynı anda en fazla biri
# P3 füzyonlarında LR (G-47): her kodlayıcı, o katta kendi tek modalite aramasında seçilen LR'yi miras alır; sıfırdan
# başlayan birleşim katmanları (izdüşüm, dikkat, gate, başlık) 1e-3 ile başlar. Denenen iki ayar (R§3.2) hepsini birden
# ölçekler: hp0 = ×1, hp1 = ×0,3. Neden: kodlayıcıların en iyi LR'si kattan kata 100 kat değişti (G-46); tek ortak LR
# bir kodlayıcıyı hiç eğitmez ya da bozardı ve A1'de "modalite katkısı" ile "yanlış LR" birbirine karışırdı.
FUSE_LR, FUSE_SCALE = 1e-3, (1.0, 0.3)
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


def n_hp(model_id):
    """Kaç HP ayarının denenmesi zorunlu: P3'te kodlayıcılı füzyonlar 2 (FUSE_SCALE), diğerleri N_HP."""
    fused = model_id.startswith("fuse_") and not model_id.startswith("fuse_early")
    return len(FUSE_SCALE) if D.PROTO == "p3" and fused else N_HP


def fusion_lrs(mods, fold, hp):
    """P3 füzyonunun LR'leri: [her kodlayıcının bu katta tek modalite aramasında seçilen LR'si…, birleşim katmanları]
    × FUSE_SCALE[hp]. Seçim yalnız bu katın iç doğrulamasından gelir (test sonucuna bakılmaz)."""
    lrs = []
    for mod, arch in mods:
        h = json.loads((RES / "runs" / f"{mod}_{arch}.selected.json").read_text())[str(fold)]
        lrs.append(json.loads((RES / "runs" / f"{mod}_{arch}@hp{h}" / f"fold{fold}.json").read_text())["lr"])
    return [v * FUSE_SCALE[hp] for v in lrs + [FUSE_LR]]


def param_groups(model, hp, lrs=None):
    """Optimizer parametre grupları. Görüntü içeren füzyonda iki grup (G-32): ön eğitimli görüntü kodlayıcısı
    HP["pretrained"][hp] ile, sıfırdan başlayan her şey (ortam/ses kodlayıcıları, izdüşüm, dikkat, gate, başlık)
    HP["scratch"][hp] ile. Tek LR olsaydı ortam/ses kodlayıcıları tek modalite eğitimlerinin 3–10 katı küçük LR ile
    eğitilirdi → füzyon, kendi kodlayıcılarından daha az eğitilmiş kodlayıcılarla kıyaslanırdı (A1 karışırdı)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if lrs:   # P3 füzyonu: kodlayıcı başına bir grup + birleşim katmanları (fusion_lrs sırası)
        enc = [[p for p in e.parameters() if p.requires_grad] for e in model.encs]
        ids = {id(p) for g in enc for p in g}
        return [{"params": g, "lr": v} for g, v in zip(enc + [[p for p in params if id(p) not in ids]], lrs, strict=True)]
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
    if D.P4:
        T["hour"] = torch.from_numpy(D.hour_input(P, idx))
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


def home_balance(home, y):
    """Ev dengeli kayıp: örnek ağırlığı w [n] ve o evde sayılacak sınıflar ok [n, 3].
    Bir evde payı < %1 olan sınıf (H2 ve H6'da 2+) o evin softmax'ından çıkarılır; kalan sınıflar evin İÇİNDE eşit
    ağırlık alır, evler de kendi aralarında eşittir. Neden: genel sınıf ağırlığıyla 'bu ev H6, demek ki 2+ değil'
    ezberi kaybı düşürüyordu (G-41). Burada evi bilmek, bilgisiz tahminden daha düşük kayıp vermez."""
    w, ok = np.zeros(len(y), "float32"), np.ones((len(y), 3), bool)
    for h in np.unique(home):
        m = home == h
        n = np.bincount(y[m], minlength=3)
        use = n / n.sum() >= 0.01
        w[m] = np.where(use, 1 / (use.sum() * n.clip(1)), 0)[y[m]]
        ok[m] = use
    ok[w == 0] = True       # sayılmayan örnek (H2'deki 91 '2+'): ağırlığı 0, maske açık kalır ki log(0)·0 = NaN olmasın
    return w / w.mean(), ok


def loss_fn(out, batch, w):
    """Ağırlıklı çapraz entropi. Ana protokol: sınıf ağırlığı w. Ev dengeli kolda örnek ağırlığı ve sınıf maskesi."""
    if "w" not in batch:
        return F.cross_entropy(out.float(), batch["y"], weight=w)
    l = F.cross_entropy(out.float().masked_fill(~batch["ok"], float("-inf")), batch["y"], reduction="none")
    return (l * batch["w"]).sum() / batch["w"].sum()


# elle özelliklerin düzeni (data.features): (hub'dan önceki blok sayısı, hub başına özellik)
FEAT_LAYOUT = {"img": (1, 19), "env": (4, 5), "aud": (4, 1)}


def permute_hubs(batch, names):
    """Her örnekte 5 hub yuvasının sırasını rastgele değiştirir; bütün modalitelerde AYNI sıra (yalnız eğitimde).
    Aynı numaralı kutu her evde başka bir yerde durduğu için yuva numarasının yeni evde anlamı yoktur."""
    B = len(batch["y"])
    perm = torch.rand(B, 5, device=batch["y"].device).argsort(1)
    b, r = dict(batch), torch.arange(B, device=perm.device)[:, None]
    for k in ("img", "aud", "aud_mask"):                       # [B, 5, ...]
        if k in b:
            b[k] = b[k][r, perm]
    for k in ("env", "env_mask"):                              # [B, 180, 25] = 5 hub × 5 sensör
        if k in b:
            x = b[k].view(B, -1, 5, 5)
            b[k] = x.transpose(1, 2)[r, perm].transpose(1, 2).reshape(B, -1, 25)
    if "feat" in b:
        parts = []
        for m, x in zip(names, b["feat"].split([M.FEAT_DIM[m] for m in names], 1)):
            n, d = FEAT_LAYOUT[m]
            parts.append(x.reshape(B, n, 5, d).transpose(1, 2)[r, perm].transpose(1, 2).reshape(B, -1))
        b["feat"] = torch.cat(parts, 1)
    return b


def collapsed(hist):
    """Eğitim çöktü mü? Son ölçümdeki eğitim kaybı en düşük değerin 1,5 katını aştıysa evet (G-41: intermediate hp1).
    Yalnız eğitim kaybına bakar; doğrulama ve test sonucuna bakmaz."""
    t = [h["train_loss"] for h in hist]
    return bool(not np.isfinite(t).all() or t[-1] > 1.5 * min(t))


def batches(T, order, bs):
    for a in range(0, len(order), bs):
        ix = order[a:a + bs]
        yield {k: (v[ix].to(DEV, non_blocking=True).float() if v.dtype == torch.float16 else v[ix].to(DEV))
               for k, v in T.items()}


@torch.no_grad()
def predict_drops(model, T, bs, drops):
    """Füzyon modelinin birden çok eksik modalite durumundaki tahminleri (R1): drops = [None, (0,), (0, 2), …].
    predict'i her durum için ayrı çağırmakla aynı sonucu verir; kodlayıcılar batch başına bir kez çalışır."""
    model.eval()
    P, G = [[] for _ in drops], [[] for _ in drops]
    for batch in batches(T, torch.arange(len(T["y"])), bs):
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            kw = {"outs": [e(batch) for e in model.encs]} if isinstance(model, M.Fusion) else {}
            for j, drop in enumerate(drops):
                d = torch.zeros(len(batch["y"]), len(model.mods), dtype=torch.bool, device=DEV)
                d[:, list(drop or ())] = True
                out, info = model(batch, drop=d if drop else None, **kw)
                P[j].append(out.float().softmax(1).cpu())
                if "gate" in info:
                    G[j].append(info["gate"].float().cpu())
    return [(torch.cat(p).numpy(), torch.cat(g).numpy() if g else None) for p, g in zip(P, G)]


@torch.no_grad()
def predict(model, T, bs):
    """Olasılıklar (+ gated ise örnek başına gate [n, N]) ve ortalama kayıp."""
    model.eval()
    P, G, L = [], [], 0.0
    for batch in batches(T, torch.arange(len(T["y"])), bs):
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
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
    # smoke da tahmin dosyası yazar: biten koşunun tahminlerini küçük alt kümeyle ezmesin
    assert not (smoke and log_f.exists()), f"{tag} kat {fold} bitmiş; smoke'u geçici RESULTS_DIR ile çalıştır"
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
    if D.PROTO in ("p3b", "p3c"):
        wi, ok = home_balance(meta["home"].astype(str).to_numpy()[tr], meta["y"].to_numpy()[tr])
        Ttr["w"], Ttr["ok"] = torch.from_numpy(wi), torch.from_numpy(ok)
    t_data = time.time() - t0

    # P3: sık ölçüm, doğrulama evinin her 3. dakikasıyla (komşu dakikalar neredeyse aynı; ölçüm 3 kat ucuzlar). Seçilen
    # modelin kayda geçen doğrulama skoru eğitim bitince bütün doğrulama evinden hesaplanır.
    Tmon = {k: v[::3] for k, v in Tva.items()} if P3 and not dry else Tva
    model = build().to(DEV)
    bs = 64 if overfit else (128 if "img" in keys else 256)
    lrs = fusion_lrs(mods, fold, hp) if D.PROTO == "p3" and isinstance(model, M.Fusion) else None
    groups = param_groups(model, hp, lrs)
    if lrs:
        lr = dict(zip([f"{m}:{a}" for m, a in mods] + ["fusion_layers"], lrs))
    elif len(groups) > 1:   # görüntülü füzyon: ön eğitimli görüntü kodlayıcı küçük LR, geri kalan (sıfırdan) büyük LR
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
            if D.PROTO == "p3c":
                batch = permute_hubs(batch, names)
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
                loss = loss_fn(out, batch, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item() * len(batch["y"]); n += len(batch["y"])
        t_train += time.time() - t1
        pv, _, vl = predict(model, Tmon, bs * 2)
        m = E.metrics(Tmon["y"].numpy(), pv)
        hist.append({"epoch": ep, "train_loss": tl / n, "val_loss": vl, "val_macro_f1": m["macro_f1"],
                     "val_accuracy": m["accuracy"], "sec": time.time() - t1})
        print(f"{tag} kat {fold} ep {ep}: train {tl / n:.4f}  val {vl:.4f}  F1 {m['macro_f1']:.4f}")
        if m["macro_f1"] > best:   # early stopping: iç doğrulama Macro-F1
            best, bad = m["macro_f1"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if not dry and (not P3 or (ep + 1) % 5 == 0):   # P3'te ölçüm sık: Drive'a 5 ölçümde bir yaz
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist,
                        "best": best, "best_state": best_state, "epoch": ep, "bad": bad}, ck)

    if overfit:   # son epoch modeli (en iyi değil): ezberin ulaştığı nokta
        pv, _, _ = predict(model, Ttr, bs * 2)
        y = Ttr["y"].numpy()
        if "ok" in Ttr:   # ev dengeli kayıpta H2/H6 örneğine 2+ çıktısı hiç öğretilmez; ezber testi de onu saymaz
            pv = pv * Ttr["ok"].numpy()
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
    if P3:
        best = E.metrics(Tva["y"].numpy(), pv)["macro_f1"]
    t_inf = (time.time() - t2) / (len(va) + len(te)) * 1000
    gx = lambda g: None if g is None else {f"gate_{m}": g[:, i] for i, m in enumerate(names)}
    E.save_oof(tag, meta, va, pv, fold, sub="val_hp", extra=gx(gv))
    E.save_oof(tag, meta, te, pt, fold, sub="oof_hp", extra=gx(gt))
    if len(names) > 1:   # R1 dayanıklılık: testte bir (ya da iki) modalite tamamen yok
        from itertools import combinations
        dms = [dm for n in range(1, len(names)) for dm in combinations(range(len(names)), n)]
        for dm, (p, g) in zip(dms, predict_drops(model, Tte, bs * 2, dms)):
            E.save_oof(f"{tag}~no-{'-'.join(names[i] for i in dm)}", meta, te, p, fold, sub="oof_hp", extra=gx(g))
    tot, trn = M.n_params(model)
    enc = [model.enc] if hasattr(model, "enc") else list(getattr(model, "encs", []))
    log = {"encoders": [{"modality": e.mod, "arch": type(e.enc).__name__,
                         "pretrained": getattr(e.enc, "pretrained_name", "none (trained from scratch)"),
                         "frozen": not any(p.requires_grad for p in e.parameters()), "embedding_dim": e.dim,
                         "input": {"img": "5×32×32 → 3×3 mosaic 96×96 → 224×224×3", "env": f"180 steps × ({D.ENV_C} values + {D.ENV_C} masks)" + (" [relative to the home's last 24 h, no gas channels, G-52]" if D.ENV_REL else ""),
                                   "aud": "800 steps × (5 values + 5 masks)"}[e.mod] + (" [30-min history, G-39]" if D.HISTORY and e.mod != "env" else ""),
                         "pooling": "timm default head pooling" if e.mod == "img" else "mean over time/tokens"} for e in enc],
           "model_id": rid, "mods": mods, "hp": hp, "lr": lr, "fold": fold, "seed": SEED + fold,
           "params_total": tot, "params_trainable": trn, "batch_size": bs, "epoch_samples": ep_samples,
           "max_epochs": max_ep, "patience": patience, "val_home": "all (same-home, time split)" if D.PROTO == "same" else D.VAL_HOME[fold], "proto": D.PROTO or "P2", "hour_input": D.P4, "optimizer": "AdamW(wd=0.05)", "schedule": "OneCycle",
           "loss": "cross-entropy, classes balanced within each training home, absent classes masked" if D.PROTO in ("p3b", "p3c") else "cross-entropy, class weights from training fold",
           "hub_permutation": D.PROTO == "p3c", "collapsed": collapsed(hist), "modality_dropout": f"p={DROP_P} per modality, at most one dropped" if mdrop else "none",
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


def choose(model_id, k, need=0):
    """k. dış katta iç doğrulama Macro-F1'i en yüksek HP (test sonucuna bakılmaz, R§2.3); hiç koşu yoksa None.
    Yalnız bu katın kendi doğrulama evi kullanılır: katların ortalamasıyla seçilseydi, dört katta doğrulama evi olan H5
    test evi olduğu kat 3'ün seçimine sızardı. need: ilk `need` HP'nin hepsi bitmiş olmalı."""
    f1, bad = {}, set()
    for hp in range(len(HP["scratch"])):
        j = RES / "runs" / f"{model_id}@hp{hp}" / f"fold{k}.json"
        if j.exists():
            d = json.loads(j.read_text())
            f1[hp] = d["best_val_macro_f1"]
            if P3 and d["collapsed"]:
                bad.add(hp)
    assert set(range(need)) <= set(f1), f"{model_id} kat {k}: eksik HP {sorted(set(range(need)) - set(f1))}"
    if bad and len(bad) < len(f1):   # çöken koşu, sağlam bir eşi varken seçilmez
        print(f"{model_id} kat {k}: çöken HP {sorted(bad)} seçim dışı")
        f1 = {h: v for h, v in f1.items() if h not in bad}
    return max(f1, key=f1.get) if f1 else None


def edge_hp(hp, group):
    """Seçilen LR 4 temel değerin en küçüğüyse hp4'ü, en büyüğüyse hp5'i döndürür, değilse None (Tuning Playbook: en iyi
    değer aralığın kenarındaysa aralık genişletilir). Bir kez genişletilir; hp4/hp5 seçilirse yeniden genişletilmez."""
    lrs = [HP[group][h]["lr"] for h in range(4)]
    return {lrs.index(min(lrs)): 4, lrs.index(max(lrs)): 5}.get(hp)


def lr_table():
    """Bütün P3 koşularının LR arama tablosu → lr_search.csv. Yalnız doğrulama sayıları; test skoru yazılmaz."""
    import pandas as pd
    R = []
    for s in sorted((RES / "runs").glob("*.selected.json")):
        ch, m = json.loads(s.read_text()), s.name.removesuffix(".selected.json")
        for f in sorted((RES / "runs").glob(f"{m}@hp*/fold*.json")):
            d = json.loads(f.read_text()); h = d["history"]
            if isinstance(d["lr"], dict):   # kodlayıcılı füzyon: LR'si miras (G-47), bu aramanın parçası değil
                continue
            R.append({"model": m, "fold": d["fold"], "hp": d["hp"], "lr": d["lr"], "val_macro_f1": d["best_val_macro_f1"],
                      "best_eval": max(h, key=lambda e: e["val_macro_f1"])["epoch"], "collapsed": d["collapsed"],
                      "chosen": ch[str(d["fold"])] == d["hp"]})
    T = pd.DataFrame(R)
    T.to_csv(RES / "lr_search.csv", index=False, float_format="%.6g")
    f = "{:.3f}".format
    print("Doğrulama Macro-F1, LR başına kat ortalaması (yalnız bilgi; seçim her katta ayrı; boş kenar değerler eksik katlıdır):")
    print(T.pivot_table(index="model", columns="lr", values="val_macro_f1").to_string(float_format=f, na_rep="-"))
    print("\nHer katta seçilen LR:")
    print(T[T["chosen"]].pivot(index="model", columns="fold", values="lr").to_string(float_format="{:.0e}".format))
    print("\nSeçilen modellerin doğrulama Macro-F1'i:")
    print(T[T["chosen"]].groupby("model")["val_macro_f1"].agg(["mean", "std"]).to_string(float_format=f))
    print("\nÇöken koşular:", T[T["collapsed"]][["model", "fold", "lr"]].values.tolist() or "yok")


def select(model_id):
    """Her dış katta iç doğrulama Macro-F1'i yüksek olan HP'yi seç (test sonucuna bakılmaz, R§2.3)
    → oof/<model_id>.csv ve val/<model_id>.csv. Robustness varyantları (~noA, ~noB) aynı seçimi izler."""
    import pandas as pd
    chosen = {}
    for k in range(D.N_FOLDS):
        hp = choose(model_id, k, need=n_hp(model_id) if D.PROTO == "p3" else 0)
        if hp is not None:
            chosen[k] = hp
    for sub, src in [("oof", "oof_hp"), ("val", "val_hp")]:
        suffixes = {f.name.split("@hp", 1)[1][1:].removesuffix(".csv") for f in (RES / src).glob(f"{model_id}@hp*.csv")}
        for suffix in sorted(suffixes):
            parts = []
            for k, hp in chosen.items():
                f = RES / src / f"{model_id}@hp{hp}{suffix}.csv"
                if f.exists():
                    d = pd.read_csv(f)
                    d = d[d["fold"] == k]
                    if D.PROTO == "p3":   # tahmin dosyası, kaydı tutulan koşunun tam çıktısı mı?
                        g = json.loads((RES / "runs" / f"{model_id}@hp{hp}" / f"fold{k}.json").read_text())
                        n = g["n_test" if sub == "oof" else "n_val"]
                        assert len(d) == n, f"{f.name} kat {k}: {len(d)} satır, {n} olmalı"
                    parts.append(d.assign(model_id=model_id + suffix))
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
    elif r.cmd == "p3-check":   # düzeltmelerin öz-denetimi (eğitim yok)
        home = np.array(["A"] * 100 + ["B"] * 100); y = np.r_[np.repeat([0, 1, 2], [20, 30, 50]), np.repeat([0, 1], [70, 30])]
        w, ok = home_balance(home, y)
        T = {"y": torch.from_numpy(y), "w": torch.from_numpy(w), "ok": torch.from_numpy(ok)}
        # bilgisiz çıktı ile yalnız evi bilen en iyi çıktı aynı kaybı vermeli
        z = torch.zeros(200, 3); base = loss_fn(z, T, None)
        a = torch.zeros(2, 3, requires_grad=True); o = torch.optim.LBFGS([a], max_iter=50)
        ix = torch.from_numpy((home == "B").astype(int))
        def cl():
            o.zero_grad(); l = loss_fn(a[ix], T, None); l.backward(); return l
        o.step(cl)
        assert abs(base - (np.log(3) + np.log(2)) / 2) < 1e-4 and abs(cl() - base) < 1e-4, (base, cl())
        assert not ok[150, 2] and torch.isfinite(a.grad).all()
        y2 = y.copy(); y2 = np.r_[y2, np.zeros(200, int), 2]; h2 = np.r_[home, np.repeat("B", 201)]   # B'de tek bir '2'
        w2, ok2 = home_balance(h2, y2); T2 = {"y": torch.from_numpy(y2), "w": torch.from_numpy(w2), "ok": torch.from_numpy(ok2)}
        g = torch.randn(401, 3, requires_grad=True); loss_fn(g, T2, None).backward()
        assert w2[-1] == 0 and torch.isfinite(g.grad).all() and (g.grad[-1] == 0).all()
        # hub karıştırma: hub kimliği taşıyan sahte girdide bütün modaliteler ve elle özellikler aynı sırayı almalı
        B, k = 32, torch.arange(5.)
        env = (k[:, None] * 10 + torch.arange(5.)).reshape(1, 1, 25).expand(B, 180, 25)
        b = permute_hubs({"y": torch.zeros(B), "img": k.view(1, 5, 1, 1).expand(B, 5, 32, 32), "aud": k.view(1, 5, 1).expand(B, 5, 800),
                          "aud_mask": k.view(1, 5).expand(B, 5), "env": env,
                          "feat": torch.cat([k.repeat_interleave(19), (k[:, None] * 10 + torch.arange(5.)).flatten().repeat(4), k.repeat(4)])
                          .expand(B, -1)}, ["img", "env", "aud"])
        p = b["aud_mask"]
        assert (p.sort(1)[0] == k).all() and not (p == k).all()
        assert (b["img"][:, :, 3, 3] == p).all() and (b["aud"][:, :, 7] == p).all()
        e = b["env"].view(B, 180, 5, 5)
        assert (e[:, 0].div(10, rounding_mode="floor") == p[..., None]).all() and (e % 10 == torch.arange(5.)).all()
        fi, fe, fa = b["feat"].split([95, 100, 20], 1)
        assert (fi.view(B, 5, 19) == p[..., None]).all() and (fa.view(B, 4, 5) == p[:, None]).all() and (fe.view(B, 4, 25) == b["env"][:, :1]).all()
        H = lambda *t: [{"train_loss": v} for v in t]
        assert collapsed(H(.6, .46, .9, 1.0)) and not collapsed(H(.9, .5, .4, .42)) and collapsed(H(.5, float("nan")))
        if D.PROTO == "p3":   # kenar kuralı: 4 temel değerin en küçüğü → hp4 (daha küçük), en büyüğü → hp5 (daha büyük)
            for g, lo, hi in (("pretrained", 2, 1), ("scratch", 2, 3)):
                v = [q["lr"] for q in HP[g]]
                assert edge_hp(lo, g) == 4 and edge_hp(hi, g) == 5 and sum(edge_hp(h, g) is None for h in range(6)) == 4
                assert v[4] == min(v) and v[5] == max(v) and sorted(v[:4])[0] == v[lo] and sorted(v[:4])[3] == v[hi]
            # füzyon (G-47): her parametre tam bir grupta ve doğru LR'de; toplu dayanıklılık tahmini tek tek tahminle aynı
            import tempfile
            torch.manual_seed(0)
            RES, ms = Path(tempfile.mkdtemp()), [("env", "tcn"), ("aud", "patchtst")]
            for (mo, ar), h, v in zip(ms, (3, 0), (3e-3, 3e-4)):
                (RES / "runs" / f"{mo}_{ar}@hp{h}").mkdir(parents=True)
                (RES / "runs" / f"{mo}_{ar}.selected.json").write_text(json.dumps({"2": h}))
                (RES / "runs" / f"{mo}_{ar}@hp{h}" / "fold2.json").write_text(json.dumps({"lr": v}))
            assert np.allclose(fusion_lrs(ms, 2, 0), [3e-3, 3e-4, 1e-3]) and np.allclose(fusion_lrs(ms, 2, 1), [9e-4, 9e-5, 3e-4])
            T = {"env": torch.randn(6, 180, 25), "env_mask": torch.ones(6, 180, 25, dtype=torch.bool),
                 "aud": torch.randn(6, 5, 800), "aud_mask": torch.ones(6, 5, dtype=torch.bool), "y": torch.zeros(6).long()}
            for kind in ("gated", "intermediate", "concat"):
                f = M.Fusion(ms, kind).to(DEV).eval()
                G = param_groups(f, 0, fusion_lrs(ms, 2, 0))
                assert sorted(id(p) for q in G for p in q["params"]) == sorted(id(p) for p in f.parameters())
                assert {id(p) for p in G[0]["params"]} == {id(p) for p in f.encs[0].parameters()} and G[2]["lr"] == 1e-3
                R = predict_drops(f, T, 6, [None, (0,), (1,)])
                assert np.allclose(R[0][0], predict(f, T, 6)[0], atol=1e-5)
                # karşılaştırma aynı sayı duyarlılığında (GPU'da bfloat16): tam duyarlıkla kıyas yuvarlama farkına takılır
                with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    b = next(batches(T, torch.arange(6), 6))
                    d = torch.tensor([[True, False]] * 6, device=DEV)
                    assert np.allclose(R[1][0], f(b, drop=d)[0].float().softmax(1).cpu().numpy(), atol=1e-4)
                assert not np.allclose(R[1][0], R[2][0], atol=1e-2)
            assert n_hp("fuse_gated-env+aud") == 2 and n_hp("fuse_early-img+env+aud") == n_hp("env_tcn") == 4
        if D.P4:
            # Saat öğrenilebiliyor mu? Sahte veri: etiket yalnız saate bağlı ve günde iki tepeli (07–10 ve 18–23 arası 1,
            # gece 2, kalan 0). Kodlayıcı yerine gürültü gömmesi. Pilotun en küçük LR'si ve adım sayısıyla iki başlık denenir.
            def learn(head, bs=128, lr=1e-4):
                torch.manual_seed(0); g = torch.Generator().manual_seed(1)
                opt = torch.optim.AdamW(head.parameters(), weight_decay=0.05); n = 240_000 // bs
                sc = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n + 1, pct_start=0.1)
                def draw(b):
                    t = torch.rand(b, generator=g) * 24
                    y = torch.where((t < 6) | (t >= 23), 2, torch.where(((t >= 7) & (t < 10)) | (t >= 18), 1, 0))
                    return torch.randn(b, 64, generator=g), {"hour": torch.stack([(t * np.pi / 12).sin(), (t * np.pi / 12).cos()], 1)}, y
                for _ in range(n):
                    z, b, y = draw(bs); l = F.cross_entropy(head(z, b), y)
                    opt.zero_grad(); l.backward(); opt.step(); sc.step()
                head.eval(); z, b, y = draw(5000)
                return E.metrics(y.numpy(), head(z, b).detach().softmax(1).numpy())["macro_f1"]
            class Raw(torch.nn.Module):   # karşılaştırma: (sin, cos) doğrudan doğrusal başlığa
                def __init__(self):
                    super().__init__(); self.o = torch.nn.Linear(66, 3)
                def forward(self, z, b):
                    return self.o(torch.cat([z, b["hour"]], 1))
            a, b = learn(M.HourHead(64)), learn(Raw())
            print(f"saat öğrenme (sahte veri, LR 1e-4): saat gömmesi {a:.2f}, doğrudan sin/cos {b:.2f}")
            assert a > 0.6 and a > b
        print("p3-check ok")
    elif r.cmd == "select":
        select(r.model)
    elif r.cmd == "all-folds":
        mods = parse_mods(r.mods)
        rid, group, fused = run_id(r.model, mods), spec(r.model, mods)[2], any(a for _, a in mods)
        for k in range(D.N_FOLDS):
            for hp in range(n_hp(rid)):
                run(r.model, k, hp, mods)
            # kenar kuralı yalnız LR araması yapan modellerde; füzyonda LR kodlayıcılardan miras
            if D.PROTO == "p3" and not fused and (e := edge_hp(choose(rid, k, need=N_HP), group)) is not None:
                print(f"{rid} kat {k}: en iyi LR aralığın kenarında → {HP[group][e]['lr']:g} da deneniyor")
                run(r.model, k, e, mods)
        select(rid)
    elif r.cmd == "lr-table":
        lr_table()
    else:
        run(r.cmd, r.fold, r.hp, parse_mods(r.mods), smoke=r.smoke, overfit=r.overfit)
