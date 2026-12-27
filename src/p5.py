"""P5: son tur. Tek tek denenip elenen düzeltmeler ilk kez BİRLİKTE denenir (tasarım: docs/P5_PLANI.md, G-70).

    python src/p5.py build                 dakikalık tablo → data/pack/p5.npz   (eğitim yok; data/processed ister)
    python src/p5.py check                 sahte veriyle öz-denetim             (Colab; akış ve skor denetimi: src/p5_check.py)
    python src/p5.py overfit gated         ezber testi: 512 örnek               (Colab)
    python src/p5.py run yeni gated        bir ayarın bütün koşuları, biteni atlar (Colab)
    python src/p5.py score                 seçim (yalnız doğrulama) + tablo + istatistik

P3'ten farkı ve nedeni:
    1. Saat girdidir. Gece ev dolu ama sessizdir; saati bilmeyen model sesi yanlış yorumlar.
    2. Üç modalite de son 30 dakikayı görür (P3'te ses ve görüntü yalnız 10 saniye görüyordu).
    3. Ağa sahne değil DEĞİŞİM verilir: kare eksi son 30 dakikanın ortalama karesi. Boş odanın görüntüsü ağa hiç girmez,
       bu yüzden "bu oda H1" ezberi zorlaşır; içeri giren insan ise farkta kalır.
    4. Görüntü ağı aynı anda "bu karede insan var mı?" sorusunu da öğrenir (veri setinin hazır etiketi; yalnız eğitim evleri).
    5. Bütün hub'lar AYNI ağdan geçer, sonra hub'ların en yükseği ve ortalaması alınır: kutu numarası ezberlenemez.
    6. Ortam değerleri evin son 24 saatine göredir; kayıp ev içinde dengelidir (train.home_balance).
    7. Durma noktası tek doğrulama evine göre değil, 4–5 evin ortalamasına göre seçilir (iç içe ev-dışı-bırakma).

Senaryolar:
    yeni    test evi hiç görülmemiş (P3 ile aynı 5 dış kat). Dış katın dışındaki her ev sırayla doğrulama olur; bu 4–5 modelin
            olasılıkları ortalanır.
    tanidik ev biliniyor, gelecek günler tahmin ediliyor: her ev 6 eşit zaman parçası; parça j (1–5) test, öncesi eğitim, arada
            6 saat boşluk (yönergedeki "5 kronolojik değerlendirme").
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import evaluate as E  # noqa: E402
import train as TR  # noqa: E402
from models import ts_encoder  # noqa: E402
from pack_hist import roll, segments  # noqa: E402

RES, DEV = E.RES, TR.DEV
HOMES = ["H1", "H2", "H3", "H4", "H5", "H6"]
L, W = 30, 64                              # geçmiş (dakika), katman genişliği
# Tek ayar, arama yok: P3'te kat başına öğrenme hızı araması yeni evde kazanç getirmedi (G-46). 1e-3, sıfırdan eğitilen küçük
# ağlarda P3'ün de denediği değer. Toplam 240 bin örnek P3 ile aynı; 20 binde bir ölçülür.
LR, BS, STEP, EVALS = 1e-3, 256, 20_000, 12
ALL = ("img", "env", "aud")
CFG = {"saat": dict(mods=()),              # sensörsüz referans: aynı ağ, yalnız saat (tanıdık evde saat + ev)
       "env": dict(mods=("env",)), "aud": dict(mods=("aud",)), "img": dict(mods=("img",)),
       "early": dict(mods=ALL, kind="early"), "gated": dict(mods=ALL, kind="gated"),
       "gated-saatsiz": dict(mods=ALL, kind="gated", hour=False),      # ablation: 1. madde olmadan
       "gated-insansiz": dict(mods=ALL, kind="gated", person=0.0),     # ablation: 4. madde olmadan
       "gated-anlik": dict(mods=ALL, kind="gated", hist=1)}            # ablation: 2. madde olmadan
FUSIONS, UNIS = ("early", "gated", "late"), ("img", "env", "aud")
SCENARIOS = ("yeni", "tanidik")


# ---------------------------------------------------------------- veri

def home_minutes(h):
    """Bir evin dakikalık ses özeti ve 'karede insan' etiketi. Ses: o dakikanın 6 penceresi (şimdiki ve önceki 5) →
    ortalama, std, en yüksek. Paket dakikada tek 10 sn'lik pencere tutuyordu; kısa sesler artık kaçmaz."""
    from build import OUT, hubs_of
    warnings.simplefilter("ignore", RuntimeWarning)                   # hiç ölçümü olmayan dakika → NaN, beklenen durum
    ts = pd.read_parquet(OUT / h / "labels.parquet", columns=["ts"])["ts"].to_numpy().astype("datetime64[s]").astype("int64")
    i = np.arange(0, len(ts), 6)
    j = np.clip(i[:, None] - np.arange(5, -1, -1), 0, None)
    near = ts[i][:, None] - ts[j] < 60                               # gün atlaması varsa önceki pencere sayılmaz
    aud, person = np.full((len(i), 5, 3), np.nan, "float32"), np.full((len(i), 5), -1, "int8")
    for k, hub in enumerate(hubs_of(h)):
        A, s = np.load(OUT / h / f"{hub}_aud.npy", mmap_mode="r"), np.full((len(ts), 3), np.nan, "float32")
        for a in range(0, len(ts), 10_000):
            x = A[a:a + 10_000].astype("float32")
            s[a:a + len(x)] = np.stack([x.mean(1), x.std(1), x.max(1)], 1)
        s[~pd.read_parquet(OUT / h / f"{hub}_aud.parquet")["aud_ok"].to_numpy()] = np.nan
        v = np.where(near[..., None], s[j], np.nan)                  # [n, 6, 3]
        aud[:, k] = np.stack([np.nanmean(v[..., 0], 1), np.nanmean(v[..., 1], 1), np.nanmax(v[..., 2], 1)], 1)
        person[:, k] = pd.read_parquet(OUT / h / f"{hub}_img.parquet", columns=["zone"])["zone"].to_numpy()[i]
    return aud, person


def relative_24h(x, ts, home):
    """(değer − evin son 24 saatinin ortalaması) / std. Yalnız geçmişe bakar; en az 1 saat ölçüm ister (G-52'deki formül)."""
    out = np.full_like(x, np.nan)
    for h in np.unique(home):
        m = home == h
        d = pd.DataFrame(x[m].reshape(m.sum(), -1).astype("float64"), index=pd.DatetimeIndex(ts[m]))
        r = d.rolling("24h", min_periods=60)
        out[m] = ((d - r.mean()) / r.std(ddof=0).clip(lower=1e-3)).clip(-10, 10).to_numpy().reshape(x[m].shape)
    return out


def build(pack=D.PACK):
    """p5.npz: aud [N,5,3], env [N,5,3] (sıcaklık, nem, ışık; son 24 saate göre), person [N,5] (1 var, 0 yok, −1 etiket yok)."""
    warnings.simplefilter("ignore", RuntimeWarning)
    meta = pd.read_parquet(pack / "meta.parquet")
    A, Z = zip(*map(home_minutes, HOMES))                             # evler sırayla: 8 GB'lık bilgisayarı zorlamasın
    P = {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in ("env", "env_ts", "env_home")}
    env, row = np.full((len(meta), 5, 3), np.nan, "float32"), meta["row"].to_numpy()
    for a in range(0, len(meta), 20_000):
        w = D.env_window(P, row[a:a + 20_000], 6)[0]                  # dakikanın 6 ölçümü
        env[a:a + 20_000] = np.nanmean(w, 1).reshape(-1, 5, 5)[:, :, 1:4]
    env = relative_24h(env, meta["ts"].to_numpy(), meta["home"].astype(str).to_numpy())
    aud, person = np.concatenate(A), np.concatenate(Z)
    assert len(aud) == len(meta)
    img_ok = np.load(pack / "img_mask.npy")
    assert ((person >= 0) == img_ok).all(), "her karenin etiketi, her etiketin karesi olmalı"
    np.savez_compressed(pack / "p5.npz", aud=aud, env=env, person=person)
    print(f"p5.npz: {len(meta):,} dakika, 'insan var' kare {int((person == 1).sum()):,} / {int(img_ok.sum()):,}, "
          f"ses ölçülen yuva %{100 * np.isfinite(aud[..., 0]).mean():.0f}, ortam %{100 * np.isfinite(env[..., 0]).mean():.0f}")


def background(pack, meta, img, ok):
    """Her karenin arka planı = aynı kameranın son 30 dakikasının ortalaması. Bir kez hesaplanır, diske yazılır."""
    f = pack / "p5_bg.npy"
    if not f.exists():
        tmp = pack / f"p5_bg.{os.getpid()}.npy"
        out = np.lib.format.open_memmap(tmp, "w+", dtype="uint8", shape=img.shape)
        for a, b in segments(meta):
            for k in range(5):
                out[a:b, k] = np.rint(roll(img[a:b, k], ok[a:b, k])[0])
        out.flush(); os.replace(tmp, f)                               # yarım dosya kalmasın
    return np.load(f, mmap_mode="r")


def load(pack=D.PACK, dev=DEV):
    """Bütün veri GPU belleğinde durur (~2,3 GB); pencereler gerektikçe satır numarasıyla toplanır."""
    pack = Path(pack)
    meta, z = pd.read_parquet(pack / "meta.parquet"), np.load(pack / "p5.npz")
    img, ok = np.load(pack / "img.npy", mmap_mode="r"), np.load(pack / "img_mask.npy")
    assert len(z["aud"]) == len(meta) == len(img)
    age = np.concatenate([np.arange(b - a) for a, b in segments(meta)])   # kesintisiz kaydın kaçıncı dakikası
    t = lambda a: torch.from_numpy(np.array(a)).to(dev)
    B = {"img": t(img), "bg": t(background(pack, meta, img, ok)), "img_ok": t(ok), "age": t(age), "person": t(z["person"]),
         "prev_ok": t(ok & np.r_[ok[:1] & False, ok[:-1]] & (age > 0)[:, None]), "ctx": t(D.hour_input({"meta": meta}, np.arange(len(meta))))}
    for m in ("aud", "env"):
        x = z[m]; B[m + "_ok"] = t(np.isfinite(x).any(-1)); B[m] = t(x)
    B["home"] = t(meta["home"].astype(str).str[1].astype(int).to_numpy() - 1)
    return meta, B


# ---------------------------------------------------------------- model

class GroupNorm(nn.GroupNorm):
    """Aynı normalizasyon, girdinin kendi sayı biçiminde. PyTorch bu katmanı otomatik karma duyarlıkta 32 bite çevirip geri
    çeviriyordu; adım süresinin üçte biri buna gidiyordu (L4'te 0,199 → 0,138 sn/adım)."""

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return F.group_norm(x, self.num_groups, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


class FrameNet(nn.Module):
    """Tek kameranın tek dakikası (2 kanal: arka plandan fark, önceki dakikadan fark) → 64 sayılık özet + 'karede insan'
    olasılığı. Uzamsal havuzlama en yüksek değerle: insan karenin küçük bir yerindedir, ortalama onu silerdi."""

    def __init__(self):
        super().__init__()
        c = (2, 32, 64, 128)
        self.conv = nn.Sequential(*[m for a, b in zip(c, c[1:]) for m in (nn.Conv2d(a, b, 3, 2, 1), GroupNorm(8, b), nn.GELU())])
        self.emb, self.person = nn.Sequential(nn.Linear(128, W), nn.GELU()), nn.Linear(W, 1)

    def forward(self, x):
        e = self.emb(self.conv(x).amax((2, 3)))
        p = self.person(e)
        return torch.cat([e, p.sigmoid()], 1), p[:, 0]


def frames(B, i, k):
    """(dakika i, hub k) kareleri → [n, 2, 32, 32] değişim görüntüsü. Karenin genel ışık kayması çıkarılır (lamba açılınca
    bütün kare değişmesin). Önceki dakikanın karesi yoksa ikinci kanal 0."""
    c = lambda x: x.float() - x.float().mean((1, 2), keepdim=True)
    f = c(B["img"][i, k])
    prev = (f - c(B["img"][(i - 1).clamp(min=0), k])) * B["prev_ok"][i, k][:, None, None]
    return (torch.stack([f - c(B["bg"][i, k]), prev], 1) / 30).clamp(-5, 5)


class HubEnc(nn.Module):
    """Bir modalitenin bir dakikası: 5 hub'ın hepsi aynı ağdan geçer, sonra ölçümü olan hub'ların en yükseği ve ortalaması.
    Hub'ların sırası sonucu değiştirmez. Çıktının son sayısı 'bu dakikada ölçüm var mı' bilgisidir."""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.net = FrameNet() if mod == "img" else nn.Sequential(nn.Linear(3, W), nn.GELU(), nn.Linear(W, W), nn.GELU())
        self.dim = 2 * (W + (mod == "img")) + 1
        self.register_buffer("mu", torch.zeros(3)); self.register_buffer("sd", torch.ones(3))

    def fit(self, B, tr):
        """Ölçek yalnız eğitim dakikalarından öğrenilir (yönerge R§2.2). Kareler zaten farktır, ölçek öğrenmez."""
        if self.mod != "img":
            x = B[self.mod][tr].flatten(0, 1); ok = torch.isfinite(x); n = ok.sum(0).clamp(min=1); x = x.nan_to_num()
            self.mu = x.sum(0) / n; self.sd = (((x - self.mu) ** 2 * ok).sum(0) / n).sqrt().clamp(min=1e-3)

    def forward(self, B, u):
        ok = B[self.mod + "_ok"][u]                                   # [n, 5]
        if self.mod == "img":
            i, k = u[:, None].expand_as(ok)[ok], torch.arange(5, device=u.device).expand_as(ok)[ok]
            x = frames(B, i, k)
            if self.training:                                         # rastgele ayna: "insan hep solda" ezberi olmasın
                x = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < .5, x.flip(3), x)
            e, p = self.net(x); aux = (p, B["person"][i, k])
        else:
            e, aux = self.net(((B[self.mod][u][ok] - self.mu) / self.sd).nan_to_num().clamp(-5, 5)), None
        full = e.new_zeros(*ok.shape, e.shape[1]); full[ok] = e
        some = ok.any(1, keepdim=True)
        top = torch.where(some, full.masked_fill(~ok[..., None], float("-inf")).amax(1), 0)
        return torch.cat([top, full.sum(1) / ok.sum(1, keepdim=True).clamp(min=1), some.to(e.dtype)], 1), aux


class Net(nn.Module):
    """Dakika özetleri → zaman ağı (TCN, 30 dakika) → son / ortalama / en yüksek → birleşim → saat ile birlikte sınıf.
    kind: tek (tek modalite) · early (dakika özetleri baştan birleşir, tek zaman ağı) · gated (her modalitenin zaman ağı
    ayrı; örnek başına öğrenilen ağırlıkla toplanır, P3'teki formül). Late füzyon eğitim istemez: score() içinde."""

    def __init__(self, mods, kind="tek", hour=True, hist=L, person=1.0, n_ctx=2):
        super().__init__()
        self.kind, self.hour, self.hist, self.lam, self.n_ctx = kind, hour, hist, person, n_ctx
        self.hub = nn.ModuleDict({m: HubEnc(m) for m in mods})
        d = [e.dim for e in self.hub.values()]
        d = [sum(d)] if kind == "early" else d
        self.time = nn.ModuleList([ts_encoder("tcn", c + n_ctx, L) for c in d])
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(3 * t.dim, W), nn.GELU()) for t in self.time])
        self.gate = nn.Linear(len(d) * W, len(d) * W) if kind == "gated" else None
        self.ctx = nn.Sequential(nn.Linear(n_ctx, W), nn.GELU())
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(W * (1 + (len(d) > 0)), W), nn.GELU(), nn.Dropout(.2), nn.Linear(W, 3))

    def context(self, B, u):
        """Saat (sin, cos); tanıdık ev senaryosunda evin numarası da (o senaryoda hangi evde olunduğu bilinir)."""
        c = B["ctx"][u] * self.hour
        return c if self.n_ctx == 2 else torch.cat([c, F.one_hot(B["home"][u], 6).to(c.dtype)], 1)

    def forward(self, B, i):
        """i: örneklerin satır numaraları. → (sınıf puanları [n, 3], karede-insan (puan, etiket) ya da None)"""
        lag = torch.arange(L - 1, -1, -1, device=i.device)
        ok = lag < (B["age"][i] + 1).clamp(max=self.hist)[:, None]    # başka eve, gün atlamasına ve geleceğe taşmaz
        u, inv = torch.unique(torch.where(ok, i[:, None] - lag, i[:, None]), return_inverse=True)   # ortak dakikalar bir kez
        X, aux = [], None
        for e in self.hub.values():
            x, a = e(B, u); X.append(x[inv] * ok[..., None]); aux = a or aux
        n, keep = len(X), torch.ones(len(i), max(len(X), 1), dtype=torch.bool, device=i.device)
        if self.training and n > 1:                                   # P3 ile aynı modality dropout: %10'ar, en fazla biri
            r, m = torch.rand(len(i), 1, device=i.device), torch.arange(n, device=i.device)
            keep = ~((r >= m * TR.DROP_P) & (r < (m + 1) * TR.DROP_P))
            X = [x * keep[:, j, None, None] for j, x in enumerate(X)]
        X = [torch.cat(X, -1)] if self.kind == "early" else X
        c = self.context(B, u)[inv] * ok[..., None]
        Z = []
        for x, t, p in zip(X, self.time, self.proj):
            h = t(torch.cat([x, c], -1))[1]
            Z.append(p(torch.cat([h[:, -1], h.mean(1), h.amax(1)], 1)))
        if self.gate:
            z = torch.stack(Z, 1)
            g = self.gate(z.flatten(1)).view_as(z).float().masked_fill(~keep[..., None], float("-inf")).softmax(1)
            Z = [(g * z).sum(1)]
        return self.head(torch.cat([*Z, self.ctx(self.context(B, i))], 1)), aux


# ---------------------------------------------------------------- bölme

def folds(scen):
    """Koşu listesi [(dış kat, iç doğrulama adı)]. yeni: dış katın dışındaki her ev sırayla doğrulama (24 koşu)."""
    if scen == "tanidik":
        return [(j, "son") for j in range(1, 6)]
    fold = {"H1": 0, "H3": 1, "H4": 2, "H5": 3, "H2": 4, "H6": 4}     # pack.FOLD ile aynı (check doğrular)
    return [(k, h) for k in range(5) for h in HOMES if fold[h] != k]


def split(meta, scen, k, v):
    """→ (eğitim, doğrulama, test) satır numaraları."""
    home = meta["home"].astype(str).to_numpy()
    if scen == "yeni":
        te = meta["fold"].to_numpy() == k
        return np.flatnonzero(~te & (home != v)), np.flatnonzero(home == v), np.flatnonzero(te)
    out, gap = ([], [], []), pd.Timedelta(hours=6)
    for h in HOMES:
        ix = np.flatnonzero(home == h); t = meta["ts"].iloc[ix]; e = np.linspace(0, len(ix), 7).astype(int)
        past = ix[(t < t.iloc[e[k]] - gap).to_numpy()]
        cut = past[int(.8 * len(past))]                               # geçmişin son %20'si doğrulama, arada yine 6 saat
        out[0].append(past[(meta["ts"].iloc[past] < meta["ts"].iloc[cut] - gap).to_numpy()])
        out[1].append(past[past >= cut]); out[2].append(ix[e[k]:e[k + 1]])
    return tuple(np.concatenate(o) for o in out)


def home_f1(meta, idx, p):
    """Macro-F1 ev ev hesaplanıp ortalanır: evler karıştırılırsa 'hangi ev' bilgisi bile skoru yükseltir."""
    h, y = meta["home"].astype(str).to_numpy()[idx], meta["y"].to_numpy()[idx]
    return float(np.mean([E.metrics(y[h == g], p[h == g])["macro_f1"] for g in np.unique(h)]))


# ---------------------------------------------------------------- eğitim

def amp():
    return torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda")


@torch.no_grad()
def predict(net, B, idx, bs=2048):
    """Olasılıklar. idx sıralıdır: komşu pencereler aynı dakikaları paylaşır, her dakika bir kez kodlanır (hızlı)."""
    net.eval(); out = []
    for a in range(0, len(idx), bs):
        with amp():
            o = net(B, torch.from_numpy(idx[a:a + bs]).to(DEV))[0]
        out.append(o.float().softmax(1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def person_auc(net, B, idx):
    """Doğrulama evindeki karelerde 'insan var mı' AUC'si: yardımcı görev yeni eve taşınıyor mu? (yalnız bilgi)"""
    from signal_check import auc
    if "img" not in net.hub:
        return None
    net.eval(); P, Y = [], []
    for a in range(0, len(idx), 4096):
        with amp():
            p, y = net.hub["img"](B, torch.from_numpy(idx[a:a + 4096]).to(DEV))[1]
        P.append(p.float().cpu()); Y.append(y.cpu())
    return float(auc(torch.cat(P).numpy().astype("float64"), torch.cat(Y).numpy() == 1))


def fit(net, B, meta, tr, seed, evals, step, after):
    """Ortak eğitim döngüsü: AdamW + OneCycle, ev içinde dengeli kayıp + λ × 'karede insan' kaybı. Her ölçümde after(e)."""
    y, home = meta["y"].to_numpy(), meta["home"].astype(str).to_numpy()
    w, okc = TR.home_balance(home[tr], y[tr])
    t = lambda a: torch.from_numpy(np.asarray(a)).to(DEV)
    tr_, w, okc, y_ = t(tr), t(w), t(okc), t(y[tr]).long()
    for e in net.hub.values():
        e.fit(B, tr_)
    lab = B["person"][tr_]; pos = ((lab == 0).sum() / (lab == 1).sum().clamp(min=1)).clamp(max=50)   # insanlı kare az: ağırlık
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.05)
    n = min(step, len(tr)); per = (n + BS - 1) // BS
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=evals * per + 1, pct_start=.1)
    g, hist = torch.Generator().manual_seed(seed), []
    for ev in range(evals):
        net.train(); tot = 0.0
        for j in torch.randperm(len(tr), generator=g)[:n].to(DEV).split(BS):
            with amp():
                out, aux = net(B, tr_[j])
                loss = TR.loss_fn(out, {"y": y_[j], "w": w[j], "ok": okc[j]}, None)
                if aux and net.lam:
                    loss = loss + net.lam * F.binary_cross_entropy_with_logits(aux[0].float(), (aux[1] == 1).float(), pos_weight=pos)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tot += float(loss.detach()) * len(j)
        hist.append(tot / n); after(ev)
    return hist


def run(scen, cfg, k, v, meta, B):
    """Tek koşu. Her ölçümde doğrulama ve test olasılıkları saklanır; hangisinin kullanılacağına score() yalnız
    doğrulama evlerine bakarak karar verir. Test skoru burada hesaplanmaz ve ekrana yazılmaz."""
    f = RES / "runs" / f"{scen}-{cfg}" / f"k{k}-{v}"
    if f.with_suffix(".json").exists():
        return
    seed = TR.SEED + 100 * k + (HOMES.index(v) if v in HOMES else 0)
    torch.manual_seed(seed); t0 = time.time()
    tr, va, te = split(meta, scen, k, v)
    net = Net(**CFG[cfg], n_ctx=8 if scen == "tanidik" else 2).to(DEV)
    PV, PT = [], []
    hist = fit(net, B, meta, tr, seed, EVALS, STEP, lambda _: (PV.append(predict(net, B, va)), PT.append(predict(net, B, te))))
    curve = [home_f1(meta, va, p) for p in PV]
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f.with_suffix(".npz"), va=va, te=te, pv=np.stack(PV).astype("float16"), pt=np.stack(PT).astype("float16"))
    log = {"scenario": scen, "config": cfg, "fold": k, "val": v, "seed": seed, "lr": LR, "batch_size": BS, "samples_per_eval": STEP,
           "params": sum(p.numel() for p in net.parameters()), "train_loss": hist, "val_macro_f1": curve,
           "collapsed": TR.collapsed([{"train_loss": x} for x in hist]), "person_auc_val": person_auc(net, B, va),
           "n_train": len(tr), "n_val": len(va), "n_test": len(te), "sec": time.time() - t0,
           "device": torch.cuda.get_device_name() if DEV == "cuda" else DEV, "torch": torch.__version__}
    f.with_suffix(".json").write_text(json.dumps(log, indent=1))      # en son yazılır: json varsa koşu tamdır
    print(f"bitti: {scen}-{cfg} kat {k} doğrulama {v}  en iyi val F1 {max(curve):.3f}  insan AUC {log['person_auc_val'] or 0:.2f}  {log['sec']:.0f} sn", flush=True)


def overfit(cfg, meta, B, n=512, evals=200):
    """Ezber testi: öğrenme yolu doğruysa ağ 512 örneği ezberleyebilmeli (≥ %95). Tahmin dosyası yazmaz.
    Ölçüt, modelin sensörlerinden en az biri son 30 dakikada ölçülmüş örneklerdir (G-15): hiç karesi olmayan örneklerde
    görüntü modelinin elinde yalnız saat vardır, onları ezberlemesi beklenmez. İki grup ayrı yazdırılır."""
    tr = np.sort(np.random.default_rng(TR.SEED).choice(split(meta, "yeni", 0, "H5")[0], n, replace=False))
    torch.manual_seed(TR.SEED); net = Net(**CFG[cfg]).to(DEV); t0 = time.time()
    hist = fit(net, B, meta, tr, 0, evals, n, lambda _: None)
    y, home = meta["y"].to_numpy()[tr], meta["home"].astype(str).to_numpy()[tr]
    hit = (predict(net, B, tr) * TR.home_balance(home, y)[1]).argmax(1) == y
    i, lag = torch.from_numpy(tr).to(DEV)[:, None], torch.arange(net.hist, device=DEV)
    seen = lag <= B["age"][i]
    info = sum((B[m + "_ok"][(i - lag).clamp(min=0)].any(-1) & seen).any(1) for m in net.hub).cpu().numpy() > 0
    acc = float(hit[info].mean())
    t1 = time.time(); predict(net, B, np.flatnonzero(meta["home"].to_numpy() == "H5"))      # yalnız süre ölçümü, skor hesaplanmaz
    print(f"ezber: {cfg}  doğruluk {acc:.3f} (ölçümü olan {info.sum()} örnek)  ölçümsüz {(~info).sum()} örnekte "
          f"{hit[~info].mean() if (~info).any() else float('nan'):.3f}  kayıp {hist[0]:.3f} → {hist[-1]:.3f}  {(t1 - t0) / evals / -(-n // BS):.3f} sn/adım, "
          f"H5 tahmini {time.time() - t1:.1f} sn  {'GEÇTİ' if acc >= .95 else 'KALDI'}", flush=True)
    return acc >= .95


# ---------------------------------------------------------------- seçim ve skor

def chosen(scen, cfg, meta):
    """Kat başına {k: (doğrulama skoru, {iç ev: (va, pv)}, te, pt)}. Durma noktası = iç doğrulama evlerinin ORTALAMA eğrisinin
    tepesi; bütün iç modeller aynı ölçümde durdurulur ve test olasılıkları ortalanır."""
    if cfg == "late":                                                 # eğitimsiz: üç teklinin olasılık ortalaması (ayarsız)
        U = [chosen(scen, m, meta) for m in UNIS]; out = {}
        for k in U[0]:
            V = {v: (U[0][k][1][v][0], np.mean([u[k][1][v][1] for u in U], 0)) for v in U[0][k][1] if all(v in u[k][1] for u in U)}
            out[k] = (np.mean([home_f1(meta, *x) for x in V.values()]), V, U[0][k][2], np.mean([u[k][3] for u in U], 0))
        return out
    out = {}
    for k in dict.fromkeys(k for k, _ in folds(scen)):
        R = {}
        for v in [v for q, v in folds(scen) if q == k]:
            f = RES / "runs" / f"{scen}-{cfg}" / f"k{k}-{v}"
            assert f.with_suffix(".json").exists(), f"eksik koşu: {scen}-{cfg} kat {k} {v}"
            R[v] = (json.loads(f.with_suffix(".json").read_text()), dict(np.load(f.with_suffix(".npz"))))
        good = {v: r for v, r in R.items() if not r[0]["collapsed"]} or R       # çöken koşu ortalamaya girmez (P3 kuralı)
        curve = np.mean([r[0]["val_macro_f1"] for r in good.values()], 0); e = int(curve.argmax())
        out[k] = (curve[e], {v: (r[1]["va"], r[1]["pv"][e].astype("float32")) for v, r in good.items()}, R[v][1]["te"],
                  np.mean([r[1]["pt"][e].astype("float32") for r in good.values()], 0))
    return out


def table(scen, S, meta):
    """Seçilmiş tahminler → stats.py'nin beklediği tablo. Tanıdık evde 'kat' = pencere × ev: skor ev ev ölçülür."""
    te, p = np.concatenate([S[k][2] for k in S]), np.concatenate([S[k][3] for k in S])
    m = meta.iloc[te]; fold = np.concatenate([np.full(len(S[k][2]), k) for k in S])
    if scen == "tanidik":
        fold = fold * 10 + m["home"].astype(str).str[1].astype(int).to_numpy()
    d = pd.DataFrame({"sample_id": m["sample_id"].to_numpy(), "group_id": m["home"].astype(str).to_numpy(), "fold": fold,
                      "y_true": m["y"].to_numpy().astype(int), "y_pred": p.argmax(1)})
    d[E.PCOLS] = p
    return d.sort_values(["fold", "sample_id"]).reset_index(drop=True)


def best(S, cfgs):
    """Her katta doğrulaması en yüksek ayar (katlar arası ortalama kullanılmaz: başka katın test evi seçime sızardı)."""
    pick = {k: max(cfgs, key=lambda c: S[c][k][0]) for k in S[cfgs[0]]}
    return {k: S[c][k] for k, c in pick.items()}, pick


def row(d, hour):
    """Bir modelin özet satırı: 3 sınıf Macro-F1 (kat ort. ± std) ve var/yok ölçüleri (ev ev, sonra ortalama)."""
    from signal_check import auc, auc_hour
    f1 = [E.metrics(g["y_true"].to_numpy(), g[E.PCOLS].to_numpy())["macro_f1"] for _, g in d.groupby("fold")]
    q, o, h = 1 - d["p_class_0"].to_numpy("float64"), d["y_true"].to_numpy() > 0, d["group_id"].to_numpy()
    hit = (d["y_pred"].to_numpy() > 0) == o
    per = [(auc(q[h == g], o[h == g]), auc_hour(q[h == g], o[h == g], hour[h == g]),
            (hit[(h == g) & o].mean() + hit[(h == g) & ~o].mean()) / 2) for g in HOMES]
    return {"macro_f1": np.mean(f1), "sd": np.std(f1, ddof=1), **dict(zip(("var_yok_auc", "saat_ici_auc", "dengeli_dogruluk"), np.mean(per, 0)))}


def score():
    """Seçim → tablo → önceden yazılmış karşılaştırmalar (stats.compare: gün bootstrap'ı ve gün takas testi)."""
    import stats
    warnings.filterwarnings("ignore")
    meta = pd.read_parquet(Path(os.environ.get("PACK_DIR", D.PACK)) / "meta.parquet"); at = meta.set_index("sample_id")["ts"]
    rows, tests = [], []
    for scen in SCENARIOS:
        cfgs = [c for c in CFG if scen == "yeni" or not c.startswith("gated-")] + ["late"]
        S = {c: chosen(scen, c, meta) for c in cfgs}
        S["füzyon"], pf = best(S, FUSIONS); S["tekli"], pu = best(S, UNIS)
        print(f"{scen}: doğrulamayla seçilen füzyon {pf}, tekli {pu}")
        M = {c: table(scen, s, meta) for c, s in S.items()}; val = {c: np.mean([x[0] for x in s.values()]) for c, s in S.items()}
        pairs = [("ana", "füzyon", "saat"), ("ana", "füzyon", "tekli")]
        old = RES.parent / "P3" / "oof" / "late-img+env+aud.csv"
        if scen == "yeni":
            pairs += [("ablation", "gated", c) for c in CFG if c.startswith("gated-")]
            if old.exists():
                M["P3 late"] = pd.read_csv(old).sort_values(["fold", "sample_id"]).reset_index(drop=True); val["P3 late"] = np.nan
                pairs.insert(0, ("ana", "füzyon", "P3 late"))
        ts = pd.Series(at.loc[M["saat"]["sample_id"]].to_numpy()); (RES / "oof").mkdir(parents=True, exist_ok=True)
        for c, d in M.items():
            rows.append({"senaryo": scen, "model": c, "val_macro_f1": val[c], **row(d, ts.dt.hour.to_numpy())})
            if c != "P3 late":
                d.assign(model_id=f"p5-{scen}-{c}").to_csv(RES / "oof" / f"p5-{scen}-{c}.csv", index=False, float_format="%.5f")
        for fam, a, b in pairs:
            tests.append({"senaryo": scen, "aile": fam, "A": a, "B": b, **stats.compare(M[a], M[b], ts)})
    R, T = pd.DataFrame(rows), pd.DataFrame(tests)
    T.insert(T.columns.get_loc("p") + 1, "p_holm", T.groupby(["senaryo", "aile"])["p"].transform(stats.holm))
    R.to_csv(RES / "p5_summary.csv", index=False, float_format="%.4f"); T.to_csv(RES / "p5_stats.csv", index=False, float_format="%.5g")
    f = lambda v: f"{v:.3f}"
    print(R.to_string(index=False, float_format=f))
    print(T[["senaryo", "aile", "A", "B", "f1_A", "f1_B", "delta", "ci_low", "ci_high", "p", "p_holm", "folds_up"]].to_string(index=False, float_format=f))


# ---------------------------------------------------------------- öz-denetim

def fake_pack(dir_, n=400, seed=0):
    """Küçük sahte paket: 6 ev × n dakika (her evin ortasında 2 saatlik kayıt boşluğu). Kural: son 30 dakikada HERHANGİ bir
    hub'da yüksek ses varsa ev dolu; gece (0–6) sessizlik de dolu demektir. Yani doğru cevap
    ses + geçmiş + saat ister. 1 / 2+ ayrımı rastgeledir, öğrenilemez."""
    r, N = np.random.default_rng(seed), 6 * n
    t = np.arange(n) + (np.arange(n) >= n // 2) * 120
    ts = np.concatenate([(pd.Timestamp(f"2020-0{h + 1}-01 0{h}:00") + pd.to_timedelta(t, "min")).to_numpy() for h in range(6)])
    home = np.repeat(HOMES, n)
    meta = pd.DataFrame({"sample_id": [f"{h}_{i:06d}" for i, h in enumerate(home)], "home": home, "ts": ts,
                         "fold": pd.Series(home).map({"H1": 0, "H3": 1, "H4": 2, "H5": 3, "H2": 4, "H6": 4})})
    aud = r.normal(0, .3, (N, 5, 3)).astype("float32"); loud = r.random(N) < .03
    aud[np.flatnonzero(loud), r.integers(0, 5, loud.sum()), 2] += 6
    seen = np.concatenate([pd.Series(loud[a:b]).rolling(L, min_periods=1).max().to_numpy() > 0 for a, b in segments(meta)])
    meta["y"] = np.where(seen | (meta["ts"].dt.hour < 6), 1 + (np.arange(N) % 2), 0)
    ok = r.random((N, 5)) < .7; img = r.integers(0, 255, (N, 5, 32, 32), "uint8") * ok[..., None, None]
    env = r.normal(size=(N, 5, 3)).astype("float32"); env[r.random((N, 5)) < .2] = np.nan
    np.save(dir_ / "img.npy", img); np.save(dir_ / "img_mask.npy", ok); meta.to_parquet(dir_ / "meta.parquet")
    np.savez(dir_ / "p5.npz", aud=aud, env=env, person=np.where(ok, r.random((N, 5)) < .1, -1).astype("int8"))


def check():
    import tempfile
    from pack import FOLD
    tmp = [tempfile.TemporaryDirectory() for _ in range(2)]           # denetim bitince kendiliğinden silinir
    d = Path(tmp[0].name); fake_pack(d)
    meta, B = load(d); N = len(meta)
    # 1) bölmeler: yeni evde evler ayrık; tanıdık evde her evde eğitim < doğrulama < test ve arada ≥ 6 saat (gerçek zaman çizgisi)
    real = pd.read_parquet(D.PACK / "meta.parquet") if (D.PACK / "meta.parquet").exists() else None
    if real is not None:
        assert real.groupby("home", observed=True)["fold"].first().to_dict() == FOLD
        for scen in SCENARIOS:
            seen = []
            for k, v in folds(scen):
                P = split(real, scen, k, v); H = [real["home"].iloc[q].astype(str) for q in P]
                assert all((np.diff(q) > 0).all() for q in P) and not (set(P[0]) & set(P[2]) or set(P[1]) & set(P[2]) or set(P[0]) & set(P[1]))
                if scen == "yeni":
                    assert not (set(H[0]) & set(H[2]) or set(H[0]) & set(H[1]) or set(H[1]) & set(H[2]))
                else:
                    for h in HOMES:
                        a, b, c = (real["ts"].iloc[q[(x == h).to_numpy()]] for q, x in zip(P, H))
                        assert b.min() - a.max() >= pd.Timedelta(hours=6) and c.min() - b.max() >= pd.Timedelta(hours=6), (k, h)
                seen.append((k, P[2]))
            te = np.concatenate([q for k, q in {k: q for k, q in seen}.items()]); assert len(set(te)) == len(te)
            assert len(te) == len(real) if scen == "yeni" else len(te) > .8 * len(real)
    assert len(folds("yeni")) == 24 and len(folds("tanidik")) == 5
    i = torch.tensor([5, 40, 199, 200, 230, 401, 2300], device=DEV)
    for cfg in CFG:
        torch.manual_seed(0); net = Net(**CFG[cfg]).to(DEV); [e.fit(B, torch.arange(N, device=DEV)) for e in net.hub.values()]
        net.eval(); f = lambda b, q=i: net(b, q)[0].detach().cpu().numpy(); o = f(B)
        assert o.shape == (7, 3) and np.isfinite(o).all()
        # 2) gelecek ve başka ev/kayıt sonucu değiştirmez: 230'dan sonrasını ve 200'den öncesini boz (200 = boşluktan sonraki ilk dakika)
        C = {k: v.clone() for k, v in B.items()}
        for k in ("img", "bg", "aud", "env"):
            C[k][231:] = 7; C[k][:200] = 9
        assert np.allclose(f(C, i[3:5]), o[3:5], atol=1e-4), cfg
        # 3) hub sırası sonucu değiştirmez
        p = torch.tensor([3, 0, 4, 1, 2], device=DEV); C = {k: v[:, p] if k in ("img", "bg", "img_ok", "prev_ok", "aud", "aud_ok", "env", "env_ok", "person") else v for k, v in B.items()}
        assert np.allclose(f(C), o, atol=1e-4), cfg
        # 4) ölçümü olmayan yuvadaki değer sonucu değiştirmez; sensör kullanan model sensörden etkilenir
        C = {k: v.clone() for k, v in B.items()}; C["bg"][~B["img_ok"]] = 99; C["aud"][~B["aud_ok"]] = 99
        assert np.allclose(f(C), o, atol=1e-4), cfg
        assert not np.allclose(f({**B, "ctx": -B["ctx"]}), o, atol=1e-4) == CFG[cfg].get("hour", True), cfg
        # 5) toplu hesap (ortak dakikalar bir kez) = tek tek hesap. Tam duyarlıkla: GPU'nun bfloat16 yuvarlaması karışmasın (G-48)
        q = torch.arange(190, 260, device=DEV)
        assert np.allclose(f(B, q), np.concatenate([f(B, x[None]) for x in q]), atol=1e-4), cfg
    # 6) öğrenme yolu, asıl sorunun küçüğü: 3 sahte evde öğren, görülmemiş evde sına. Kural ses + geçmiş + saat ister; yalnız saat yetmez
    d = Path(tmp[1].name); fake_pack(d, 1600)
    meta, B = load(d); y, acc = meta["y"].to_numpy() > 0, {}
    tr, _, te = split(meta, "yeni", 4, "H1"); te = te[meta["home"].iloc[te] == "H6"]
    for cfg in ("aud", "saat"):
        torch.manual_seed(0); net = Net(**CFG[cfg]).to(DEV); fit(net, B, meta, tr, 0, 12, 2048, lambda _: None)
        acc[cfg] = ((predict(net, B, te).argmax(1) > 0) == y[te]).mean()
    print(f"sahte veri, görülmemiş evde var/yok doğruluğu: ses + saat {acc['aud']:.2f}, yalnız saat {acc['saat']:.2f}")
    assert acc["aud"] > .95 and acc["aud"] > acc["saat"] + .1
    print("p5 check ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "check":
        check()
    elif cmd == "score":
        score()
    else:
        assert RES.name == "P5", "RESULTS_DIR 'P5' ile bitmeli: başka sonuçların üstüne yazılmasın"
        meta, B = load(os.environ.get("PACK_DIR", D.PACK))
        if cmd == "overfit":
            sys.exit(0 if all([overfit(c, meta, B) for c in sys.argv[2:]]) else 1)
        assert cmd == "run" and sys.argv[2] in SCENARIOS
        for cfg in sys.argv[3:]:
            for k, v in folds(sys.argv[2]):
                run(sys.argv[2], cfg, k, v, meta, B)
