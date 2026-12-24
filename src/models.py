"""Final modelleri: 3 görüntü kodlayıcısı, 3 zaman serisi kodlayıcısı, 4 füzyon (+ ablasyon varyantları).

Her kodlayıcı (encoder) aynı arayüzü verir:  forward(x) → (emb [B, D], tokens [B, T, Dt])
    emb    : tek vektör özet (pooling sonrası) — tek modalite başlığı, concat ve gated füzyon bunu kullanır
    tokens : çoklu parça temsili (patch/zaman dilimi) — cross-attention füzyonu bunu kullanır (yönerge R§4.1)

Kodlayıcılar (yönerge R§3 tablosu):
    Görüntü (A): resnet50 (CNN), vit_small (Transformer 1), swin_tiny (Transformer 2) — timm, ImageNet ön eğitimli.
        Girdi: 5 hub karesi 3×3 mozaikte (96×96, boş yuva 0) → 224 px, gri → 3 kanal. Mozaik sayesinde üç model de
        tek bir görüntü görür ve aynı girdiyle adil karşılaştırılır.
    Zaman serisi (B ortam, C ses): tcn (Transformer dışı), patchtst (Transformer 1), tst (Transformer 2).
        Girdi: [B, L, C] değer + aynı boyutta maske kanalları (model eksik ölçümü 0'dan ayırt eder).

Füzyonlar (R§4):
    early        düşük seviye elle özellikler (data.features) birleştirilir → ortak MLP
    intermediate iki kodlayıcının token'ları iki yönlü cross-attention ile etkileşir → ortak başlık
    concat       (A2 ablasyonu) cross-attention yerine son vektörleri yan yana koy
    gated        g = sigmoid(W[hA; hB] + b), z = g⊙hA + (1−g)⊙hB  (fixed_gate=True → g = 0,5: A3 ablasyonu)
    late         eğitim yok: p = α·pA + (1−α)·pB, α doğrulamada seçilir (src/late.py)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import ENV_C, HISTORY as HIST, P4  # noqa: E402  (hangi girdi biçimi: src/data.py PROTO listesi)

N_CLASSES = 3


# ---------------------------------------------------------------- görüntü

def mosaic(img, size=224):
    """[B, 5, 32, 32] → [B, 3, size, size]. 3×3 ızgara: yuva k → satır k//3, sütun k%3; son 4 hücre boş."""
    if img.dim() == 5:   # G-39: [B, 3, 5, 32, 32] şimdiki kare / 30 dk ortalama / hareket → üç renk kanalı yerine
        return torch.cat([mosaic(img[:, c], size)[:, :1] for c in range(3)], 1)
    B = img.shape[0]
    grid = img.new_zeros(B, 9, 32, 32)
    grid[:, :5] = img
    grid = grid.view(B, 3, 3, 32, 32).permute(0, 1, 3, 2, 4).reshape(B, 1, 96, 96)
    grid = F.interpolate(grid, size=(size, size), mode="bilinear", align_corners=False)
    return grid.expand(-1, 3, -1, -1)


class ImageEncoder(nn.Module):
    NAMES = {"resnet50": "resnet50.a1_in1k",
             "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",
             "swin_tiny": "swin_tiny_patch4_window7_224.ms_in1k"}

    def __init__(self, name, pretrained=True, freeze=False):
        super().__init__()
        import timm
        self.net = timm.create_model(self.NAMES[name], pretrained=pretrained, num_classes=0)
        self.pretrained_name = f"timm:{self.NAMES[name]}" if pretrained else "none"
        self.dim = self.net.num_features
        if freeze:  # A4 ablasyonu: dondurulmuş kodlayıcı, yalnız başlık eğitilir
            for p in self.net.parameters():
                p.requires_grad = False

    def forward(self, img, mask=None):
        f = self.net.forward_features(mosaic(img))           # CNN: [B,C,H,W]; ViT: [B,T,C]; Swin: [B,H,W,C]
        if f.dim() == 4 and f.shape[1] == self.dim:            # CNN
            tokens = f.flatten(2).transpose(1, 2)
        else:
            tokens = f.flatten(1, -2)
        return self.net.forward_head(f, pre_logits=True), tokens


# ---------------------------------------------------------------- zaman serisi

class TCN(nn.Module):
    """Temporal Convolutional Network: genişleyen (dilated) nedensel 1B evrişimler. Transformer dışı DL modeli.
    Her seviyede alıcı alan 2 katına çıkar: çekirdek 3 ile alıcı alan = 2^(seviye+1) − 1 adım.
    Seviye sayısı pencerenin tamamını görecek kadar seçilir (ts_encoder): ortam 180 adım → 7 seviye (255),
    ses 800 adım → 9 seviye (1023). İlk sürümde sabit 6 seviye (127 adım) vardı; ses TCN ezber testinde 10 sn'nin
    yalnız ~1,6 sn'sini birlikte görebildiği için kaldı (G-19)."""

    def __init__(self, c_in, d=64, levels=6, k=3, drop=0.1):
        super().__init__()
        layers, c = [], c_in
        for i in range(levels):
            layers += [nn.ConstantPad1d(((k - 1) * 2 ** i, 0), 0), nn.Conv1d(c, d, k, dilation=2 ** i),
                       nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(drop)]
            c = d
        self.net, self.dim = nn.Sequential(*layers), d

    def forward(self, x):                      # x [B, L, C]
        h = self.net(x.transpose(1, 2)).transpose(1, 2)   # [B, L, d]
        return h.mean(1), h


class PatchTST(nn.Module):
    """PatchTST (Nie et al., 2023): seri P uzunluklu parçalara bölünür, her parça bir token. Kanal bağımsız:
    her kanal aynı Transformer'dan ayrı geçer; sonunda kanallar birleştirilir."""

    def __init__(self, c_in, L, patch=12, d=128, depth=3, heads=4, drop=0.1):
        super().__init__()
        self.patch, self.n = patch, L // patch
        self.proj = nn.Linear(patch, d)
        self.pos = nn.Parameter(torch.zeros(1, self.n, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, depth, enable_nested_tensor=False)
        self.mix = nn.Linear(c_in * d, d)
        self.dim = d

    def forward(self, x):                      # x [B, L, C]
        B, L, C = x.shape
        p = x[:, -self.n * self.patch:].transpose(1, 2).reshape(B * C, self.n, self.patch)
        h = self.enc(self.proj(p) + self.pos).view(B, C, self.n, -1)        # [B, C, N, d]
        emb = self.mix(h.mean(2).flatten(1))
        return emb, h.mean(1)                  # token = zaman parçası (kanallar ortalanmış) [B, N, d]


class TST(nn.Module):
    """Time Series Transformer (Zerveas et al., 2021): her zaman adımı (bütün kanallarıyla) bir token.
    Uzun seride (ses, 800 adım) önce 4'lü ortalama havuzlama: 200 token (dikkat maliyeti L² ile büyür)."""

    def __init__(self, c_in, L, d=128, depth=3, heads=4, drop=0.1, pool=1):
        super().__init__()
        self.pool = pool
        self.proj = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, L // pool, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc, self.dim = nn.TransformerEncoder(enc, depth, enable_nested_tensor=False), d

    def forward(self, x):
        if self.pool > 1:
            x = F.avg_pool1d(x.transpose(1, 2), self.pool).transpose(1, 2)
        h = self.enc(self.proj(x) + self.pos)
        return h.mean(1), h


def ts_encoder(name, c_in, L):
    pool = 4 if L > 400 else 1
    levels = math.ceil(math.log2((L + 1) / 2))   # alıcı alan 2^(levels+1) − 1 ≥ L
    return {"tcn": lambda: TCN(c_in, levels=levels),
            "patchtst": lambda: PatchTST(c_in, L, patch=5 if L < 60 else 12 if L < 400 else 40),
            "tst": lambda: TST(c_in, L, pool=pool)}[name]()


# ---------------------------------------------------------------- girdi hazırlığı

def ts_input(batch, mod):
    """Zaman serisi kodlayıcısının girdisi: değer ⊕ maske.  env [B,180,25]+[B,180,25] → [B,180,50];
    ses [B,5,800] → [B,800,5] (+ hub maskesi her adıma yayılır) → [B,800,10]."""
    if mod == "env":
        return torch.cat([batch["env"], batch["env_mask"].float()], -1)
    if HIST:   # [B, 30, 15] dakikalık özet + [B, 30, 5] maske → [B, 30, 20]
        return torch.cat([batch["aud"], batch["aud_mask"].float()], -1)
    a = batch["aud"].transpose(1, 2)
    m = batch["aud_mask"].float()[:, None, :].expand_as(a)
    return torch.cat([a, m], -1)


TS_SHAPE = {"env": (180, 2 * ENV_C), "aud": (30, 20) if HIST else (800, 10)}


class Encoder(nn.Module):
    """Modalite + mimari adından kodlayıcı: ('img','vit_small'), ('env','tcn'), ('aud','tst') …"""

    def __init__(self, mod, arch, freeze=False):
        super().__init__()
        self.mod = mod
        if mod == "img":
            self.enc = ImageEncoder(arch, freeze=freeze)
        else:
            L, C = TS_SHAPE[mod]
            self.enc = ts_encoder(arch, C, L)
        self.dim = self.enc.dim

    def forward(self, batch):
        if self.mod == "img":
            return self.enc(batch["img"])
        return self.enc(ts_input(batch, self.mod))


# ---------------------------------------------------------------- modeller

class HourHead(nn.Module):
    """P4 sınıflandırıcı başlığı: gömme ⊕ saat gömmesi → 3 sınıf. Saat (sin, cos) önce 64'lük küçük bir katmandan geçer.
    Neden doğrudan (sin, cos) → 3 değil: (1) iki sayı tek tepeli bir gün eğrisi çizebilir, sabah+akşam deseni çizemez;
    (2) iki ağırlık küçük LR ile (1e-4) birkaç bin adımda yeterince büyüyemez, saat fiilen kullanılmazdı (p4-check ölçer).
    Saat düşürülmez (modality dropout ve eksik modalite testleri yalnız sensörlere uygulanır)."""

    def __init__(self, d, h=64):
        super().__init__()
        self.hour, self.drop, self.out = nn.Sequential(nn.Linear(2, h), nn.GELU()), nn.Dropout(0.2), nn.Linear(d + h, N_CLASSES)

    def forward(self, z, batch):
        return self.out(torch.cat([self.drop(z), self.hour(batch["hour"])], -1))


class PlainHead(nn.Sequential):
    """Saatsiz başlık (P2/P3): Dropout + doğrusal katman."""

    def __init__(self, d):
        super().__init__(nn.Dropout(0.2), nn.Linear(d, N_CLASSES))

    def forward(self, z, batch):
        return super().forward(z)


Head = HourHead if P4 else PlainHead


class Unimodal(nn.Module):
    def __init__(self, mod, arch, freeze=False):
        super().__init__()
        self.enc = Encoder(mod, arch, freeze)
        self.head = Head(self.enc.dim)

    def forward(self, batch):
        return self.head(self.enc(batch)[0], batch), {}


FEAT_DIM = {"img": 115 if HIST else 95, "env": 4 * ENV_C, "aud": 50 if HIST else 20}   # data.features çıktısı


class EarlyFusion(nn.Module):
    """Düşük seviye özellikler (görüntü 95 + ortam 100 + ses 20) birleştirilip tek ortak ağa girer (R§4 early).
    drop: [B, N] bool → o modalitenin özellik dilimi 0'lanır (modality dropout ve dayanıklılık testi)."""

    def __init__(self, mods, d=256):
        super().__init__()
        self.mods = list(mods)
        self.net = nn.Sequential(nn.Linear(sum(FEAT_DIM[m] for m in mods) + 2 * P4, d), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(d, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, N_CLASSES))

    def forward(self, batch, drop=None):
        x = batch["feat"]
        if drop is not None:
            keep = torch.cat([(~drop[:, i:i + 1]).float().expand(-1, FEAT_DIM[m]) for i, m in enumerate(self.mods)], 1)
            x = x * keep
        if P4:   # saat modalite değildir, düşürülmez
            x = torch.cat([x, batch["hour"]], 1)
        return self.net(x), {}


class Fusion(nn.Module):
    """N kodlayıcı (2 ya da 3 modalite) + birleşim. kind ∈ intermediate | concat | gated ; fixed_gate → eşit ağırlık (A3).
    encs: [("img", "vit_small"), ("env", "tcn"), ("aud", "patchtst")] gibi.
    - concat (representation-level / intermediate concatenation, R§4.1): gömmeler yan yana → başlık.
    - intermediate (cross-attention): her modalitenin token'ları öteki modalitelerin token'larına bakar.
    - gated: w = softmax_m(W[h1;…;hN] + b), z = Σ w_m ⊙ h_m. İki modalitede softmax = sigmoid(farklar), yani
      yönergedeki g = sigmoid(W[hA;hB]+b), z = g⊙hA + (1−g)⊙hB'nin aynısı; N modaliteye doğal genelleme.
      Eksik (düşürülmüş) modalitenin ağırlığı 0'a zorlanır; ağırlık kalan modalitelere dağılır."""

    def __init__(self, encs, kind, d=256, heads=4, fixed_gate=False):
        super().__init__()
        self.encs = nn.ModuleList([Encoder(*e) for e in encs])
        self.mods = [e[0] for e in encs]
        self.kind, self.fixed_gate, N = kind, fixed_gate, len(encs)
        self.proj = nn.ModuleList([nn.Linear(e.dim, d) for e in self.encs])
        if kind == "intermediate":
            self.att = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.1) for _ in encs])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in encs])
            d_out = N * d
        elif kind == "concat":
            d_out = N * d
        else:
            self.gate = nn.Linear(N * d, N * d)
            d_out = d
        self.head = Head(d_out)

    def forward(self, batch, drop=None, outs=None):
        """drop: [B, N] bool — eğitimde modality dropout ya da dayanıklılık testinde düşürülen modalite (True = yok).
        outs: hazır kodlayıcı çıktıları. Düşürme kodlayıcıdan sonra uygulandığı için dayanıklılık testinde (R1) pahalı
        kodlayıcılar bir kez çalışır, yalnız birleşim katmanı her düşürme durumu için yinelenir."""
        outs = [e(batch) for e in self.encs] if outs is None else outs
        B, N = outs[0][0].shape[0], len(outs)
        keep = torch.ones(B, N, device=outs[0][0].device) if drop is None else (~drop).float()
        h = torch.stack([p(e) for p, (e, _) in zip(self.proj, outs)], 1) * keep[..., None]      # [B, N, d]
        info = {}
        if self.kind == "intermediate":
            q = [p(t) * keep[:, i, None, None] for i, (p, (_, t)) in enumerate(zip(self.proj, outs))]
            z = []
            for i in range(N):
                kv = torch.cat([q[j] for j in range(N) if j != i], 1)                         # öteki modaliteler
                z.append(self.norm[i](q[i] + self.att[i](q[i], kv, kv, need_weights=False)[0]).mean(1))
            z = torch.cat(z, -1)
        elif self.kind == "concat":
            z = h.flatten(1)
        else:
            if self.fixed_gate:
                logit = torch.zeros_like(h)
            else:
                logit = self.gate(h.flatten(1)).view_as(h)
            logit = logit.masked_fill(keep[..., None] == 0, float("-inf"))
            w = torch.softmax(logit.float(), 1).to(h.dtype)                                    # [B, N, d]
            z = (w * h).sum(1)
            info["gate"] = w.mean(2)           # örnek başına modalite ağırlığı [B, N] (rapor: dağılım, ≥5 örnek)
        return self.head(z, batch), info


def n_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    # öz-test (CPU, ön eğitimsiz zaman serisi modelleri): şekiller ve maske/dropout yolu
    B = 4
    batch = {"img": torch.randn(B, 5, 32, 32), "hour": torch.randn(B, 2), "env": torch.randn(B, 180, ENV_C), "env_mask": torch.ones(B, 180, ENV_C, dtype=torch.bool),
             "aud": torch.randn(B, 5, 800), "aud_mask": torch.ones(B, 5, dtype=torch.bool)}
    if HIST:
        batch |= {"img": torch.randn(B, 3, 5, 32, 32), "aud": torch.randn(B, 30, 15), "aud_mask": torch.ones(B, 30, 5, dtype=torch.bool)}
        z = mosaic(batch["img"])
        assert torch.equal(z[:, 2:], mosaic(batch["img"][:, 2])[:, :1]), "3. kanal hareket haritası olmalı"
    assert mosaic(batch["img"]).shape == (B, 3, 224, 224)
    for mod in ["env", "aud"]:
        for arch in ["tcn", "patchtst", "tst"]:
            out, _ = Unimodal(mod, arch)(batch)
            assert out.shape == (B, 3), (mod, arch)
            e, t = Encoder(mod, arch)(batch)
            assert t.dim() == 3 and e.shape[0] == B
    encs = [("env", "tcn"), ("aud", "patchtst"), ("env", "tst")]       # 3 kodlayıcı (görüntüsüz, CPU'da hızlı)
    for kind in ["intermediate", "concat", "gated"]:
        for n in (2, 3):
            out, info = Fusion(encs[:n], kind)(batch, drop=torch.tensor([[True] + [False] * (n - 1)] * B))
            assert out.shape == (B, 3) and torch.isfinite(out).all(), (kind, n)
    g = Fusion(encs, "gated", fixed_gate=True)(batch)[1]["gate"]
    assert torch.allclose(g, torch.full((B, 3), 1 / 3))
    g = Fusion(encs, "gated")(batch, drop=torch.tensor([[True, False, False]] * B))[1]["gate"]
    assert (g[:, 0] == 0).all() and torch.allclose(g.sum(1), torch.ones(B)), "düşen modalitenin ağırlığı 0, toplam 1"
    ef = EarlyFusion(["img", "env", "aud"])
    out, _ = ef({"hour": batch["hour"], "feat": torch.randn(B, sum(FEAT_DIM.values()))}, drop=torch.tensor([[False, True, False]] * B))
    assert out.shape == (B, 3)
    print("ok")
