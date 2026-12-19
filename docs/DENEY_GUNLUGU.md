# Deney günlüğü (final aşaması)

Her karar, değişiklik, denenen değer ve sonucu buraya **tarih sırasıyla** yazılır. Hiçbir satır silinmez. Bir karar
değişirse eski satır kalır, yeni satır neden değiştiğini söyler. Raporun yöntem, deney düzeni ve sınırlılık bölümleri
ile "neleri denedik" eki bu dosyadan yazılır. Sayıların kaynağı satırda belirtilir (dosya veya commit).

Veri sorunları ayrıca `docs/VERI_SORUNLARI.md`'de. Sonuç dosyaları her protokol sürümünde ayrı klasöre yazılır
(aşağıda "Protokol sürümleri"); eski sürümün sonucu silinmez.

## Protokol sürümleri

| Sürüm | Tarih | Dış kat | İç doğrulama | Ölçekleme | Durum |
|---|---|---|---|---|---|
| P1 | 2026-12-19 | 5 ev grubu {H1}{H3}{H4}{H5}{H2+H6} | her eğitim evinin son %20'si, 6 sa boşluk | eğitim evlerinden, kırpma yok → ±10 kırpma | **bırakıldı** (bkz. G-07) |
| P2 | 2026-12-19 | aynı | ayrı ev: H5 (kat 3'te H4) | eğitim evlerinden, ±10 kırpma | geçerli |

## Günlük

| No | Tarih | Ne | Neden / kanıt | Sonuç / karar |
|---|---|---|---|---|
| G-01 | 2026-12-19 | Modaliteler: A = görüntü, B = ortam zaman serisi, C = ses (ek deney) | Görüntünün çöktüğü yer karanlık (pencerelerin %30,9'u yalnız karanlık kare, fig07); gece ortam (CO2/nem) birikir, ses susar → B en tamamlayıcı aday | sahip onayı |
| G-02 | 2026-12-19 | Dış kat: 5 ev grubu, H2+H6 birlikte | Yönerge 5 dış kat + grup bölmesi ister; 6 evden 5 grup. Tek kişilik iki ev birleşince 2+'sız test katı 2 → 1 | sahip onayı; {H2+H6} testinde 2+ yalnız 91 örnek (%0,2) → o katın macro-F1'i ≥%1 payı olan sınıflarla |
| G-03 | 2026-12-19 | Örnekleme: dakikada 1 pencere (stride 6) → 218.655 örnek | Komşu pencerelerin etiketi %99,95 aynı (fig03); bilgi kaybı az, hesap 6 kat azalır | `src/pack.py`; kat × sınıf tablosu pack öz-testinde |
| G-04 | 2026-12-19 | Görüntü: pencere başına tek kare (orta kare); 3 kare yalnız ek deney A6 | Etiket 10 sn'lik; 32×32 sahne 10 sn'de az değişir; 10 kare = video modalitesi (başka model ailesi) | sahip onayı |
| G-05 | 2026-12-19 | Ölçekleme yalnız eğitim evlerinden (vizede her hub kendi verisiyle, test dahil) | Final yönergesi: scaling yalnız eğitim tarafında fit | `src/data.py fit_norm`; vize yöntemi ek deney R2 olarak kalır |
| G-06 | 2026-12-19 | z-skoru ±10'a kırpıldı | Eğitimde neredeyse sabit kanal test evinde oynayınca z yüz binlere çıktı → float16 taşması → NaN kayıp (Mac duman testi, env_tcn). Etki: test değerlerinin %0,04–1,31'i; en kötü {H3} 5. yuva ışığı %30,4 | `docs/VERI_SORUNLARI.md` satırı |
| G-07 | 2026-12-19 | İç doğrulama P1 → P2 (ayrı ev) | P1'de aynı evden doğrulama ev tanımayı ölçtü: env_tcn kat 0 doğrulama F1 0,662 / test 0,385 (lr 3e-4) ve 0,649 / 0,290 (lr 1e-3); LR görüntü kat 0 doğrulama 0,524 / test 0,180. P2 ile env_tcn kat 0 lr 3e-4: doğrulama 0,476 / test 0,323 | P2 geçerli. P1 koşuları durduruldu; sayıları burada, referans özetleri commit `8921aee` `results/metrics_summary.csv` |
| G-08 | 2026-12-19 | Referans modeller (P1) | majority 0,120 · LR saat 0,399 · LR ses 0,392 · LR ortam 0,333 · LR görüntü+ortam 0,239 · LR görüntü 0,175 (pooled Macro-F1). LR görüntü ROC-AUC 0,36 < 0,5: eve özgü ipucu test evinde ters işliyor | Saat kısayolu en güçlü referans → derin modellerin geçmesi gereken çıta. P2 ile yeniden koşulacak |
| G-09 | 2026-12-19 | Mac'te yerel eğitim denemeleri durduruldu | Görüntülü füzyon Mac'in GPU belleğini aştı (MPS 8,96 GB / 9,07 GB sınır), takas 3,5 GB; makine aşırı yavaşladı, uygulama kapandı | Kural: Mac'te model eğitimi/çıkarımı yok. Mac yalnız kod, git, küçük kontroller. Bütün hesap Colab'da |
| G-10 | 2026-12-19 | Colab GPU seçimi: L4 | T4 bfloat16 karışık hassasiyeti desteklemiyor (kodumuz bf16); A100 ~3 kat kota harcıyor, küçük modellerimizde hız kazancı bunu karşılamıyor | L4 (24 GB) + iki paralel kuyruk; GPU kullanımı %100 ölçüldü |
| G-11 | 2026-12-19 | Ezber ve görsel kontrol yapılmadan tam koşu başlatılmıştı → durduruldu | Sahip uyarısı: doğruluk kanıtlanmadan hesap harcanmamalı | Tam koşudan önce doğrulama aşaması (V1–V4, aşağıda) |
| G-12 | 2026-12-19 | Bütün ana deneyler aynı GPU türünde: L4 | Sahip sordu: A100 doğruluğu artırır mı? Hayır — aynı kod/ayar/seed ile kart türü yalnız hızı değiştirir (bf16 yuvarlama farkı seed farkından küçük). Aynı kart = karşılaştırılabilir koşul (R§3.2); A100 ~3 kat kota, bizim modellerde ~2 kat hız | sahip onayı: L4. Artan kota → daha geniş HP araması / seed tekrarı |
| G-13 | 2026-12-19 | V1 geçti: paket ↔ ham dosya birebir | 6 evin örnek saatinde 360 pencere: 360/360 etiket, 1.533/1.533 kare (piksel eşit), 1.378/1.378 ses (log1p, float16 toleransı) | `src/verify.py`; şekil `reports/figures/final/v1_samples.png`. Gözlem: H5 1. hub ortamı yok (bilinen, %21,9), gaz sensörleri tabanda düz (bilinen), karanlık pencerede mozaik tamamen siyah |
| G-14 | 2026-12-19 | Run kaydına eklenenler: kodlayıcı ön eğitim kaynağı, dondurulmuş mu, gömme boyutu, girdi biçimi, pooling, doğrulama evi | R§3.2 listesindeki eksikler | `src/train.py` log alanı `encoders` |
| G-15 | 2026-12-19 | V2 ilk ölçüt hatalıydı: görüntü modelleri %82,0 (ResNet-50) / %82,6 (ViT-S) "kaldı" | 512 örneğin 138'inde (%27) hiç kare yok → girdi birebir aynı, etiketler farklı (49/48/41); ezberlenebilir tavan tam 0,826. Model hatası değil, test ölçütü hatası. Kat 0 eğitiminin %27,6'sı karesiz | Ölçüt: modalitesi ölçülmüş örneklerde ≥%95 (`train.py --overfit`). Görüntü V2 yeniden koşuldu. Bulgu raporda: görüntü-yalnız modelin karanlıkta bilgi tavanı → füzyon gerekçesi |
| G-16 | 2026-12-19 | Referans LR yakınsamıyordu (sklearn uyarısı, max_iter 300) | Yakınsamamış referans haksız derecede zayıf olur | max_iter 2000; referanslar yeniden koşulacak |
| G-17 | 2026-12-19 | V2 ikinci sorun: sıfırdan eğitilen modeller ezberleyemedi | İlk bütçe 40 epoch × 512/256 = 80 adım (lr 3e-4). Sonuç (bilgili örnek doğruluğu): env TCN 0,783 · PatchTST 0,811 · TST 0,756; ses TCN 0,605 · PatchTST 0,787 · TST 0,630; early 0,643. Ön eğitimli görüntü modelleri aynı bütçede 0,992 / 1,000 | Ezber bütçesi bütün modellerde batch 64 × 150 epoch = 1.200 adım; V2 bütün modeller için yeniden |
| G-18 | 2026-12-19 | V2 yeniden (1.200 adım, hp0) | Bilgili örnek doğruluğu: ResNet-50 / ViT-S / Swin-T 1,000 · env PatchTST 1,000, TST 0,982, TCN 0,939 · ses PatchTST 1,000, TST 1,000 (tümü 0,996), TCN 0,769 · early 0,896. Kalan üçü (TCN ×2, early) hp1 (lr 1e-3) ile ayrıca deneniyor: LR mi, model mi? | `results/P2/verify/overfit_*.json`, log `verify_v2b.log` |
| G-19 | 2026-12-19 | hp1 (lr 1e-3) ezber: env TCN 0,984 ✓, early 0,957 ✓, ses TCN 0,901 ✗ | İlk ikisi LR'ye duyarlı (düşük LR'de yavaş öğreniyor) → HP aralığı yerinde. Ses TCN'de tasarım kusuru: sabit 6 seviye = 127 adım alıcı alan; ses penceresi 800 adım (10 sn'nin ~1,6 sn'si) | TCN seviye sayısı pencereye göre: ortam 7 seviye (255 adım ≥ 180), ses 9 seviye (1023 ≥ 800). TCN'ler yeniden ezber testinden geçecek |
| G-20 | 2026-12-19 | TCN düzeltmesi sonrası ezber | env TCN hp0 0,955 / hp1 0,984 · ses TCN hp0 0,789 / hp1 0,986 · intermediate 0,982. **V2 sonucu:** her model, HP ızgarasındaki iki ayardan en az birinde bilgili örneklerin ≥%95'ini ezberledi → veri→model→kayıp→güncelleme yolu doğru. Ses TCN düşük LR'de yavaş: LR seçiminin doğrulamada yapılması bu yüzden gerekli | V2 geçti; concat 0,984 · gated 0,982 · gated_fixed 0,982 |
| G-21 | 2026-12-19 | Eski (max_iter 300) referans koşusu durduruldu | Yakınsamamış LR ile sonuç üretiyordu (G-16); düzeltilmiş koşu otomatik başladı | log `baselines_v2.log` |
| G-22 | 2026-12-19 | V3 (kat 0, hp0, tam koşu) doğrulama Macro-F1 (doğrulama evi H5) | env TCN 0,463 · env TST 0,402 · env PatchTST 0,363 · ses TCN 0,339 · ses PatchTST 0,353 · ses TST 0,342 · görüntü ResNet-50 0,266, ViT-S 0,306, Swin-T 0,298. Görüntü modelleri 1–2 epoch'ta doğrulamada zirve yapıp eğitim evlerini ezberliyor (doğrulama kaybı 2,7–3,4'e çıkıyor) | Test skorlarına karar için bakılmadı. Ana zorluk: evler arası genelleme. V4'te görüntü için düzenlileştirme seçenekleri sunulacak |
| G-23 | 2026-12-19 | Referans yeniden koşusu (max_iter 2000) ikinci kez durduruldu | Colab CPU'sunu GPU işleriyle paylaşınca kat başına ~15–20 dk sürüyordu ve runtime kapanışında yarıda kalacaktı | Referanslar GPU'suz (CPU) Colab runtime'ında ayrı koşulacak (kota ~0,07 CU/sa) |
| G-24 | 2026-12-19 | V3 süre/kaynak ölçümü (kat 0, hp0; GPU aynı anda 2–3 işle paylaşıldı → üst sınır) | Eğitim süresi / çalışan epoch / eğitilebilir parametre: ResNet-50 33 dk / 6 / 23,5 M · ViT-S 26 dk / 8 / 21,7 M · Swin-T 15 dk / 4 / 27,5 M · env TCN 1 dk / 7 / 85 k · env PatchTST 10 dk / 4 / 1,42 M · env TST 5 dk / 10 / 625 k · ses TCN 4 dk / 7 / 102 k · ses PatchTST 5 dk / 8 / 767 k · ses TST 2 dk / 5 / 622 k. Veri hazırlığı kat başına ~40–65 sn. Çıkarım 0,05–2,7 ms/örnek | Tam ızgara tahmini (9 tek modalite × 5 kat × 2 HP + 4 füzyon + ablasyonlar) ≈ 80–110 CU (L4), birkaç oturuma bölünür. Bu oturum: L4 ~2,3 sa |
| G-25 | 2026-12-19 | V4 onaylandı (sahip): doğrulama evi P2 (H5; H5 test iken H4) · LR görüntü {1e-4, 3e-4}, zaman serisi {3e-4, 1e-3} · epoch başına 60 bin örnek, en fazla 15 epoch, sabır 3 · görüntü augmentation önce kat 0'da denenir · tam ızgara ~80–110 CU · referanslar CPU runtime'ında | Görüntü modelleri evler arası genellemede zayıf (G-22). Augmentation: hub başına kontrast ×U(0,6; 1,4), parlaklık ±0,5 z, %20 kare gizleme; yalnız eğitimde, eksik kare 0 kalır (`train.py augment_img`, öz-denetim `train.py aug-check`). **Karar kuralı koşudan önce yazıldı:** kat 0 hp0, yalnız doğrulama Macro-F1; 3 modelin ortalaması ≥ 0,01 artar ve en az 2 modelde düşmezse kalır, yoksa çıkar. Karşılaştırma V3 koşularıyla (aynı kat, HP, seed) | Not defteri Aşama A: augmentation karşılaştırması + zaman serisi tam ızgarası paralel; Aşama B: görüntü tam ızgarası karardan sonra |

## Tam koşudan önce doğrulama aşaması (açık)

| No | Kontrol | Geçme ölçütü | Durum |
|---|---|---|---|
| V1 | 6 örnek pencere: mozaik görüntü + 30 dk ortam eğrisi + ses + etiket, ham örneklerle (data/samples) karşılaştırma | aynı zaman, aynı sahne, etiketle tutarlı | **geçti** (G-13) |
| V2 | Ezber testi: 13 model × 512 örnek | bilgili örneklerde ≥ %95, HP ızgarasındaki en az bir ayarda | **geçti** (G-15…G-20) |
| V3 | Süre/kota ölçümü: her aileden bir kat tam koşu | gerçek dakika ve CU → bütçe tablosu | **tamam** (G-22, G-24) |
| V4 | Ayar tablosu sahibe sunulur: doğrulama evi, LR'ler, epoch bütçesi, sabır | sahip onayı | **onaylandı** (G-25) |
