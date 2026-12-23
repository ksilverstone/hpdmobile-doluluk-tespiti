---
konu: Öğrenme hızı, eğitim süresi ve model seçimi için kaynaklı aralıklar
tarih: 2026-12-22
tazelik: kalıcı (yöntem kaynakları)
ilgili_kod: src/train.py (HP, EPOCH_SAMPLES, MAX_EPOCHS, PATIENCE)
kaynaklar:
  - https://arxiv.org/html/2007.01434 (DomainBed, Gulrajani & Lopez-Paz)
  - https://github.com/facebookresearch/DomainBed/blob/HEAD/domainbed/hparams_registry.py
  - https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/number-of-steps
  - https://github.com/google-research/tuning_playbook
  - https://arxiv.org/abs/1803.09820 (Smith, LR range test)
  - https://openaccess.thecvf.com/content/ICCV2021/supplemental/Liu_Swin_Transformer_Hierarchical_ICCV_2021_supplemental.pdf
  - https://github.com/gzerveas/mvts_transformer · https://github.com/yuqinie98/PatchTST
---
# Eğitim ayarları: kaynaklar ne diyor, biz ne yaptık

| Konu | Kaynak | P2'de bizim değer | Değerlendirme |
|---|---|---|---|
| Ön eğitimli görüntü LR | DomainBed (hiç görülmemiş alana genelleme, ResNet-50, Adam): varsayılan 5e-5, arama 1e-5 … 3,2e-4. Swin ince ayarı: 1e-5 | {1e-4, 3e-4} | **Aralığın yalnız üst ucu denenmiş**; 1e-5 … 5e-5 hiç denenmedi |
| Zaman serisi LR | TST resmî örnek komutları: 1e-3. PatchTST resmî varsayılan: 1e-4 (tahmin görevi) | {3e-4, 1e-3} | TST için uygun; PatchTST'nin 1e-4'ü denenmedi. TCN için birincil kaynak okunmadı |
| Süre | Tuning Playbook: adım sayısını aramaya katma, sabit tut; en iyi noktayı sonradan seç. En iyi nokta hep ilk %10'daysa süre çok uzun, son %25'teyse uzat | ≤15 epoch, sabır 3 | P3: sabit 240 bin örnek, 20 ölçüm |
| LR takvimi | Playbook: sabit olmayan bir takvim şart; doğrusal ya da kosinüs iniş | OneCycle, ama erken durdurma yarıda kesiyordu (G-41) | P3a'da sonuna kadar iniyor |
| Aralık denetimi | Playbook: en iyi değer aralığın kenarındaysa aralık genişletilir | yapılmadı | P3'te uygulandı (G-46): bir adım genişletildi, 50 seçimin 10'u yine uçta |
| Doğrulama | DomainBed: ayrı alanla seçim geçerli bir yöntem; eğitim alanlarından ayrılan doğrulama bazı veri setlerinde daha iyi çıkmış | tek ayrı ev | sınırlılık olarak yazılır |
| BatchNorm | DomainBed ResNet-50'de BatchNorm katmanlarını donduruyor | dondurulmadı | aday, henüz denenmedi |

**Sınır:** bu aralıklar başka verilerden; doğru değer bizim doğrulama evimizde aranarak bulunur.
