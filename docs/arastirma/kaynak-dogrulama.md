---
konu: Final makalesindeki 24 kaynağın künye ve içerik doğrulaması (yönerge R§10 "vize kaynakları yeniden doğrulanır")
tarih: 2026-12-26
tazelik: kalıcı (yeni kaynak eklenince satır ekle)
ilgili_kod: reports/makale/refs.bib, reports/makale/makale.tex
kaynaklar: Crossref API, arXiv API, OSTI, IEA, JSTOR, yayıncı sayfaları (2026-12-26'da bakıldı)
---
# Kaynak doğrulama

**Künye (yazar, başlık, yıl, yer):** 12 kaynak Crossref ile, 9 kaynak arXiv ile, Holm 1979 JSTOR + Utah BibTeX ile, IEA kendi
sayfasıyla, Jacoby tezi CU Scholar ile karşılaştırıldı. Yöntem makalelerinin (ResNet, ViT, TCN…) yalnız künyesi denetlendi.

## Vize kaynakları

| Kaynak | Sonuç |
|---|---|
| Jacoby ve ark. 2021 (veri seti) | doğru; kişi sayısı "yalnız tahmin", dolu/boş doğrulanmış |
| Tan ve ark. 2022 | doğru, cilt 258. Kabul edilmiş metin (OSTI 1845893) okundu: 112×112 görüntü, VEYA kapısı, Ev 1/2/3 için %95,06 / 95,73 / 95,02, ikili hedef |
| IEA 2025 | doğru: ~%30, ~%70, ~%70 |
| Lu ve ark. 2010 | künye doğru. **Düzeltme:** %28 tasarruf ölçülmüş değil; 8 evin sensör verisiyle yapılan benzetimin sonucu |
| Pang ve ark. | **Düzeltme:** vizede "2024" ve cilt yoktu → cilt 328, 115161, 2025. %17,6 tasarruf 20 ayın tamamı değil, 2023 soğutma sezonu için; makalede kullanılmadı |

## İçeriği okunan yeni kaynaklar

| Kaynak | Kullanılan bilgi |
|---|---|
| Chae ve Son 2026 (arXiv 2611.11564) | ev dışı bırakma, AUC 0,752 (ön eğitim + doğrusal), 0,748 (elle özellik + LR, saat dahil), 0,68–0,71 (uçtan uca) |
| Kumari ve Thangam 2026 (10.3390/s26237429) | F1 0,68–0,76 → ~0,50; CNN-LSTM ve alan uyarlama farkı kapatmıyor |
| Jacoby tezi 2021 | ort. doğruluk %78, yalnız saat + hafta içi/sonu %71 (2026-12-24'te okundu, [bilinmeyen-ev-kurulumu.md](bilinmeyen-ev-kurulumu.md)) |
