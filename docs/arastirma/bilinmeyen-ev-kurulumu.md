---
konu: Hiç görülmemiş evde doluluk tespiti — başkaları görevi nasıl kurdu, ne skor aldı, bizde ne eksikti
tarih: 2026-12-24
tazelik: 6 ay (yeni yayın çıkabilir)
ilgili_kod: src/context_check.py, src/data.py, src/models.py
kaynaklar:
  - https://arxiv.org/abs/2611.11564 (Chae & Son, 2026-11; aynı veri seti, ev dışı bırakma)
  - https://scholar.colorado.edu/concern/parent/ff3656512/file_sets/0k225c24c (Jacoby doktora tezi, 2021; veri setinin yazarı)
  - https://www.nature.com/articles/s41597-021-01055-x (veri seti makalesi)
  - https://pmc.ncbi.nlm.nih.gov/articles/PMC13861694/ (2026-11; 5 veri seti, hedef veri dışarıda)
---
# Hiç görülmemiş evde doluluk: karşılaştırma

| | Chae & Son 2026 (HPDmobile, ses) | Jacoby 2021 (HPDmobile, bütün sensörler) | Biz (P3) |
|---|---|---|---|
| Hedef | var / yok | var / yok | 0 / 1 / 2+ |
| Test | hiç görülmemiş ev, 6 ev | kendi evi ve hiç görülmemiş ev ayrı; 5 ev (H4 tabloda yok) | hiç görülmemiş ev, 5 kat |
| Günün saati girdi mi? | evet (sin/cos) | evet | **hayır** |
| Geçmiş | 11,4 saate kadar; 120 dk'lık elle özellik de aynı skor | 5 dk pencere + önceki saatlerin tahminleri | ses ve görüntü 10 sn, ortam 30 dk |
| Sonuç | AUC 0,75; balanced accuracy 0,65–0,68; uçtan uca eğitilen ağ daha düşük (AUC 0,68–0,71) | doğruluk ort. %78; 'boş' sınıfının F1'i ort. 0,29 (okunan bölüm bu tablonun hangi test türü olduğunu yazmıyor) | ROC-AUC (3 sınıf) 0,48–0,59 |

- Jacoby: yalnız saat ve hafta içi/sonu bilen model %71 doğruluk aldı; tam sistem bunu "yalnız orta düzeyde" geçti (%78).
- Kişi sayısı etiketi veri setinde doğrulanmamış; yalnız var/yok doğrulanmış. İki çalışma da kişi sayısını tahmin etmiyor.
- PMC13861694: hedef veri dışarıda bırakılınca ortalama F1 0,68–0,76'dan ~0,50'ye iniyor; CNN-LSTM ve alan uyarlama farkı
  kapatmıyor. Kaybın yaklaşık yarısı sıralama, yarısı eşik kaynaklı; bir günlük etiketle eşik ayarı 0,50 → 0,61.

**Karşılaştırma sınırı:** örnekleme, sınıf sayısı ve katlar farklı; sayılar yan yana konabilir, birebir kıyaslanamaz.
