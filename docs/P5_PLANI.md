# P5: son eğitim turu

**Durum (2026-12-27):** denetimler (Z1) Colab'da geçti (G-71). Asıl eğitim (Z2) başlamadı; ayrıca onay ister.
Tahmin: L4'te yaklaşık 6 saat, 16 Colab birimi.
Kod: `src/p5.py`, denetim: `src/p5_check.py`, çalıştırma: `notebooks/colab_runner.ipynb` Aşama Z1 ve Z2. Kayıt: G-70.

## Neden bir tur daha

P3'te modeller hiç görmedikleri evde rastgele tahmin düzeyinde kaldı (Macro-F1 0,26–0,34). Kayıtlı tahminler ve sayım
tablolarıyla yapılan incelemede şunlar görüldü:

1. **Bilgi veride var, eğitim onu kaybediyor.** Aynı saat içinde dolu/boş ayırma gücü (AUC; 0,5 yazı tura, 1 kusursuz):
   yalnız o 10 saniyenin en yüksek sesi 0,65, son 30 dakikanın ortalaması 0,72; eğitilmiş ses modelleri 0,52–0,56.
2. **Saat olmadan ses yanıltıcı.** Gece ev dolu ama sessiz.
3. **Düzeltmeler tek tek elendi, hiç birleştirilmedi.** Doğrulamada her birinin etkisi küçük ama artıydı.
4. **Görüntü modeline yalnız zor soru soruldu.** "Bu karede insan var mı?" etiketi elimizdeydi, eğitimde kullanılmadı.

## Ne değişiyor

| P3 | P5 | Neden |
|---|---|---|
| Saat verilmiyor | Saat bütün modellere giriyor | Sessizlik gece ve gündüz farklı şey söyler |
| Ses ve görüntü 10 saniye görüyor | Üç modalite de son 30 dakikayı görüyor | Kişi her an kamerada ya da sesli değil |
| Ham kare | Kare − son 30 dakikanın ortalama karesi | Oda silinir, içeri giren insan kalır; "bu oda H1" ezberi zorlaşır |
| Yalnız "evde kaç kişi" | Yanında "bu karede insan var mı" görevi | 30.787 "insan var" karesi görüntü ağına neye bakacağını öğretir |
| Her kutunun yeri sabit | Bütün kutular aynı ağdan geçer, en yüksek ve ortalama alınır | Kutu numarası yeni evde bir şey ifade etmez |
| Ortam değeri mutlak | Evin son 24 saatine göre | 22 °C her evde başka anlama gelir |
| Durma noktası tek doğrulama evinden | 4–5 evin ortalamasından | Tek ev çok oynak bir ölçü |

Eğitimden önce iki şey sayımla sınandı. 32×32 karede insan izi, arka plan çıkarılınca seçiliyor (AUC 0,87; ham karenin
kontrastıyla 0,54; bu seçim yalnız "karede insan" etiketiyle yapıldı). Modele giden ses özeti bilgiyi koruyor (0,73).

## İki senaryo

- **Yeni ev:** P3 ile aynı 5 dış kat. Test evi eğitimde hiç yok. Kalan her ev sırayla doğrulama olur, 4–5 modelin olasılıkları
  ortalanır. Ayar başına 24 koşu.
- **Tanıdık ev:** aynı evin sonraki günleri. Her ev 6 eşit zaman parçasına bölünür; 2.–6. parça sırayla test, öncesi eğitim,
  arada 6 saat boşluk. Yönergedeki "5 kronolojik değerlendirme". Ayar başına 5 koşu. Skor ev ev hesaplanır.

İki senaryonun skorları **ayrı** raporlanır, birbiriyle karşılaştırılmaz.

## Modeller

Yalnız saat (sensörsüz referans) · ortam · ses · görüntü · early · gated · late (üç teklinin ortalaması, eğitimsiz).
Ablation (yalnız yeni ev): saatsiz gated, insan görevi olmayan gated, 30 dakika geçmişi olmayan gated.
Tek öğrenme hızı (1e-3), 240 bin örnek, 12 ölçüm; ayar araması yok.

## Karar kuralları (sonuçtan önce yazıldı)

"Füzyon" ve "tekli", her katta yalnız **doğrulama** skoruyla seçilir. Ölçü: test Macro-F1, kat ortalaması.

| Soru | Karşılaştırma | "Evet" demek için |
|---|---|---|
| Eğitim düzeldi mi? | P5 füzyon − P3 late (yeni ev) | farkın %95 aralığı 0'ın üstünde **ve** 5 katın en az 4'ünde artış |
| Sensörler saate bir şey katıyor mu? | füzyon − yalnız saat (iki senaryoda) | aralık 0'ın üstünde; yeni evde ayrıca ≥ 4/5 kat, tanıdık evde ≥ 20/30 ev-pencere |
| Füzyon tek modaliteden iyi mi? | füzyon − tekli (iki senaryoda) | aynı |

- Sonuç ne çıkarsa çıksın raporlanır; bu turdan sonra yeni ayar ya da yeni girdi denenmez.
- P3 silinmez, önceden planlanan ana sonuç olarak kalır. P5 makalede "sonuçlar görüldükten sonra tasarlandı" diye yazılır.
- Var/yok ölçüleri (AUC, saat-içi AUC, dengeli doğruluk) aynı tahminlerden hesaplanır, karara girmez.

## Çalıştırma sırası

1. **Z1, denetimler:** öz-denetim → eğitim akışı → seçim/skor kodu → ezber testi. Biri kalırsa asıl eğitim başlamaz.
2. Süre ve kota tahmini Z1'de ölçülen adım süresinden hesaplanır, sahibe sunulur.
3. **Z2, asıl eğitim:** ayrı onayla. Önce ana koşular, en son ablation. 246 kısa koşu (9 ayar × 24 + 6 ayar × 5); kopmada biten atlanır.

## Sınırlar

- Tasarım, test evlerinin etiketleri görüldükten sonra yapıldı; bağımsız bir kanıt değildir. Yalnız 6 ev ve tek seed var.
- "Karede insan" etiketi otomatik üretilmiş (YOLOv5), tamamı doğrulanmamış. Kişi sayısı etiketi de doğrulanmamış.
- Durma noktası doğrulama skoruyla seçildiği için o skor iyimserdir; başarı yalnız testten okunur.
- Tanıdık ev senaryosunda ilk pencerenin doğrulaması kısadır (H5'te yaklaşık 11 saat).
- Ağ ağırlıkları saklanmaz, tahminler saklanır; koşu seed'i kayıtlıdır.
