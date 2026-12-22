# EDA Aşama 5 — Anlık Toprak Durumu Modeli İçin Keşifsel Veri Analizi

Bu rapor `python -m src.data.eda_phase_5_soil_state` tarafından üretilmiştir; tablolar `eda/phase_5/` altındadır, şekiller `eda/phase_5/figures/` altındadır. Betik veri kümelerini değiştirmez ve model eğitmez.

## 1. Amaç ve kapsam

24 saatlik nem tahmininden farklı olarak yeni model **gelecek tahmin etmez**; şu anki toprak durumunu (toprak nemi, 0-7 cm ve 7-18 cm toprak sıcaklığı, EC, pH) yalnızca **hava sıcaklığı, bağıl nem, yağış ve sulama süresi** ile bunların yakın geçmişinden türetilen özelliklerle tahmin eder. Hiçbir toprak sensörü değeri ve takvim özelliği girdi değildir. Bu EDA, modelleme ve özellik seçiminden **önce** yapılmıştır.

**Sızıntı kuralı:** özellik ve pencere kararlarına dayanak olan tüm analizler (ilişkiler, gecikmeli tepki, pencere eğrileri, artıklık) yalnızca her hedefin kendi kronolojik **eğitim** bölümündedir (ilk %70). Betimsel istatistikler, eksik veri ve bölge karşılaştırmaları tüm veriyi kullanır ve hiçbir karar için kullanılmaz. 10 dakikalık ölçümler güçlü otokorelasyon taşıdığından p-değeri raporlanmamış, yalnızca etki büyüklükleri verilmiştir.

## 2. Betimsel istatistikler (tüm veri)

| Bölge | Değişken | Geçerli n | Eksik % | Ort. | Std | Min | Medyan | Maks | Çarpıklık |
|---|---|---|---|---|---|---|---|---|---|
| Bölge 1 | Hava sıcaklığı | 9.531 | 0.00 | 26.58 | 5.48 | 2.45 | 26.72 | 41.28 | -0.49 |
| Bölge 1 | Bağıl nem | 9.531 | 0.00 | 55.07 | 20.48 | 12.00 | 52.67 | 100.00 | 0.23 |
| Bölge 1 | Yağış | 9.531 | 0.00 | 0.04 | 0.47 | 0.00 | 0.00 | 19.53 | 29.66 |
| Bölge 1 | Sulama süresi | 9.531 | 0.00 | 0.32 | 1.69 | 0.00 | 0.00 | 10.00 | 5.31 |
| Bölge 1 | Toprak Nemi | 9.531 | 0.00 | 32.44 | 15.74 | 7.00 | 23.00 | 80.00 | 0.87 |
| Bölge 1 | Sıcaklık 0-7 cm | 9.531 | 0.00 | 29.15 | 6.62 | 4.38 | 28.89 | 44.18 | -0.29 |
| Bölge 1 | Sıcaklık 7-18 cm | 9.531 | 0.00 | 27.38 | 4.13 | 9.51 | 28.20 | 33.30 | -2.05 |
| Bölge 1 | EC | 9.531 | 0.00 | 236.00 | 116.24 | 97.00 | 173.00 | 679.00 | 0.71 |
| Bölge 1 | pH | 9.531 | 0.00 | 6.22 | 0.68 | 4.90 | 5.90 | 8.20 | 0.65 |
| Bölge 2 | Hava sıcaklığı | 11.929 | 0.00 | 24.19 | 5.87 | 1.76 | 24.42 | 41.28 | -0.48 |
| Bölge 2 | Bağıl nem | 11.929 | 0.00 | 62.06 | 20.24 | 12.48 | 61.75 | 100.00 | 0.01 |
| Bölge 2 | Yağış | 11.929 | 0.00 | 0.05 | 0.45 | 0.00 | 0.00 | 19.53 | 27.94 |
| Bölge 2 | Sulama süresi | 11.929 | 0.00 | 0.44 | 1.99 | 0.00 | 0.00 | 10.00 | 4.43 |
| Bölge 2 | Toprak Nemi | 11.929 | 0.00 | 25.51 | 13.80 | 3.00 | 19.00 | 82.00 | 1.25 |
| Bölge 2 | Sıcaklık 0-7 cm | 11.929 | 0.00 | 26.34 | 6.99 | 4.33 | 26.43 | 43.33 | -0.35 |
| Bölge 2 | Sıcaklık 7-18 cm | 11.929 | 0.00 | 25.51 | 5.54 | 9.56 | 27.36 | 33.30 | -1.41 |
| Bölge 2 | EC | 8.002 | 32.92 | 129.22 | 123.56 | 0.00 | 51.00 | 529.00 | 0.57 |
| Bölge 2 | pH | 11.929 | 0.00 | 6.17 | 0.44 | 4.20 | 6.10 | 7.90 | 0.91 |
| Bölge 4 | Hava sıcaklığı | 12.676 | 0.00 | 25.59 | 5.62 | 2.63 | 25.63 | 41.28 | -0.43 |
| Bölge 4 | Bağıl nem | 12.676 | 0.00 | 58.64 | 21.00 | 12.00 | 57.36 | 100.00 | 0.12 |
| Bölge 4 | Yağış | 12.676 | 0.00 | 0.03 | 0.38 | 0.00 | 0.00 | 19.53 | 31.53 |
| Bölge 4 | Sulama süresi | 12.676 | 0.00 | 0.72 | 2.51 | 0.00 | 0.00 | 10.00 | 3.29 |
| Bölge 4 | Toprak Nemi | 12.676 | 0.00 | 76.73 | 11.52 | 35.00 | 80.00 | 100.00 | -0.37 |
| Bölge 4 | Sıcaklık 0-7 cm | 12.676 | 0.00 | 27.97 | 6.76 | 4.63 | 27.67 | 44.18 | -0.27 |
| Bölge 4 | Sıcaklık 7-18 cm | 12.676 | 0.00 | 26.75 | 4.55 | 9.51 | 27.68 | 33.30 | -1.98 |
| Bölge 4 | EC | 12.676 | 0.00 | 260.29 | 99.89 | 102.00 | 234.50 | 956.33 | 1.49 |
| Bölge 4 | pH | 12.676 | 0.00 | 6.64 | 0.43 | 4.60 | 6.80 | 7.60 | -1.42 |
| Bölge 5 | Hava sıcaklığı | 11.814 | 0.00 | 24.00 | 6.03 | 1.76 | 24.25 | 41.28 | -0.37 |
| Bölge 5 | Bağıl nem | 11.814 | 0.00 | 61.83 | 20.28 | 12.00 | 61.89 | 100.00 | -0.03 |
| Bölge 5 | Yağış | 11.814 | 0.00 | 0.05 | 0.39 | 0.00 | 0.00 | 19.22 | 27.38 |
| Bölge 5 | Sulama süresi | 11.814 | 0.00 | 0.14 | 1.05 | 0.00 | 0.00 | 10.00 | 8.19 |
| Bölge 5 | Toprak Nemi | 11.373 | 3.73 | 56.19 | 25.79 | 0.00 | 67.00 | 100.00 | -1.19 |
| Bölge 5 | Sıcaklık 0-7 cm | 11.814 | 0.00 | 26.11 | 7.31 | 4.33 | 26.32 | 44.18 | -0.27 |
| Bölge 5 | Sıcaklık 7-18 cm | 11.814 | 0.00 | 25.18 | 6.03 | 8.60 | 27.39 | 33.30 | -1.24 |
| Bölge 5 | EC | 9.457 | 19.95 | 262.76 | 79.85 | 0.50 | 259.67 | 942.00 | 0.92 |
| Bölge 5 | pH | 11.781 | 0.28 | 4.99 | 0.48 | 3.00 | 5.00 | 6.80 | -0.00 |


## 3. Eksik veri ve kullanılabilirlik

| Bölge | Hedef | Eksik % | En uzun boşluk (saat) | İlk geçerli | Son geçerli |
|---|---|---|---|---|---|
| Bölge 2 | EC | 32.92 | 585.7 | 2025-02-28 | 2025-08-30 |
| Bölge 5 | EC | 19.95 | 409.0 | 2025-02-28 | 2025-09-05 |
| Bölge 5 | pH | 0.28 | 74.5 | 2025-02-28 | 2025-09-22 |
| Bölge 5 | Toprak Nemi | 3.73 | 77.3 | 2025-02-28 | 2025-09-19 |


Eksik değerler ağırlıkla **sezon sonunda** (ör. EC) toplanmıştır; bu nedenle her hedef, **kendi geçerli satırları** üzerinde kronolojik olarak %70 / %15 / %15 bölünür (aralarında 24 saatlik ambargo). Böylece EC gibi sezon sonunda boşluk olan hedefler de doğrulama ve test satırına sahip olur (bkz. `target_missingness.csv`). Şekil: ![Kullanılabilirlik](eda/phase_5/figures/01_target_availability.png)

## 4. Dağılımlar ve sıfır şişkinliği

| Bölge | Girdi | Sıfır kayıt % | Olay olan gün % | Sıfırdan büyük medyan | Sıfırdan büyük p95 |
|---|---|---|---|---|---|
| Bölge 1 | Yağış | 91.69 | 33.52 | 0.100 | 1.483 |
| Bölge 1 | Sulama süresi | 96.36 | 28.49 | 10.000 | 10.000 |
| Bölge 2 | Yağış | 90.27 | 37.30 | 0.122 | 1.950 |
| Bölge 2 | Sulama süresi | 94.89 | 38.92 | 10.000 | 10.000 |
| Bölge 4 | Yağış | 92.41 | 32.18 | 0.115 | 1.727 |
| Bölge 4 | Sulama süresi | 91.64 | 57.43 | 10.000 | 10.000 |
| Bölge 5 | Yağış | 89.62 | 35.38 | 0.141 | 1.756 |
| Bölge 5 | Sulama süresi | 98.07 | 40.51 | 7.000 | 10.000 |


Yağış ve sulama kayıtlarının büyük çoğunluğu sıfırdır (sıfır şişkinliği); anlık değerleri tek başına zayıf bilgi taşır, bu yüzden toplam ve "son olaydan beri geçen süre" özellikleri gerekir. Şekiller: ![Dağılımlar](eda/phase_5/figures/02_target_distributions_by_zone.png) ![Sıfır şişkinliği](eda/phase_5/figures/03_zero_inflation.png)

## 5. Özellik–hedef ilişkileri (Pearson, Spearman, karşılıklı bilgi)

Her hedef için birleşik eğitim verisinde en güçlü üç planlanan özellik:

| Hedef | Özellik | Pearson r | Spearman ρ | Karşılıklı bilgi (nat) |
|---|---|---|---|---|
| Toprak Nemi | irr_min_past_24h | 0.403 | 0.744 | 0.592 |
| Toprak Nemi | hours_since_last_irrigation | -0.793 | -0.666 | 1.191 |
| Toprak Nemi | irr_min_past_8h | 0.280 | 0.477 | 0.270 |
| Sıcaklık 0-7 cm | temp_roll_mean_3h | 0.977 | 0.974 | 1.793 |
| Sıcaklık 0-7 cm | weather_temp | 0.957 | 0.948 | 1.381 |
| Sıcaklık 0-7 cm | humidity_roll_mean_3h | -0.780 | -0.843 | 0.923 |
| Sıcaklık 7-18 cm | temp_roll_mean_24h | 0.854 | 0.686 | 1.291 |
| Sıcaklık 7-18 cm | humidity_roll_mean_24h | -0.449 | -0.650 | 1.063 |
| Sıcaklık 7-18 cm | weather_temp | 0.784 | 0.618 | 0.750 |
| EC | hours_since_last_irrigation | -0.714 | -0.554 | 1.192 |
| EC | irr_min_past_24h | 0.328 | 0.505 | 0.690 |
| EC | irr_min_past_8h | 0.325 | 0.440 | 0.282 |
| pH | irr_min_past_24h | 0.343 | 0.479 | 0.623 |
| pH | irr_min_past_8h | 0.185 | 0.271 | 0.246 |
| pH | hours_since_last_irrigation | -0.100 | -0.261 | 0.666 |


Bölge bazlı tablo: `eda/phase_5/feature_target_associations.csv`. Şekiller: ![Birleşik](eda/phase_5/figures/04_association_heatmap_combined.png) ![Bölgeler](eda/phase_5/figures/05_association_heatmaps_by_zone.png)

## 6. Gecikmeli tepki

Toprak sıcaklığı – hava sıcaklığı çapraz ilişkisi (en iyi gecikme 0–12 saat içinde aranır; 24 saatlik tepe günlük döngünün yankısıdır):

| Bölge | Hedef | En iyi gecikme (saat) | r (en iyi) | r (gecikme 0) | r (24 saat) |
|---|---|---|---|---|---|
| Bölge 1 | Sıcaklık 0-7 cm | 2 | 0.967 | 0.942 | 0.875 |
| Bölge 2 | Sıcaklık 0-7 cm | 1 | 0.974 | 0.960 | 0.922 |
| Bölge 4 | Sıcaklık 0-7 cm | 1 | 0.971 | 0.951 | 0.893 |
| Bölge 5 | Sıcaklık 0-7 cm | 1 | 0.981 | 0.964 | 0.940 |
| Bölge 1 | Sıcaklık 7-18 cm | 0 | 0.695 | 0.695 | 0.395 |
| Bölge 2 | Sıcaklık 7-18 cm | 0 | 0.800 | 0.800 | 0.729 |
| Bölge 4 | Sıcaklık 7-18 cm | 0 | 0.741 | 0.741 | 0.552 |
| Bölge 5 | Sıcaklık 7-18 cm | 7 | 0.859 | 0.825 | 0.827 |


İzole sulama/yağış olaylarından sonra toprak nemi tepkisi (olay penceresi eğitim bölümü içinde kalan olaylar):

| Bölge | Olay | Olay sayısı | Tepe zamanı (dk) | Tepe Δ nem (puan) | Yarı ömür (dk) |
|---|---|---|---|---|---|
| Bölge 1 | sulama | 78 | 60 | 18.49 | 120.00 |
| Bölge 2 | sulama | 164 | 30 | 5.27 | 120.00 |
| Bölge 4 | sulama | 208 | 30 | 5.94 | 720.00 |
| Bölge 5 | sulama | 90 | 720 | -11.73 | 1080.00 |
| Bölge 1 | yağış | 77 | 120 | -2.39 | 720.00 |
| Bölge 2 | yağış | 119 | 240 | 0.71 | 360.00 |
| Bölge 4 | yağış | 93 | 720 | -4.95 | 1440.00 |
| Bölge 5 | yağış | 90 | 720 | -9.00 | 1080.00 |


Tepe yönü — sulama: 3/4 bölgede tepe değişimi pozitif; yağış: 1/4 bölgede tepe değişimi pozitif. Yön bölgeler arasında tutarsızsa bu girdinin nem üzerindeki doğrudan etkisi zayıf veya belirsizdir.


Şekil: ![Gecikmeli tepki](eda/phase_5/figures/07_lag_response.png)

## 7. Geçmiş pencerelerinin uzunluğu

Başlangıç planı: yağış [1, 6, 24] saat, sulama [1, 4, 24] saat, hava sıcaklığı ve nem ortalaması [24] saat. Aday olarak daha kısa ve uzun pencereler (yağış [1, 3, 6, 12, 24, 48, 72, 168], sulama [1, 2, 4, 8, 12, 24, 48, 72, 168], ortalamalar [1, 3, 6, 12, 24, 48, 72] saat) yalnızca eğitim bölümünde karşılaştırılmıştır.

- **Gerekçe kuralı:** ek bir pencere, birleşik veride en iyi planlanan pencereden en az 0.05 mutlak ρ daha iyiyse ve en az 3/4 bölgede de onu geçiyorsa gerekçelidir.
- **Öneri kuralı:** gerekçeli pencere ayrıca en fazla 24 saat olmalıdır. Bu EDA'da bulunan tepki süreleri bir günü aşmaz (sıcaklık için en iyi gecikme ≤ 12 saat, sulama sonrası nem tepesi ≤ 12 saat); günlerce süren pencereler ise mevsimi taklit edebilir ve test dönemi sezon sonu olduğundan kronolojik bölmede yanıltıcıdır (tablodaki "mevsimle mutlak ρ" sütunu).
- **Sınırlama:** hava durumu ve toprak sıcaklıkları bölgeler arasında özdeştir (bölüm 9); bu hedefler için "≥ 3/4 bölge" koşulu bağımsız bir doğrulama sağlamaz.

**Gerekçe kuralını sağlayan pencereler:**

| Aile | Hedef | En iyi planlanan (saat) | Planlanan mutlak ρ | Ek pencere (saat) | Ek mutlak ρ | Daha iyi bölge sayısı | Mevsimle mutlak ρ | Karar |
|---|---|---|---|---|---|---|---|---|
| Yağış toplamı | Sıcaklık 0-7 cm | 24 | 0.185 | 72 | 0.311 | 4 | 0.36 | önerilmez (> 24 saat) |
| Yağış toplamı | Sıcaklık 7-18 cm | 24 | 0.197 | 168 | 0.700 | 4 | 0.58 | önerilmez (> 24 saat) |
| Yağış toplamı | EC | 24 | 0.053 | 168 | 0.195 | 3 | 0.58 | önerilmez (> 24 saat) |
| Sulama süresi toplamı | Sıcaklık 0-7 cm | 4 | 0.205 | 8 | 0.316 | 3 | 0.37 | ÖNERİLİR |
| Hava sıcaklığı ortalaması | Sıcaklık 0-7 cm | 24 | 0.402 | 3 | 0.974 | 4 | 0.28 | ÖNERİLİR |
| Bağıl nem ortalaması | Sıcaklık 0-7 cm | 24 | 0.331 | 3 | 0.843 | 4 | 0.29 | ÖNERİLİR |
| Bağıl nem ortalaması | Sıcaklık 7-18 cm | 24 | 0.650 | 72 | 0.727 | 4 | 0.69 | önerilmez (> 24 saat) |


**Öneri:** yağış [1, 6, 24] saat, sulama [1, 4, 8, 24] saat, hava sıcaklığı ve nem ortalaması [3, 24] saat. Bu pencereler `DEFAULT_WINDOWS` içinde uygulanmıştır. Özellik seçimi, her hedef için gereksiz girdileri ayrıca sınar.


Tüm karşılaştırmalar: `eda/phase_5/window_recommendations.csv`; şekil: ![Pencere eğrileri](eda/phase_5/figures/06_window_association_curves.png)

## 8. Aday özellikler arası artıklık

Planlanan 17 özelliğin birleşik eğitim verisindeki VIF değerleri (VIF ≥ 10 ciddi çoklu doğrusallık göstergesidir):

| Özellik | VIF |
|---|---|
| temp_roll_mean_3h | 60.2 |
| weather_temp | 50.9 |
| humidity_roll_mean_3h | 50.1 |
| weather_humidity | 42.9 |
| temp_roll_mean_24h | 6.3 |
| irr_min_past_8h | 5.0 |
| humidity_roll_mean_24h | 4.4 |
| irr_min_past_4h | 4.1 |
| rain_sum_past_1h | 4.1 |
| weather_rain | 3.6 |
| irr_min_past_24h | 2.9 |
| irr_min_past_1h | 2.2 |
| rain_sum_past_6h | 1.7 |
| irrigation_duration_minutes | 1.6 |
| rain_sum_past_24h | 1.5 |
| hours_since_last_rain | 1.5 |
| hours_since_last_irrigation | 1.3 |


Örtüşen pencereler (ör. 1 saatlik ve 6 saatlik toplam) ve anlık değerle onun kısa pencere toplamı birbirine bağımlıdır. Ağaç tabanlı modeller bundan etkilenmez; Doğrusal Regresyon ve SVR için bu, özellik seçiminin gerekçesidir. Şekil: ![Artıklık](eda/phase_5/figures/08_redundancy.png)

## 9. Bölge farkları ve ortak sinyaller

| Hedef | Bölge | Ortalama | Std | %5 – %95 aralık | η² (bölge) |
|---|---|---|---|---|---|
| Toprak Nemi | Bölge 1 | 32.44 | 15.74 | 19.00 – 62.50 | 0.585 |
| Toprak Nemi | Bölge 2 | 25.51 | 13.80 | 15.00 – 55.00 | 0.585 |
| Toprak Nemi | Bölge 4 | 76.73 | 11.52 | 56.00 – 94.33 | 0.585 |
| Toprak Nemi | Bölge 5 | 56.19 | 25.79 | 2.00 – 80.50 | 0.585 |
| Sıcaklık 0-7 cm | Bölge 1 | 29.15 | 6.62 | 17.55 – 39.75 | 0.029 |
| Sıcaklık 0-7 cm | Bölge 2 | 26.34 | 6.99 | 13.29 – 36.96 | 0.029 |
| Sıcaklık 0-7 cm | Bölge 4 | 27.97 | 6.76 | 15.79 – 38.75 | 0.029 |
| Sıcaklık 0-7 cm | Bölge 5 | 26.11 | 7.31 | 13.14 – 37.41 | 0.029 |
| Sıcaklık 7-18 cm | Bölge 1 | 27.38 | 4.13 | 17.08 – 31.71 | 0.028 |
| Sıcaklık 7-18 cm | Bölge 2 | 25.51 | 5.54 | 12.83 – 31.42 | 0.028 |
| Sıcaklık 7-18 cm | Bölge 4 | 26.75 | 4.55 | 14.41 – 31.50 | 0.028 |
| Sıcaklık 7-18 cm | Bölge 5 | 25.18 | 6.03 | 11.90 – 31.51 | 0.028 |
| EC | Bölge 1 | 236.00 | 116.24 | 124.00 – 438.83 | 0.191 |
| EC | Bölge 2 | 129.22 | 123.56 | 4.00 – 340.50 | 0.191 |
| EC | Bölge 4 | 260.29 | 99.89 | 135.00 – 427.00 | 0.191 |
| EC | Bölge 5 | 262.76 | 79.85 | 139.00 – 376.00 | 0.191 |
| pH | Bölge 1 | 6.22 | 0.68 | 5.40 – 7.40 | 0.606 |
| pH | Bölge 2 | 6.17 | 0.44 | 5.60 – 7.00 | 0.606 |
| pH | Bölge 4 | 6.64 | 0.43 | 5.70 – 7.00 | 0.606 |
| pH | Bölge 5 | 4.99 | 0.48 | 4.20 – 5.80 | 0.606 |


Aynı zaman damgasında bölgeler arası **özdeş değer payı** (en düşük bölge çifti):

| Değişken | Özdeş değer payı |
|---|---|
| EC | 0.000 |
| Sulama süresi | 0.900 |
| pH | 0.001 |
| Toprak Nemi | 0.000 |
| Sıcaklık 0-7 cm | 1.000 |
| Sıcaklık 7-18 cm | 1.000 |
| Bağıl nem | 1.000 |
| Yağış | 1.000 |
| Hava sıcaklığı | 1.000 |


Şekil: ![Bölge farkları](eda/phase_5/figures/09_zone_differences.png)

## 10. Sonuçlar ve model için çıkarımlar

Bölge başına en güçlü planlanan özelliğin mutlak Spearman ρ değerinin ortalamasına göre beklenen ilişki gücü (≥ 0.5 güçlü, ≥ 0.3 orta, altı zayıf):

| Hedef | Beklenen güç | Ort. en iyi mutlak ρ (bölge) | Birleşik en iyi özellik | Karşılıklı bilgi |
|---|---|---|---|---|
| Toprak Nemi (%) | güçlü | 0.618 | irr_min_past_24h | 0.592 |
| Toprak Sıcaklığı 0-7 cm (°C) | güçlü | 0.973 | temp_roll_mean_3h | 1.793 |
| Toprak Sıcaklığı 7-18 cm (°C) | güçlü | 0.704 | temp_roll_mean_24h | 1.291 |
| EC | güçlü | 0.653 | hours_since_last_irrigation | 1.192 |
| pH | güçlü | 0.550 | irr_min_past_24h | 0.623 |


- Beklenen güçlü hedefler: Toprak Nemi (%), Toprak Sıcaklığı 0-7 cm (°C), Toprak Sıcaklığı 7-18 cm (°C), EC, pH.
- Bölge, hedef varyansının büyük bölümünü açıklıyor (η² ≥ 0,30): Toprak Nemi, pH. Birleşik deneyde zone_id özelliği bu yüzden gereklidir.
- Bölgeler arasında aynı zaman damgasında değerleri özdeş olan (tek ortak istasyon/sensör) değişkenler: Sıcaklık 0-7 cm, Sıcaklık 7-18 cm, Bağıl nem, Yağış, Hava sıcaklığı. Bu hedefler için bölge deneyleri aynı sinyali farklı örtüşme aralıklarıyla öğrenir; birleşik deneyde aynı zaman damgası dört kez tekrarlanır.
- Sıcaklık 0-7 cm: hava sıcaklığına en iyi yanıt ≈ 1 saat gecikmeyle (r=0.97; anlık r=0.95).
- Sıcaklık 7-18 cm: hava sıcaklığına en iyi yanıt ≈ 0 saat gecikmeyle (r=0.77; anlık r=0.77).
- Sulama sonrası nem tepkisi: medyan tepe ≈ 45 dk, yarı ömür ≈ 420 dk; nem artışı 3/4 bölgede gözlendi.
- Yağış sonrası nem tepkisi: medyan tepe ≈ 480 dk, yarı ömür ≈ 900 dk; nem artışı 1/4 bölgede gözlendi; tepki bölgeler arasında tutarsız, bu girdinin nem için tek başına katkısı zayıf beklenir.
- İlk plana göre gerekçelendirilen ek pencereler (≤ 24 saat): Sulama süresi toplamı için 8 saat (Sıcaklık 0-7 cm); Hava sıcaklığı ortalaması için 3 saat (Sıcaklık 0-7 cm); Bağıl nem ortalaması için 3 saat (Sıcaklık 0-7 cm).
- Gerekçe kuralını sağlasa da önerilmeyen uzun pencereler (mevsim vekili riski): Yağış toplamı 72 saat (Sıcaklık 0-7 cm, mevsimle mutlak ρ=0.36); Yağış toplamı 168 saat (Sıcaklık 7-18 cm, mevsimle mutlak ρ=0.58); Yağış toplamı 168 saat (EC, mevsimle mutlak ρ=0.58); Bağıl nem ortalaması 72 saat (Sıcaklık 7-18 cm, mevsimle mutlak ρ=0.69).
- Önerilen pencereler: yağış [1, 6, 24] saat, sulama [1, 4, 8, 24] saat, ortalamalar [3, 24] saat.


**Uyarı:** İlişki gücü yalnızca ön beklentidir. En iyi özellik, aday özellikler arasından seçilen bir maksimumdur (iyimser) ve 10 dakikalık ölçümler güçlü otokorelasyon taşır. Gerçek başarı model eğitiminden sonra doğrulama/test MAE ve eğitim ortalaması tabanıyla karşılaştırılarak raporlanır.
