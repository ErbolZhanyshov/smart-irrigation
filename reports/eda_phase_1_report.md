# Keşifsel Veri Analizi (EDA) Aşama 1: Betimsel İstatistiksel Analiz Raporu

**Analiz edilen veri setleri:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (salt okunur; Bölge 3 hariç tutulmuş ve arşivlenmiştir).  
**Notebook:** [01_descriptive_statistics.ipynb](file:///Users/bozui/smart-irrigation/notebooks/01_descriptive_statistics.ipynb)  
**Destekleyici CSV Tabloları (`reports/eda/phase_1/`):** [general_info.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_1/general_info.csv), [descriptive_stats_per_zone.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_1/descriptive_stats_per_zone.csv), [zone_comparison.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_1/zone_comparison.csv), [target_descriptive_stats.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_1/target_descriptive_stats.csv)  
**Grafikler (`reports/figures/eda/phase_1/`):** `01_soil_moisture_comparison.png` – `06_irrigation_duration_comparison.png`

---

## 1. Genel Veri Seti Bilgileri

Dört temizlenmiş veri setinin tamamı **26 sütun** (`1` tarih-saat `ts` + `25` sayısal sütun: `13` sensör/hava/sulama ölçüm değişkeni, `5` takvim tam sayısı, `7` kalite/boşluk tanı sütunu), **0 yinelenen satır** ve **%100 tekil zaman damgası** içermektedir:

| Bölge | Satır Sayısı | Toplam Eksik Hücre | Eksik Oranı (%) | Başlangıç Zaman Damgası | Bitiş Zaman Damgası |
|---|---:|---:|---:|---|---|
| 1 | 9.531 | 1 | %0,000 | 2025-02-28 15:00:00 | 2025-09-04 18:50:00 |
| 2 | 11.929 | 3.928 | %1,266 | 2025-02-28 14:20:00 | 2025-09-23 10:10:00 |
| 4 | 12.676 | 1 | %0,000 | 2025-03-01 07:10:00 | 2025-09-23 14:40:00 |
| 5 | 11.814 | 2.832 | %0,922 | 2025-02-11 09:20:00 | 2025-09-22 20:00:00 |

*(Not: Her bölgede `gap_prev_min` sütununun ilk satırı tanım gereği `1` eksik hücre içerir.)*

---

## 2. Dört Bölgenin Karşılaştırılması (Yalnızca Geçerli Gözlemler)

| Ölçüt | Bölge 1 | Bölge 2 | Bölge 4 | Bölge 5 |
|---|---:|---:|---:|---:|
| **Toprak Nemi** (geçerli `n`) | 9.531 | 11.929 | 12.676 | 11.373 |
| Ortalama / Medyan Toprak Nemi (%) | **32,44 / 23,0** | **25,51 / 19,0** | **76,73 / 80,0** | **56,19 / 67,0** |
| **EC** (geçerli `n`) | 9.531 | 8.002 | 12.676 | 9.457 |
| Ortalama / Medyan EC (µS/cm*) | **236,00 / 173,0** | **129,22 / 51,0** | **260,29 / 234,5** | **262,76 / 259,7** |
| **pH** (geçerli `n`) | 9.531 | 11.929 | 12.676 | 11.781 |
| Ortalama / Medyan pH | **6,22 / 5,90** | **6,17 / 6,10** | **6,64 / 6,80** | **4,99 / 5,00** |
| **Hava Sıcaklığı** (ortak, geçerli `n`) | 26,58 °C (9.531) | 24,19 °C (11.929) | 25,59 °C (12.676) | 24,00 °C (11.814) |
| **Toprak Sıcaklığı 0–7 cm** (ortak) | 29,15 °C | 26,34 °C | 27,97 °C | 26,11 °C |
| **Yağış** (ortak, ort. / >0 olay sayısı) | 0,0360 / 792 | 0,0458 / 1.161 | 0,0325 / 962 | 0,0474 / 1.226 |
| **Toplam Sulama** (dk / >0 olay sayısı) | 3.012 / 347 | 5.262 / 610 | 9.163 / 1.060 | 1.607 / 228 |
| Ort. Sulama (tüm / aktif dk) | 0,316 / 8,68 | 0,441 / 8,63 | 0,723 / 8,64 | 0,136 / 7,05 |

*\*EC birimi ham şemada açıkça belgelenmemiş olmakla birlikte 0–1000 aralığı toprak sensörleri için tipik µS/cm değerleriyle uyumludur.*

---

## 3. Betimsel İstatistiklerin Yorumlanması ve Bölgeler Arası Farklar

1. **Gözlemlenen Nem ve Sulama Rejimleri:**
   - **Bölge 4** belirgin biçimde en nemli bölgedir (ortalama `%76,73`, medyan `%80,0`, IQR `%68,0–84,0`) ve en fazla sulama yapılan bölgedir (`9.163` dakika, `1.060` olay).
   - **Bölge 1** ve **Bölge 2** ortalama olarak daha kurudur (medyanlar `%23,0` ve `%19,0`).
   - **Bölge 5** en az sulama almasına rağmen (`1.607` dakika, `228` olay) en geniş toprak nemi yayılımına sahiptir (`std = %25,79`, aralık `%0,0–100,0`).
   - *Olası tarımsal yorum (doğrulanmaya muhtaçtır):* Farklı bitki türleri, toprak dokusu/su tutma kapasitesi veya sulama programları bu ayrışmayı açıklayabilir.

2. **Toprak Kimyası (EC ve pH):**
   - **pH**, bölgeleri net biçimde ayırır: Bölge 5 (`ortalama 4,99`, `medyan 5,00`) diğer üç bölgeden (`6,17–6,64`) daha asidiktir.
   - **EC**, Bölge 2'de en düşüktür (`ortalama 129,22`, `medyan 51,0`); bu durum kısmen Temmuz–Ağustos dönemindeki sıfıra iniş eğiliminden kaynaklanır.

3. **Ortak Hava Durumu ve Toprak Sıcaklığı Değişkenleri:**
   - Eşleşen zaman damgalarında hava durumu ve her iki toprak sıcaklığı derinliği dört bölgede **birebir aynıdır**. Bölge ortalamalarındaki küçük farklar yalnızca kapsanan tarih aralıklarının ve kayıt boşluklarının farklılığından doğmaktadır.

---

## 4. Yüksek Varyasyon, Eksik Değerler ve Sınırlılıklar
- **En yüksek varyasyon:** `weather_radiation` (`std 246–274`), `ec` (`std 80–124`), Bölge 5 `soil_moisture` (`std %25,79`) ve sıfır yığılmalı `weather_rain` / `irrigation_duration_minutes`.
- **En yüksek eksiklik:** Bölge 2 `ec` (`%32,92`), Bölge 5 `ec` (`%19,95`), Bölge 5 `soil_moisture` (`%3,73`), Bölge 5 `ph` (`%0,28`).
- **Temel sınırlılıklar:** Düzensiz zaman boşlukları, ortak hava durumu kaynağı, sezon sonu EC kesintileri, belgelenmemiş ham birimler ve `water_vol_past_4h` değişkeninin yeniden yapılandırılmış olması.
