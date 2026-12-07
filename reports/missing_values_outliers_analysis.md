# Eksik Değer ve Aykırı Değer Analizi (Missing Values and Outlier Analysis)

Bu çalışma yalnızca analiz amaçlıdır; hiçbir veri seti değiştirilmemiş, doldurulmamış veya filtrelenmemiştir. Girdi: `data/processed/zone_{1,2,4,5}_cleaned.csv` (+ `_targets.csv`). Ham ve işlenmiş dosyaların MD5 sağlama toplamları işlem öncesi ve sonrasında değişmemiştir. Kod: [analyze_data_quality.py](file:///Users/bozui/smart-irrigation/src/data/analyze_data_quality.py).

**Çıktılar**
- CSV: `reports/data_quality_summary.csv`, `missing_values_summary.csv`, `missing_runs.csv`, `missing_by_month.csv`, `outlier_summary.csv`, `sensor_checks_summary.csv`, `timestamp_gap_summary.csv`, `target_missing_summary.csv`, `data_quality_extra.json`
- Grafikler (`reports/figures/data_quality/`): `missing_pct_bar.png`, `target_missing_pct_bar.png`, `missing_heatmap_daily.png`, `boxplots_numeric.png`, `histograms_numeric.png`, `timeseries_zone_{1,2,4,5}.png`, `timeseries_{ec,ph,soil_moisture}_all_zones.png`

*Yöntem notu:* Çeyrekler Arası Aralık (Interquartile Range - IQR) = Q1−1,5·IQR / Q3+1,5·IQR dışı; Z-Skoru (Z-Score) = |z|>3. İstatistiksel aykırı değerler yalnızca aday niteliğindedir, doğrudan hata değildir.

---
## 1. Eksik Değerler

### 1.1 Değer Düzeyinde Eksiklik (Veri Setinde Mevcut Sütunlar)
Tüm bölgelerde yalnızca aşağıdaki sütunlarda eksik değer (`NaN`) vardır (`gap_prev_min` ilk satırı hariç):

| Bölge | Sütun | Eksik Sayısı | Oran (%) |
|---|---|---:|---:|
| 2 | `ec` | 3.927 | 32,92 |
| 5 | `ec` | 2.357 | 19,95 |
| 5 | `soil_moisture` | 441 | 3,73 |
| 5 | `ph` | 31 | 0,26 |
| 1, 4 | tümü | 0 | 0 |

Eksiklikler rastgele değildir; Bölge 2'de Ağustos sonu–Eylül, Bölge 5'te ise Şubat başlangıcı ve Eylül ayındaki ardışık bloklarda yoğunlaşmıştır.

### 1.2 Eksik Zaman (Kayıt Boşlukları)
Nominal örnekleme 10 dakikadır; ancak her bölgede 389–777 adet > 30 dakikalık boşluk (en uzunu 14 gün / 338 saat) ve yaklaşık 16.600–19.100 eksik 10 dakikalık slot bulunmaktadır. Bu nedenle satır tabanlı gecikme pencereleri geçersizdir.

### 1.3 Hedef Değişken Eksikliği (`*_targets.csv`)
24 saatlik noktasal hedef (`target_sm_24h_point`) %15,2–17,9; ortalama hedef (`target_sm_24h_mean`) ise %39,1–49,2 oranında eksiktir. Bu eksiklikler zaman boşlukları ve seri sonu sınırından kaynaklanmakta olup yapay olarak doldurulmamalıdır.

---
## 2. Şüpheli Özelliklere İlişkin Bulgular

1. **EC – Sensör Kesintisi / Sıfıra Düşüş (Bölge 2 ve 5):** Bölge 2'de `3.927` `NaN` + `55` korunmuş kısa `0` kaydı; Bölge 5'te `2.357` `NaN`. Uzun tam sıfır blokları sensör arızasıdır; öncesindeki kademeli düşüş ise tuzsuzlaşma veya sensör kayması olabilir.
2. **Bölge 5 – Bozuk Başlangıç Çerçeveleri ve Artık Değerler:** Şubat 11–14 arası imkânsız `EC`/`pH` değerleri `NaN` yapılmıştır. Ancak `2025-07-02 23:40` ve `23:50` kayıtlarında `pH = 0,0058 / 0,0116` değerleri kalmıştır (kesin hata). Ayrıca yüksek EC ile çakışan `12` adet `pH 3,0–3,4` kaydı mevcuttur (olası gübreleme/asit dozlama).
3. **Bölge 5 Toprak Nemi:** `441` `NaN` + `5` korunmuş `0,0` kaydı. Dağılım çift tepeli (bimodal) olduğu için IQR kuralı yanıltıcıdır.
4. **Toprak Nemi Sıçramaları ve Doygunluk (Tüm Bölgeler):** Bölge 1'de > 20 puanlık `81` sıçrama doğrudan sulama/yağışa denk gelmemektedir. Bölge 4'te `260` kayıt %100 doygunluk sınırındadır.
5. **Toprak Sıcaklığı ve Hava Durumu (Ortak Kaynak):** Eşleşen zaman damgalarında dört bölgede birebir aynıdır (`korelasyon = 1,0`). Bölgeye özgü bağımsız sensörler değildir.
6. **EC Yüksek Değerleri:** Bölge 4 (`181` IQR) ve Bölge 5 (`815` IQR) yüksek değerleri gübreleme (fertigation) döngüleriyle uyumludur.
7. **pH Dağılımları:** Bölge medyanları farklıdır (B1 `5,9`, B2 `6,1`, B4 `6,8`, B5 `5,0`).
8. **Yağış ve Sulama Süresi:** %90–98 oranında `0` içerirler (`IQR = 0` olduğu için IQR aykırı değer tespiti geçersizdir). Yağış birimi ham şemada belgelenmemiştir.

---
## 3. Özet ve Önerilen Sonraki Adımlar
1. Bölge 5'teki 2 artık `pH ≈ 0` kaydı temizlenmeli; Bölge 2'deki 55 kısa EC sıfırı ve Bölge 5'teki 5 kuru toprak `0,0` nem kaydı incelenerek bayraklanmalıdır.
2. İstatistiksel aykırı değerler silinmemeli; zaman farklarına dayalı özellikler ve kronolojik eğitim/test ayrımı kullanılmalıdır.
