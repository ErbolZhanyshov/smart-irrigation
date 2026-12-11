# Faz 6.1 — Doğrusal Regresyon Metrik Denetim Raporu (Metrics Audit Report)

**Proje:** Akıllı Sulama Sistemi (Smart Irrigation System)  
**Model:** `sklearn.linear_model.LinearRegression` (Faz 6.1)  
**Denetim Kapsamı:** Tüm 10 deney (`zone_1`, `zone_2`, `zone_4`, `zone_5`, `combined_all_zones` × `with_ec` / `without_ec`) ve web sitesi entegrasyonu  
**Kısıtlar:** Yeni model eğitilmedi, kayıtlı artefaktlar değiştirilmedi, `train/val/test` bölmeleri değiştirilmedi ve **`test.csv` kesinlikle kullanılmadı**.

---

## 1. Denetim Amacı
Sunum ve nihai rapor öncesinde, tekil bölgelerde negatif $R^2$ değerleri (`-21.7546`, `-2.3670`, `-9.6213`, `-1.6247`) çıkarken birleşik modelde yüksek pozitif $R^2$ (`0.8965`) görülmesi ve Bölge 5'te yüksek hata (`MAE = 29.6933%`, `RMSE = 35.0338%`) oluşması nedeniyle tüm metrik hesaplamaları, veri hizalaması, ön işleme ve web arayüzü tutarlılığı bağımsız olarak denetlenmiştir.

---

## 2. Denetim Metodolojisi
1. Her deney için `reports/phase_6/linear_regression/experiments/<deney>/val_predictions.csv`, `metrics.json`, `feature_names.json`, `coefficients.csv`, `pipeline.joblib` ve `data/processed/modeling/regression/<veri_seti>/val.csv` dosyaları okundu.
2. Tüm `y_true` ve `y_pred` satırları üzerinde eksik değer (`NaN`) kontrolü, zaman damgası (`ts`) ve `zone_id` hizalama kontrolü yapıldı.
3. MAE, MSE, RMSE ve $R^2$ metrikleri hem manuel NumPy formülleriyle hem `sklearn.metrics` ile yeniden hesaplandı.
4. Birleşik model (`combined_all_zones_with_ec` ve `without_ec`) tahminleri bölge bazında ayrıştırılarak varyans bileşenleri ($SS_{\text{tot}} = SS_{\text{within}} + SS_{\text{between}}$) hesaplandı.
5. Bölge 5 için eğitim/doğrulama hedef dağılımları, `SimpleImputer` medyanları, `pipeline.joblib` yeniden yükleme farkı, artıklar (`residual = y_true - y_pred`) ve katsayılar incelendi.
6. FastAPI `/api/ml/linear-regression` uç noktası tüm 10 deney için test edildi.

---

## 3. Metrik Yeniden Hesaplama Sonuçları (Tüm 10 Deney)

Tüm 10 deneyde:
- `val_predictions.csv` satır sayısı `val.csv` ve `metrics.json["val_rows"]` ile birebir eşleşmektedir.
- `y_true`, `y_pred` ve `residual` sütunlarında **0 eksik değer** vardır.
- `ts` ve `zone_id` sütunları `val.csv` ile birebir hizalıdır; `y_true` değerleri `val.csv["target_sm_24h_point"]` ile `1e-12` hassasiyetle özdeştir.
- Manuel formül, `sklearn.metrics`, `metrics.json` ve `metrics_summary.csv` arasında **hiçbir hesaplama farkı yoktur**.

| Deney | n (Val) | MAE (%) | MSE (%²) | RMSE (%) | $R^2$ | Durum |
|---|---:|---:|---:|---:|---:|---|
| `zone_1_with_ec` | 1.029 | 2.9018 | 10.7034 | 3.2716 | -21.7546 | Doğrulandı |
| `zone_1_without_ec` | 1.029 | 3.2315 | 13.0757 | 3.6160 | -26.7980 | Doğrulandı |
| `zone_2_with_ec` | 1.325 | 0.7304 | 0.8913 | 0.9441 | -2.3670 | Doğrulandı |
| `zone_2_without_ec` | 1.325 | 0.6460 | 0.8047 | 0.8971 | -2.0399 | Doğrulandı |
| `zone_4_with_ec` | 1.469 | 8.1872 | 72.7387 | 8.5287 | -9.6213 | Doğrulandı |
| `zone_4_without_ec` | 1.469 | 9.2624 | 91.0841 | 9.5438 | -12.3001 | Doğrulandı |
| `zone_5_with_ec` | 1.340 | 29.6933 | 1227.3673 | 35.0338 | -1.6247 | Doğrulandı |
| `zone_5_without_ec` | 1.340 | 29.8596 | 1244.3255 | 35.2750 | -1.6609 | Doğrulandı |
| `combined_all_zones_with_ec` | 5.167 | 5.2198 | 63.4119 | 7.9632 | **0.8965** | Doğrulandı |
| `combined_all_zones_without_ec` | 5.167 | 5.4560 | 66.4574 | 8.1521 | **0.8915** | Doğrulandı |

---

## 4. Tekil Bölge Sonuçları vs. Birleşik Modelin Bölge Bazlı Sonuçları

Birleşik veri seti (`combined_all_zones`) tam olarak beklenen 4 bölgeyi (`[1, 2, 4, 5]`) içermektedir (`n = 988 + 1.369 + 1.510 + 1.300 = 5.167`). *(Not: Tekil bölge `val.csv` satır sayılarının `[1.029, 1.325, 1.469, 1.340]` olması, `combined_all_zones` setinin bölgeler arası zaman damgası sızıntısını önlemek için küresel zaman kesme noktaları kullanmasından kaynaklanır.)*

| Bölge | Birleşik Model (`with_ec`) MAE / RMSE / $R^2$ | Tekil Model (`with_ec`) MAE / RMSE / $R^2$ | Birleşik Model (`without_ec`) MAE / RMSE / $R^2$ | Tekil Model (`without_ec`) MAE / RMSE / $R^2$ |
|---|---|---|---|---|
| **Bölge 1** (`n=988` birleşik) | 1.7340 / 2.3008 / **-5.0447** | 2.9018 / 3.2716 / -21.7546 | 1.7264 / 2.3533 / **-5.3239** | 3.2315 / 3.6160 / -26.7980 |
| **Bölge 2** (`n=1.369` birleşik) | 1.7794 / 2.2061 / **-15.3518** | 0.7304 / 0.9441 / -2.3670 | 2.2768 / 2.6241 / **-22.1353** | 0.6460 / 0.8971 / -2.0399 |
| **Bölge 4** (`n=1.510` birleşik) | 3.9090 / 4.9152 / **+0.5412** | 8.1872 / 8.5287 / -9.6213 | 4.0660 / 5.0661 / **+0.5126** | 9.2624 / 9.5438 / -12.3001 |
| **Bölge 5** (`n=1.300` birleşik) | 13.0147 / 14.6570 / **+0.5075** | 29.6933 / 35.0338 / -1.6247 | 13.2530 / 14.9289 / **+0.4890** | 29.8596 / 35.2750 / -1.6609 |

---

## 5. Birleşik Model Sonuçları ve Havuzlanmış (Pooled) vs. Bölge-İçi $R^2$ Açıklaması

`combined_all_zones_with_ec` doğrulama setinde toplam hedef kareler toplamı ($SS_{\text{tot}}$) iki bileşene ayrılmıştır:
- **Toplam Varyans ($SS_{\text{tot}}$):** `3.165.231,6`
- **Bölgeler İçi Varyans ($SS_{\text{within}}$):** `647.808,9` (**%20,47**)
- **Bölgeler Arası Varyans ($SS_{\text{between}}$):** `2.517.422,7` (**%79,53** — Bölge 1 ort. `%19,20`, Bölge 2 ort. `%16,11`, Bölge 4 ort. `%69,35`, Bölge 5 ort. `%32,24`)
- **Birleşik Model Artık Kareler Toplamı ($SS_{\text{res}}$):** `327.649,1` (`without_ec`: `343.385,4`)

$$\text{Pooled } R^2 = 1 - \frac{327.649,1}{3.165.231,6} = 0.8965$$

**Sonuç:** Havuzlanmış (pooled) $R^2 = 0.8965$ tamamen doğru hesaplanmıştır ve **bir yazılım hatası değildir**. Toplam varyansın **%79,53'ü** bölgeler arasındaki nem seviyesi farkından kaynaklandığı için, birleşik model `zone_id` ve `soil_moisture` ile bu farkı yakaladığında havuzlanmış $R^2$ yükselir; buna karşın Bölge 1 (`std = %0,94`) ve Bölge 2 (`std = %0,55`) gibi çok dar iç varyansa sahip bölgelerde küçük bir hata bile bölge-içi $R^2$'yi negatife düşürür.

---

## 6. Bölge 5 Derinlemesine İnceleme (`zone_5_with_ec`)

### İstatistiksel Dağılım ve Hizalama Kontrolleri
- **Eğitim Hedefi (`train.csv`, 28 Şub – 26 Ağu 2025):** `min = 47.00%`, `max = 100.00%`, `mean = 68.76%`, `median = 69.00%`, `std = 7.13%`.
- **Doğrulama Hedefi (`val.csv`, 27 Ağu – 7 Eyl 2025):** `min = 8.00%`, `max = 98.00%`, `mean = 33.90%`, `median = 23.00%`, `std = 21.63%`.
- **Model Tahminleri (`y_pred`):** `min = 55.89%`, `max = 82.92%`, `mean = 63.19%`, `median = 61.87%`, `std = 4.96%`.
- **Artıklar (`y_true - y_pred`):** `min = -52.91`, `max = +24.50`, `mean = -29.29`, `median = -38.14`, `std = 19.23`.
- **Aşırı Tahmin Oranı:** Doğrulama gözlemlerinin **%92,76'sında (`1.243 / 1.340`)** `y_pred > y_true` olmuştur.
- **Ön İşleme ve Pipeline Doğrulaması:** `pipeline.joblib` yeniden yüklenip `val.csv` üzerinde çalıştırıldığında `val_predictions.csv` ile maksimum fark `7.11e-15` bulunmuştur. `ec` için eğitimde öğrenilen medyan (`266.0`) eğitim verisi medyanıyla (`266.0`) birebir aynıdır.

### Neden Bu Kadar Yüksek Hata Oluştu?
Bir veri birleştirme veya zaman kayması hatası **yoktur**. Hata iki gerçek model sınırlamasından kaynaklanmaktadır:
1. **Şiddetli Mevsimsel Rejim Kayması:** Bölge 5 tüm eğitim dönemi boyunca nemli (`%47–100`, ort. `%68,76`) kalmış, ancak doğrulama penceresinde hızla kuruyarak `%8–23` bandına düşmüştür.
2. **OLS Zaman Ekstrapolasyonu:** `zone_5_with_ec` modelinde en büyük iki pozitif katsayı `num__soil_moisture` (`+1.5912`) yerine **`num__dayofyear` (`+4.8112`)** ve **`num__doy_sin` (`+4.2874`)** olmuştur. Eğitim dışı tarihlere geçildiğinde doğrusal ekstrapolasyon tahminleri `%63` civarında tutmuş ve gerçek kurumayı yakalayamamıştır.

*(Denetim grafikleri ayrı olarak `reports/figures/phase_6/linear_regression/audit/` dizinine kaydedilmiştir: `zone5_timeseries_and_residuals.png` ve `zone5_scatter_and_residual_hist.png`.)*

---

## 7. Web Sitesi Tutarlılık Kontrolleri
- `/api/ml/linear-regression?experiment=<deney>` uç noktası tüm 10 deney için doğrulandı: seçili deney metrikleri (`val_mae`, `val_rmse`, `val_r2`) `metrics_summary.csv` ile birebir eşleşmektedir.
- Yeniden tasarım sonrasında Bölge/EC filtreleri ile detay seçici, KPI kartları, tablo ve tüm grafikler senkronize edilmiştir.
- Birleşik zaman serisi grafiğinde aynı zaman damgasındaki 4 bölgenin zikzak çizmemesi için tarih-saat kaydırılmadan zaman damgası bazında ortalama alınmaktadır.

---

## 8. Bulguların Sınıflandırılması

| Kategori | Bulgu |
|---|---|
| **Doğrulanan Hesaplama Hatası** | **Yok.** Tüm 10 deneyde MAE, MSE, RMSE ve $R^2$ hesaplamaları doğrudur. |
| **Doğrulanan Veri Hizalama Hatası** | **Yok.** Tüm `ts`, `zone_id`, `y_true` ve `SimpleImputer` değerleri doğrulanmıştır. |
| **İstatistiksel Etki (Hata Değil)** | Havuzlanmış (pooled) $R^2 = 0.8965$ ile negatif bölge-içi $R^2$ farkı; toplam varyansın %79,53'ünün bölgeler arası farktan gelmesinden ve Bölge 1–2'deki çok dar doğrulama varyansından kaynaklanan gerçek bir istatistiksel özelliktir. |
| **Gerçek Model Sınırlılığı** | Bölge 4 ve Bölge 5'te tekil OLS modellerinin `dayofyear`/`doy_sin` üzerinden doğrusal ekstrapolasyon yapması ve mevsimsel kuruma kaymasını yakalayamaması. |
| **Belirsiz Kalan Konu** | `with_ec` ile `without_ec` arasındaki küçük farkların istatistiksel anlamlılığı test edilmemiştir; ayrıca henüz dokunulmayan `test.csv` üzerindeki genelleme performansı final değerlendirmeye kadar bilinmemektedir. |

---

## 9. Nihai Sonuç
Faz 6.1 Doğrusal Regresyon sonuçları matematiksel ve veri işleme açısından **temiz ve doğrudur**. Sunumda tekil bölgelerdeki negatif $R^2$ değerleri ile birleşik modelin $0.8965$ $R^2$ skoru arasındaki fark, bölgeler arası varyans (%79,53) ve Bölge 5'teki mevsimsel kuruma kayması üzerinden güvenle açıklanabilir.
