# Faz 6.4 — Support Vector Regression (SVR) Nihai Akademik ve Teknik Denetim Raporu

## 1. Denetim Metodolojisi
Bu denetim, **Akıllı Sulama Sistemi** projesinin **Faz 6.4 (SVR)** uygulamasının akademik, istatistiksel ve yazılımsal doğruluğunu bağımsız olarak doğrulamak amacıyla gerçekleştirilmiştir. Denetim kapsamında:
- Kayıtlı doğrulama tahmin dosyalarından (`val_predictions.csv`) MAE, MSE, RMSE ve R² metrikleri sıfırdan yeniden hesaplanmıştır.
- Zaman damgası (`ts`), bölge kimliği (`zone_id`) ve hedef (`y_true` vs `val.csv` içindeki `target_sm_24h_point`) birebir satır düzeyinde eşleştirilmiştir.
- Kayıtlı `pipeline.joblib` nesnelerinin ön işleme parametreleri (`SimpleImputer` medyanları, `StandardScaler` ortalama ve standart sapmaları) yalnızca `train.csv` istatistikleriyle karşılaştırılmıştır.
- Hiperparametre arama kayıtları (`tuning_results.csv`), destek vektör sayıları, çalışma süreleri, dört algoritmalı karşılaştırma (`four_models_comparison.csv`) ve FastAPI web uç noktaları (`/api/ml/svr`, `/api/ml/comparison`) bağımsız olarak test edilmiştir.

---

## 2. Metrik Yeniden Hesaplama ve Hizalama Sonuçları
Beş EC-dahil deneyin tamamında `val_predictions.csv` dosyaları eksik değer (`NaN`) ve yinelenen `(ts, zone_id)` kaydı içermemektedir; tüm satırlar `val.csv` ile birebir hizalıdır ve `residual = y_true - y_pred` özdeşliği sağlanmaktadır. Yeniden hesaplanan değerler ile `metrics_summary.csv` arasındaki farklar 4 ondalık basamak yuvarlama sınırının (< `0,00005`) altındadır:

| Deney | Örnek Sayısı (Doğrulama) | Zaman & Hedef Eşleşmesi | Yeniden Hesaplanan MAE | Yeniden Hesaplanan MSE | Yeniden Hesaplanan RMSE | Yeniden Hesaplanan R² | `metrics_summary.csv` Farkı |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | 1.029 | %100 | 0,4072 | 0,4319 | 0,6572 | 0,0817 | < 0,00005 |
| `zone_2_with_ec` | 1.325 | %100 | 0,3791 | 0,3859 | 0,6212 | -0,4578 | < 0,00005 |
| `zone_4_with_ec` | 1.469 | %100 | 10,6864 | 118,0397 | 10,8646 | -16,2361 | < 0,00005 |
| `zone_5_with_ec` | 1.340 | %100 | 27,0579 | 1013,0976 | 31,8292 | -1,1665 | < 0,00005 |
| `combined_all_zones_with_ec` | 5.167 | %100 | 3,8543 | 41,5706 | 6,4475 | 0,9321 | < 0,00005 |

---

## 3. Veri Sızıntısı ve Metodoloji Denetimi
- **Ön İşleme İzolasyonu:** Tüm 5 deneyin `pipeline.joblib` dosyalarındaki `SimpleImputer(strategy="median")` medyan değerleri ve `StandardScaler` ortalama/standart sapma vektörleri, yalnızca `train.csv` üzerinden hesaplanan değerlerle `1e-6` tolerans içinde birebir eşleşmiştir.
- **Test Seti Koruması:** `src/models/svr.py` yalnızca `load_train_val_data` üzerinden `train.csv` ve `val.csv` dosyalarını okumaktadır; `test.csv` hiçbir eğitim veya hiperparametre seçimi adımında yüklenmemiş ve değerlendirilmemiştir. (`test.csv` ifadesi yalnızca dosya başındaki yasaklama açıklamasında geçmektedir.)
- **Hedef ve Özellik Listeleri:** Hedef sütun tüm deneylerde `target_sm_24h_point` olarak doğrulanmıştır. Tekil bölgelerde 49 özellik (`regression_with_ec`), Birleşik Modelde `zone_id` dahil 50 özellik (`regression_combined_with_ec`) kullanılmıştır; `ec` özelliği 5 deneyin tamamında yer almaktadır.
- **Kronolojik Bölme ve 24 Saatlik Ambargo:** Eğitim bitişi ile doğrulama başlangıcı arasındaki boşluk `zone_1`, `zone_2`, `zone_4`, `combined_all_zones` için **24,17 saat**, `zone_5` için **24,33 saat** olarak doğrulanmıştır.

---

## 4. Hiperparametre ve Çalışma Süresi Denetimi
- Her deneyde 4 `linear` ve 8 `rbf` olmak üzere toplam **12 konfigürasyonun tamamı** aynı doğrulama verisi üzerinde çalıştırılmıştır.
- Seçilen konfigürasyonların tümü, `tuning_results.csv` içinde en düşük `val_mae` değerini veren satırla birebir örtüşmektedir.
- Destek vektör sayıları ve süre ölçümleri `metrics.json` ve `best_hyperparameters.json` ile tutarlıdır:
  - `zone_1_with_ec`: `linear, C=1.0, ε=0.1` (4.650 SV / %84,93, arama: 12,53 sn, en iyi uyum: 1,10 sn) — `linear` en iyi MAE `0,4072` vs `rbf` en iyi MAE `0,4766`.
  - `zone_2_with_ec`: `linear, C=0.1, ε=0.1` (5.706 SV / %83,26, arama: 18,97 sn, en iyi uyum: 0,81 sn) — `linear` `0,3791` vs `rbf` `0,5013`.
  - `zone_4_with_ec`: `linear, C=1.0, ε=0.5` (6.180 SV / %82,08, arama: 28,27 sn, en iyi uyum: 1,50 sn) — `linear` `10,6864` vs `rbf` `14,3445`.
  - `zone_5_with_ec`: `linear, C=0.1, ε=0.1` (6.576 SV / %95,54, arama: 24,10 sn, en iyi uyum: 0,72 sn) — `linear` `27,0579` vs `rbf` `28,4960`.
  - `combined_all_zones_with_ec`: `linear, C=0.1, ε=0.1` (24.004 SV / %89,76, arama: 351,18 sn, en iyi uyum: 11,05 sn) — `linear` `3,8543` vs `rbf` `5,8220`.

---

## 5. Önceki Algoritmalarla Karşılaştırma Tutarlılığı
Dört algoritmanın (`Linear Regression`, `Decision Tree`, `Random Forest`, `SVR`) kayıtlı `val_predictions.csv` dosyaları karşılaştırıldığında, 5 deneyin tamamında tüm modellerin **birebir aynı doğrulama zaman damgaları, `zone_id` değerleri ve `y_true` hedefleri** üzerinde değerlendirildiği doğrulanmıştır (`samples_identical=True`). Yeniden hesaplanan MAE, RMSE ve R² değerleri `four_models_comparison.csv` ile tam uyumludur:
- **Birleşik Model (`combined_all_zones_with_ec`):** MAE sıralaması `DT (3,5451) < RF (3,5495) < SVR (3,8543) < LR (5,2198)`; RMSE sıralaması `DT (6,1155) < RF (6,1649) < SVR (6,4475) < LR (7,9632)`.
- **Bölge Bazlı Sıralama:** SVR, **Bölge 1** (`MAE = 0,4072`, `RMSE = 0,6572`, `R² = 0,0817`) ve **Bölge 5** (`MAE = 27,0579`, `RMSE = 31,8292`) deneylerinde dört algoritma arasında birinci sıradadır.

---

## 6. Web Sitesi Tutarlılığı
- `/api/ml/svr` uç noktası yalnızca 5 EC-dahil deneyi döndürmekte ve tüm metrikleri `metrics_summary.csv` ile birebir eşleşmektedir.
- `/api/ml/comparison` uç noktası 4 algoritmalı karşılaştırmayı `four_models_comparison.csv` ile tam tutarlı biçimde sunmaktadır.
- `/ml?page=svr` ve `/ml?page=comparison` HTML görünümleri HTTP 200 ile doğru Türkçe arayüzü ve `SVR` başlığını sunmaktadır.

---

## 7. Tespit Edilen Sorunlar ve Düzeltmeler
Denetim sırasında herhangi bir metodolojik hata, veri sızıntısı, metrik uyuşmazlığı veya web tutarsızlığı **tespit edilmemiştir**. Herhangi bir kod veya sonuç değişikliği yapılmamıştır.

---

## 8. Nihai Akademik Güvenilirlik Değerlendirmesi
Faz 6.4 (SVR) uygulaması; sızıntısız eğitim-içi ölçeklendirme, 24 saatlik kronolojik ambargo bütünlüğü, test setinin tamamen izole edilmesi, kontrollü ve gerekçelendirilmiş hiperparametre seçimi, tekrarlanabilir metrik hesaplamaları ve tutarlı web entegrasyonu açısından **akademik ve teknik olarak tam güvenilir** bulunmuştur.
