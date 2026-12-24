# Aşama 8 — Anlık Toprak Durumu Tahmini: Model Raporu

Bu rapor `python -m src.models.soil_state.report` ile kayıtlı metriklerden üretilir; elle düzenlenmez. Eğitilmiş kombinasyon: **150 / 150**; test kümesiyle değerlendirilmiş: **150**.

## 1. Amaç ve yöntem

Model **gelecek tahmin etmez**: aynı andaki toprak nemi, 0-7 cm ve 7-18 cm toprak sıcaklığı, EC ve pH değerlerini hava sıcaklığı, bağıl nem, yağış, sulama süresi ve bunların yakın geçmişinden (yalnızca bu dört değişkenden türetilen özellikler) kestirir. Toprak sensörü değeri ve takvim özelliği girdi değildir; `zone_id` yalnızca birleşik deneyde vardır.

- **Bölme:** her hedef kendi geçerli satırlarında kronolojik %70 / %15 / %15 (aralarında 24 saat ambargo).
- **Ayar:** her algoritma doğrulama MAE'sine göre ayarlanır (`random_state=42`).
- **Özellik seçimi:** doğrulama kümesinde permütasyon önemi → en az önemli özellikten başlayarak geriye doğru eleme; eleme, doğrulama MAE ≤ 1.01 × tam küme MAE olduğu sürece sürer ve bu sınırı bozan ilk elemede durur. Seçilen küme kısa bir yeniden ayardan sonra tüm eğitim satırlarıyla yeniden eğitilir. Orijinal özellikler seçilir (PCA yok).
- **Test:** yalnızca son indirgenmiş model, tek sefer (`evaluate_test`).
- **Taban:** bölge başına eğitim ortalaması.

- **SVR:** arama ve eleme adımları eğitim satırlarının düzenli aralıklı alt örneğiyle yapılır; son model tüm satırlarla eğitilir.

## 2. Hedef ve deney başına en iyi algoritma

En iyi algoritma yalnızca **doğrulama MAE**'sine göre seçilir; test sütunları seçimde kullanılmaz.

| Hedef | Deney | En iyi algoritma | Özellik | Doğr. MAE (indirgenmiş) | Doğr. MAE (tam) | Taban MAE | Tabana göre % | Test MAE | Test taban MAE |
|---|---|---|---|---|---|---|---|---|---|
| Toprak Nemi (%) | zone_1 | XGBoost | 14/17 | 0.426 | 0.608 | 17.754 | 97.6 | 1.991 | 18.619 |
| Toprak Nemi (%) | zone_2 | Karar Ağacı | 17/17 | 0.433 | 0.433 | 13.617 | 96.8 | 0.841 | 14.119 |
| Toprak Nemi (%) | zone_4 | XGBoost | 16/17 | 4.422 | 5.062 | 14.544 | 69.6 | 4.135 | 25.111 |
| Toprak Nemi (%) | zone_5 | Destek Vektör Regresyonu (SVR) | 16/17 | 23.143 | 23.206 | 27.586 | 16.1 | 27.215 | 65.699 |
| Toprak Nemi (%) | combined_all_zones | CatBoost | 18/18 | 7.014 | 7.014 | 15.872 | 55.8 | 18.357 | 31.936 |
| Toprak Sıcaklığı 0-7 cm (°C) | zone_1 | XGBoost | 15/17 | 0.734 | 0.770 | 3.768 | 80.5 | 0.748 | 4.561 |
| Toprak Sıcaklığı 0-7 cm (°C) | zone_2 | Rastgele Orman | 3/17 | 0.760 | 0.786 | 3.840 | 80.2 | 0.726 | 4.057 |
| Toprak Sıcaklığı 0-7 cm (°C) | zone_4 | Rastgele Orman | 3/17 | 0.754 | 0.883 | 4.072 | 81.5 | 0.807 | 4.353 |
| Toprak Sıcaklığı 0-7 cm (°C) | zone_5 | XGBoost | 17/17 | 0.732 | 0.732 | 3.957 | 81.5 | 0.833 | 3.957 |
| Toprak Sıcaklığı 0-7 cm (°C) | combined_all_zones | XGBoost | 18/18 | 0.698 | 0.698 | 4.143 | 83.2 | 0.846 | 4.066 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_1 | CatBoost | 16/17 | 0.597 | 0.652 | 0.878 | 31.9 | 1.186 | 0.839 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_2 | CatBoost | 17/17 | 0.776 | 0.776 | 1.991 | 61.0 | 1.229 | 1.635 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_4 | CatBoost | 15/17 | 0.559 | 0.566 | 0.753 | 25.8 | 1.020 | 0.581 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_5 | CatBoost | 17/17 | 1.094 | 1.094 | 2.518 | 56.6 | 1.353 | 2.273 |
| Toprak Sıcaklığı 7-18 cm (°C) | combined_all_zones | CatBoost | 18/18 | 0.937 | 0.937 | 1.682 | 44.3 | 1.443 | 1.632 |
| EC | zone_1 | Karar Ağacı | 16/17 | 6.724 | 7.370 | 143.373 | 95.3 | 28.974 | 155.156 |
| EC | zone_2 | Rastgele Orman | 7/17 | 12.667 | 13.851 | 155.934 | 91.9 | 30.222 | 173.290 |
| EC | zone_4 | XGBoost | 17/17 | 43.531 | 43.531 | 62.829 | 30.7 | 85.721 | 142.531 |
| EC | zone_5 | CatBoost | 16/17 | 11.860 | 12.383 | 28.467 | 58.3 | 89.096 | 110.038 |
| EC | combined_all_zones | Destek Vektör Regresyonu (SVR) | 18/18 | 42.449 | 42.449 | 104.027 | 59.2 | 50.451 | 111.246 |
| pH | zone_1 | Rastgele Orman | 16/17 | 0.074 | 0.074 | 0.639 | 88.5 | 0.175 | 0.775 |
| pH | zone_2 | Doğrusal Regresyon | 2/17 | 0.108 | 0.182 | 0.581 | 81.4 | 0.247 | 0.557 |
| pH | zone_4 | XGBoost | 4/17 | 0.087 | 0.098 | 0.265 | 67.2 | 0.170 | 0.134 |
| pH | zone_5 | Rastgele Orman | 2/17 | 0.332 | 0.343 | 0.414 | 19.8 | 0.195 | 0.164 |
| pH | combined_all_zones | CatBoost | 18/18 | 0.187 | 0.187 | 0.462 | 59.5 | 0.395 | 0.327 |


## 3. Seçilen özellikler

| Hedef | Ort. seçilen özellik | Ort. aday özellik | En sık seçilen özellikler (model sayısı) |
|---|---|---|---|
| Toprak Nemi (%) | 12.6 | 17.2 | weather_humidity (29/30), weather_temp (28/30), hours_since_last_irrigation (27/30), irr_min_past_24h (23/30), rain_sum_past_6h (23/30), rain_sum_past_24h (22/30), hours_since_last_rain (21/30), humidity_roll_mean_3h (21/30) |
| Toprak Sıcaklığı 0-7 cm (°C) | 12.8 | 17.2 | weather_temp (30/30), humidity_roll_mean_3h (28/30), temp_roll_mean_3h (27/30), weather_humidity (24/30), hours_since_last_rain (23/30), hours_since_last_irrigation (22/30), rain_sum_past_6h (22/30), weather_rain (22/30) |
| Toprak Sıcaklığı 7-18 cm (°C) | 12.8 | 17.2 | weather_temp (29/30), weather_humidity (25/30), humidity_roll_mean_24h (24/30), temp_roll_mean_3h (24/30), humidity_roll_mean_3h (23/30), temp_roll_mean_24h (23/30), hours_since_last_irrigation (22/30), irr_min_past_24h (22/30) |
| EC | 14.7 | 17.2 | hours_since_last_irrigation (29/30), humidity_roll_mean_3h (29/30), temp_roll_mean_3h (29/30), humidity_roll_mean_24h (28/30), temp_roll_mean_24h (28/30), weather_temp (28/30), rain_sum_past_24h (27/30), weather_humidity (27/30) |
| pH | 13.8 | 17.2 | hours_since_last_irrigation (29/30), humidity_roll_mean_24h (28/30), rain_sum_past_24h (25/30), temp_roll_mean_24h (25/30), weather_rain (25/30), humidity_roll_mean_3h (24/30), irr_min_past_1h (24/30), irr_min_past_24h (24/30) |


## 4. Tabanı geçemeyen modeller

13 modelin doğrulama MAE'si taban ortalamadan daha iyi değildir (bunlara güvenilmemelidir):

| Hedef | Deney | Algoritma | Doğr. MAE | Taban MAE |
|---|---|---|---|---|
| Toprak Sıcaklığı 7-18 cm (°C) | zone_1 | Doğrusal Regresyon | 2.259 | 0.878 |
| pH | zone_1 | Doğrusal Regresyon | 0.701 | 0.639 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_2 | Doğrusal Regresyon | 2.958 | 1.991 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_4 | Doğrusal Regresyon | 2.434 | 0.753 |
| pH | zone_5 | Doğrusal Regresyon | 0.503 | 0.414 |
| Toprak Sıcaklığı 7-18 cm (°C) | combined_all_zones | Doğrusal Regresyon | 2.963 | 1.682 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_4 | Karar Ağacı | 1.378 | 0.753 |
| EC | zone_4 | Karar Ağacı | 75.075 | 62.829 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_4 | Rastgele Orman | 1.082 | 0.753 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_1 | Destek Vektör Regresyonu (SVR) | 1.096 | 0.878 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_4 | Destek Vektör Regresyonu (SVR) | 1.259 | 0.753 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_1 | XGBoost | 0.977 | 0.878 |
| Toprak Sıcaklığı 7-18 cm (°C) | zone_4 | XGBoost | 1.273 | 0.753 |


## 5. Dosyalar

- `reports/phase_8/soil_state/comparison.csv`: tüm kombinasyonlar (doğrulama ve varsa test metrikleri, seçilen özellikler).
- `reports/phase_8/soil_state/<algoritma>/experiments/<deney>/<hedef>/`: `selected_features.json`, `elimination_log.csv`, `importances.csv`, `tuning_results.csv`, `val_predictions.csv`, `metrics.json`, model dosyası (`model.joblib` git dışıdır; `python -m src.models.soil_state.restore` ile yeniden üretilir, CatBoost `model.cbm` olarak saklanır).
