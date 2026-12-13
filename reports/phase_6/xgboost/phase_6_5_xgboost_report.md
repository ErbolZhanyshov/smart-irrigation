# Faz 6.5 — XGBoost Regresyon (Extreme Gradient Boosting) Raporu

## 1. Kapsam ve Metodoloji
- **Algoritma:** `xgboost.XGBRegressor` (`tree_method="hist"`, `random_state=42`)
- **Hedef Değişken:** `target_sm_24h_point` (24 saat sonraki noktasal toprak nemi, %)
- **Deneyler (Yalnızca EC Dahil 5 Deney):** `zone_1_with_ec`, `zone_2_with_ec`, `zone_4_with_ec`, `zone_5_with_ec`, `combined_all_zones_with_ec`
- **Ön İşleme:** Yalnızca eğitim verisi üzerinde `SimpleImputer(strategy="median")` (sayısal özellikler) ve `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` (`zone_id`, Birleşik Modelde). Ağaç tabanlı boosting modeli olduğu için ölçeklendirme (`StandardScaler`) uygulanmamıştır.
- **Model Seçim Ölçütü:** Doğrulama **MAE (`val_mae`)** — `test.csv` hiçbir aşamada kullanılmamıştır.

## 2. Hiperparametre Arama ve Çalışma Süresi
`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha` ve `reg_lambda` parametrelerini kapsayan **36 konfigürasyonluk** kontrollü bir arama uzayı kullanılmıştır. Histogram tabanlı (`hist`) ağaç oluşturma sayesinde tüm 5 deneyin 36 konfigürasyonluk araması toplam **57,2 saniyede** tamamlanmıştır.

## 3. Doğrulama Sonuçları (5 Deney)
| Deney | Seçilen Hiperparametreler | Eğitim / Tahmin (sn) | Doğrulama MAE (%) | Doğrulama MSE | Doğrulama RMSE (%) | Doğrulama R² |
|---|---|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | `n=400, depth=5, lr=0.08, sub=1.0, col=0.8, mcw=5, α=0.1, λ=1.0` | 0,4564 / 0,00155 | 0,4727 | 0,5723 | 0,7565 | -0,2166 |
| `zone_2_with_ec` | `n=400, depth=5, lr=0.03, sub=0.8, col=0.8, mcw=5, α=0.1, λ=1.0` | 0,5788 / 0,00194 | 0,2775 | 0,3361 | 0,5797 | -0,2696 |
| `zone_4_with_ec` | `n=200, depth=3, lr=0.08, sub=0.8, col=0.8, mcw=1, α=0.1, λ=1.0` | 0,1656 / 0,00153 | 13,1868 | 185,7555 | 13,6292 | -26,1240 |
| `zone_5_with_ec` | `n=200, depth=3, lr=0.08, sub=1.0, col=0.8, mcw=5, α=0.1, λ=1.0` | 0,1575 / 0,00146 | 29,7257 | 1263,3550 | 35,5437 | -1,7016 |
| `combined_all_zones_with_ec` | `n=200, depth=3, lr=0.05, sub=0.9, col=1.0, mcw=5, α=0.0, λ=5.0` | 0,2516 / 0,00358 | **3,1938** | **24,5881** | **4,9586** | **0,9599** |

## 4. Beş Algoritma Karşılaştırması (LR, DT, RF, SVR, XGBoost)
- **Birleşik Model (`combined_all_zones_with_ec`):** XGBoost, **MAE = %3,1938**, **RMSE = %4,9586** ve **R² = 0,9599** ile önceki tüm algoritmaları (DT: %3,5451 / 0,9389; RF: %3,5495 / 0,9380; SVR: %3,8543 / 0,9321; LR: %5,2198 / 0,8965) belirgin biçimde geride bırakarak en iyi Birleşik Model performansını elde etmiştir.
- **Sınırlamalar:** Tekil Bölge 4 ve Bölge 5'te doğrulama dönemindeki mevsimsel kuruma nedeniyle ağaç tabanlı tüm modeller gibi XGBoost da eğitim aralığı dışına ekstrapolasyon yapmakta zorlanmaktadır. Özellik önem skorları yalnızca model içi bölme katkısını yansıtır ve nedensellik kurmaz.
