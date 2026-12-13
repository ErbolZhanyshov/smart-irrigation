# Faz 6.6 — CatBoost Regresyon (Categorical Boosting) Raporu

## 1. Kapsam ve Metodolojik Farklılık
- **Algoritma:** `catboost.CatBoostRegressor` (`random_seed=42`, `nan_mode="Min"`)
- **Hedef Değişken:** `target_sm_24h_point` (24 saat sonraki noktasal toprak nemi, %)
- **Deneyler (Yalnızca EC Dahil 5 Deney):** `zone_1_with_ec`, `zone_2_with_ec`, `zone_4_with_ec`, `zone_5_with_ec`, `combined_all_zones_with_ec`
- **Önceki Fazlardan Metodolojik Fark:** Önceki ağaç modellerinde (DT, RF, XGBoost) `SimpleImputer(strategy="median")` ve `OneHotEncoder` kullanılmışken, CatBoost'ta harici kodlama ve doldurma yerine **yerel kategorik özellik desteği** (`cat_features=["zone_id"]`, Birleşik Modelde sıralı hedef istatistikleri) ve **yerel eksik değer işleme** (`nan_mode="Min"`) kullanılmıştır. Simetrik (oblivious) ağaç yapısı ölçeklemeden bağımsız olduğu için `StandardScaler` uygulanmamıştır.
- **Model Seçim Ölçütü:** Doğrulama **MAE (`val_mae`)** — `test.csv` hiçbir aşamada kullanılmamıştır.

## 2. Hiperparametre Arama ve Çalışma Süresi
`iterations`, `depth`, `learning_rate`, `l2_leaf_reg` ve `loss_function` (`RMSE`, `MAE`) parametrelerini kapsayan **24 konfigürasyonluk** kontrollü arama uzayı kullanılmıştır.

## 3. Doğrulama Sonuçları (5 Deney)
| Deney | Seçilen Hiperparametreler | Eğitim / Tahmin (sn) | Doğrulama MAE (%) | Doğrulama MSE | Doğrulama RMSE (%) | Doğrulama R² |
|---|---|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | `iter=400, depth=4, lr=0.05, l2=3.0, loss=MAE` | 0,2597 / 0,00065 | 0,4740 | 0,5748 | 0,7582 | -0,2220 |
| `zone_2_with_ec` | `iter=400, depth=4, lr=0.05, l2=3.0, loss=MAE` | 0,2950 / 0,00063 | 0,2251 | 0,3139 | 0,5603 | -0,1859 |
| `zone_4_with_ec` | `iter=400, depth=4, lr=0.05, l2=3.0, loss=MAE` | 0,3096 / 0,00072 | 12,4487 | 164,7107 | 12,8340 | -23,0510 |
| `zone_5_with_ec` | `iter=600, depth=4, lr=0.08, l2=5.0, loss=RMSE` | 0,3928 / 0,00070 | 28,5381 | 1166,2469 | 34,1504 | -1,4940 |
| `combined_all_zones_with_ec` | `iter=400, depth=6, lr=0.05, l2=3.0, loss=MAE` | 1,6718 / 0,00138 | **3,0466** | 24,9314 | 4,9931 | **0,9593** |

## 4. Altı Algoritma Karşılaştırması (LR, DT, RF, SVR, XGBoost, CatBoost)
- **Birleşik Model (`combined_all_zones_with_ec`):** CatBoost, **MAE = %3,0466** ile tüm altı algoritma arasında **en düşük doğrulama MAE** değerini elde etmiştir (XGBoost: %3,1938; DT: %3,5451; RF: %3,5495; SVR: %3,8543; LR: %5,2198). RMSE (%4,9931) ve R² (0,9593) açısından ise XGBoost (%4,9586 / 0,9599) ile neredeyse başa baş en üst gruptadır.
- **Sınırlamalar:** Tekil Bölge 4 ve Bölge 5'te doğrulama dönemindeki mevsimsel kuruma nedeniyle eğitim aralığı dışına ekstrapolasyon yapılamamaktadır. Özellik önem skorları yalnızca model içi bölme katkısını yansıtır ve nedensellik kurmaz.
