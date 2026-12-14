# Faz 7 — LSTM Derin Öğrenme Regresyon Raporu

## 1. Kapsam ve Dizi Hazırlama Metodolojisi
- **Algoritma:** PyTorch `LSTMRegressor` (`torch==2.8.0`, `nn.L1Loss()`, Adam, `random_seed=42`)
- **Hedef Değişken:** `target_sm_24h_point` (24 saat sonraki noktasal toprak nemi, %)
- **Deneyler (Yalnızca EC Dahil 5 Deney):** `zone_1_with_ec`, `zone_2_with_ec`, `zone_4_with_ec`, `zone_5_with_ec`, `combined_all_zones_with_ec`
- **Zaman Damgası Frekansı ve Boşluk Reddi:** Veri setindeki temel örnekleme aralığı **10 dakikadır** (`6` gözlem ≈ 1 saat, `12` gözlem ≈ 2 saat, `24` gözlem ≈ 4 saat; 24 gözlem 24 saat değildir). `src/data/lstm_sequence.py` her bölgeyi ayrı gruplayıp zaman damgalarını doğrulamakta, adım boşluğu `> 30 dk` veya toplam pencere süresi `(lookback - 1) * 15 dk` üzerinde olan dizileri interpolasyon yapmadan reddetmektedir.
- **Sızıntı Önleme:** Tüm özellik doldurma (`SimpleImputer`), ölçeklendirme (`StandardScaler`), `OneHotEncoder` ve hedef ölçeklendirme (`StandardScaler`) **yalnızca eğitim verisi (`train.csv`)** üzerinde fit edilmiştir. Eğitim dizileri yalnızca `train.csv`'den, doğrulama dizileri yalnızca `val.csv`'den üretilmiş ve 24 saatlik ambargo korunmuştur.

## 2. Seçilen Hiperparametreler, Dizi Sayıları ve Doğrulama Sonuçları
| Deney | Lookback | Gizli Birim / LR | En İyi Epoch / Toplam | Eğitim / Doğrulama Dizisi | Reddedilen Boşluk (Eğt / Doğ) | Süre (sn) | Doğrulama MAE (%) | Doğrulama MSE | Doğrulama RMSE (%) | Doğrulama R² |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | 12 | h=64, lr=0.003 | 5 / 13 | 4.241 / 1.018 | 1.223 / 0 | 1,504 | **0,3468** | **0,3594** | **0,5995** | **0,2233** |
| `zone_2_with_ec` | 24 | h=32, lr=0.001 | 1 / 9 | 4.884 / 1.256 | 1.946 / 46 | 1,283 | 0,2166 | 0,3080 | **0,5550** | **-0,1039** |
| `zone_4_with_ec` | 12 | h=32, lr=0.003 | 2 / 10 | 5.844 / 1.440 | 1.674 / 18 | 0,982 | 10,8818 | 122,7198 | 11,0779 | -17,8441 |
| `zone_5_with_ec` | 12 | h=64, lr=0.003 | 8 / 16 | 5.235 / 1.277 | 1.637 / 52 | 2,228 | 30,0155 | 1238,4384 | 35,1915 | -1,8001 |
| `combined_all_zones_with_ec` | 24 | h=64, lr=0.003 | 11 / 19 | 18.529 / 4.968 | 8.121 / 107 | 11,745 | 4,9087 | 51,9433 | 7,2072 | 0,9155 |

## 3. Yedi Algoritmalı Ortak-Örnek Karşılaştırması
Dizi penceresi ve boşluk reddi nedeniyle LSTM doğrulama örnek sayısı önceki modellerden biraz daha azdır (`combined_all_zones_with_ec` için 5.167 yerine **4.968** ortak örnek, **199** örnek hariç tutulmuştur). Adil karşılaştırma için tüm yedi algoritma ortak `(ts, zone_id)` örnekleri üzerinde yeniden hesaplanmıştır (`seven_models_common_samples_comparison.csv`):
- **Birleşik Model (4.968 ortak örnek):** CatBoost (`MAE=3,0393, R²=0,9595`) ve XGBoost (`MAE=3,1645, R²=0,9612`) en yüksek performansı sergilerken; LSTM (`MAE=4,9087, RMSE=7,2072, R²=0,9155`) Linear Regression'ı (`MAE=5,2733, RMSE=8,0407, R²=0,8948`) geride bırakmıştır.
- **Bölge 1 (1.018 ortak örnek):** LSTM, **MAE = %0,3468**, **RMSE = %0,5995**, **R² = 0,2233** ile yedi algoritmanın tamamı arasında birinci olmuştur.
- **Bölge 2 (1.256 ortak örnek):** LSTM, **RMSE = %0,5550** ve **R² = -0,1039** ile yedi algoritma arasında en düşük RMSE'yi elde etmiştir.
