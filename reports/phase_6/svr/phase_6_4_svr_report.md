# Faz 6.4 — Destek Vektör Regresyonu (SVR) Raporu

## 1. Kapsam ve Kurallar
- **Algoritma:** `sklearn.svm.SVR`
- **Hedef Değişken:** `target_sm_24h_point` (24 saat sonraki noktasal toprak nemi, %)
- **Deneyler (Yalnızca EC Dahil 5 Deney):** `zone_1_with_ec`, `zone_2_with_ec`, `zone_4_with_ec`, `zone_5_with_ec`, `combined_all_zones_with_ec`
- **Ön İşleme:** Yalnızca eğitim verisi üzerinde `SimpleImputer(strategy="median")` + `StandardScaler()` (sayısal özellikler) ve `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` (`zone_id`, Birleşik Modelde).
- **Model Seçim Ölçütü:** Doğrulama **MAE (`val_mae`)** — test veri seti hiçbir aşamada kullanılmamıştır.

## 2. Hiperparametre Arama Stratejisi ve Çalışma Süresi
`sklearn.svm.SVR` eğitim örnek sayısına göre $O(n^2 \text{--} n^3)$ karmaşıklığa sahip olduğundan (`combined_all_zones_with_ec` için 26.742 satırda tek uyum ~14–37 sn), `linear` ve `rbf` çekirdeklerini kapsayan kontrollü 12 konfigürasyonluk bir arama uzayı kullanılmıştır.

## 3. Doğrulama Sonuçları (5 Deney)
| Deney | Çekirdek | C | epsilon | Destek Vektörü (%) | Süre (sn) | Doğrulama MAE (%) | Doğrulama MSE | Doğrulama RMSE (%) | Doğrulama R² |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | `linear` | 1.0 | 0.1 | %84,93 | 12,53 | **0,4072** | 0,4319 | **0,6572** | **0,0817** |
| `zone_2_with_ec` | `linear` | 0.1 | 0.1 | %83,26 | 18,97 | 0,3791 | 0,3859 | 0,6212 | -0,4578 |
| `zone_4_with_ec` | `linear` | 1.0 | 0.5 | %82,08 | 28,27 | 10,6864 | 118,0397 | 10,8646 | -16,2361 |
| `zone_5_with_ec` | `linear` | 0.1 | 0.1 | %95,54 | 24,10 | **27,0579** | 1013,0976 | **31,8292** | **-1,1665** |
| `combined_all_zones_with_ec` | `linear` | 0.1 | 0.1 | %89,76 | 351,18 | 3,8543 | 41,5706 | 6,4475 | 0,9321 |

## 4. Dört Algoritma Karşılaştırması (LR, DT, RF, SVR)
- **Birleşik Model (`combined_all_zones_with_ec`):** SVR (`MAE = %3,8543`, `RMSE = %6,4475`, `R² = 0,9321`), Linear Regression'ı (`MAE = %5,2198`, `R² = 0,8965`) belirgin biçimde geride bırakmış; Decision Tree (`MAE = %3,5451`, `R² = 0,9389`) ve Random Forest (`MAE = %3,5495`, `R² = 0,9380`) ile rekabetçi düzeyde kalmıştır.
- **Bölge 1 ve Bölge 5:** SVR, her iki bölgede de dört algoritma arasındaki en düşük MAE ve RMSE değerlerini elde etmiştir.
