# Proje Sıfırlama Raporu (Project Reset Report)

## 1. Kaldırılan Dosyalar (Önceki Makine Öğrenmesi Uygulaması)
- `models/`: `best_model`, `decision_tree`, `gaussian_naive_bayes`, `k_nearest_neighbors`, `logistic_regression`, `random_forest`, `support_vector_machine` (`.joblib` dosyaları)
- `notebooks/01_data_exploration.ipynb`, `notebooks/02_model_training.ipynb`
- `reports/`: `model_comparison.csv`, `cv_scores.csv`, `feature_ablation.csv`, `sensitivity_analysis.csv`
- `src/models.py`, `src/data_loader.py` (eski veri seti ve pompa durumu sütunlarına bağlı kodlar)
- `app/main.py`, `app/static/`, `app/templates/` (eski tahmin mantığı ve web arayüzü)
- `tests/test_api.py` (eski API testleri)
- Önceden çalışma dizininde silinmiş olan `data/raw/dataset.xlsx` ve `data/raw/project_dataset.csv` dosyalarının kaldırılması Git üzerinde de işlenmiştir.

## 2. Korunan Dosyalar
`.git/`, `.venv/`, `.gitignore` (`.venv`, önbellekler, `.DS_Store` ve model dosyalarını hariç tutacak şekilde güncellendi), `requirements.txt` (yinelenen `scipy` kaldırıldı, `pytest` eklendi), `.python-version`, `README.md`, `src/__init__.py` ve dört bölgenin orijinal ham CSV dosyaları (MD5 sağlama toplamı ile değişmediği doğrulandı). Projede herhangi bir kimlik bilgisi dosyası bulunmamaktadır.

## 3. Bölge 3 (Zone 3)
`data/raw/` klasöründen çıkarılarak silinmeden `data/archive/excluded_zone_3/` dizinine taşınmıştır (`1.118` satır). Aktif veri setlerinde kullanılmamaktadır.

## 4. Satır Sayıları (8.000 Satır Sınırı Kaldırıldı)
| Bölge | Ham Satır Sayısı | İşlenmiş Satır Sayısı | Hariç Tutulan Satır |
|---|---:|---:|---:|
| 1 | 9.531 | 9.531 | 0 |
| 2 | 11.929 | 11.929 | 0 |
| 4 | 12.676 | 12.676 | 0 |
| 5 | 11.814 | 11.814 | 0 |

Tüm geçerli gözlemler kronolojik sırayla korunmuştur; herhangi bir örnekleme veya kesme uygulanmamıştır. Tamamen kullanılamaz olduğu doğrulanan hiçbir satır bulunmadığından `reports/dropped_rows_all_zones.csv` boştur. Bölgeler doğal ve farklı satır sayılarını korumaktadır.

## 5. Korunan Sütunlar
`zone_X_cleaned.csv`: `ts`, `weather_temp`, `weather_humidity`, `weather_rain`, `weather_pressure`, `weather_wind_speed`, `weather_radiation`, `soil_temperature_0-7cm`, `soil_temperature_7-18cm`, **`ec`**, **`ph`**, `soil_moisture`, `irrigation_duration_minutes`, `month`, `day`, `hour`, `day_period`, `quarter`, `water_vol_past_4h` (yalnızca geçmişe dönük, yeniden yapılandırılmış) ve kalite sütunları (`ec_flag`, `ph_flag`, `soil_moisture_flag`, `ec_zero_kept_flag`, `sm_zero_kept_flag`, `gap_prev_min`).
Gelecekten türetilen sütunlar (`target_point_24h`, `target_mean_24h`, `water_vol_to_24h`, `real_moisture_delta`) özellik dosyalarından çıkarılmış, yalnızca referans amaçlı `legacy_*` önekiyle hedef dosyalarında tutulmuştur.

## 6. Düzeltilen ve İşaretlenen Değerler (İlk Aşama)
Yalnızca fiziksel olarak imkânsız değerler `NaN` yapılmıştır; sıfırlar varsayılan olarak hata kabul edilmemiştir.
- **Bölge 1 ve 4:** İlk aşamada düzeltme gerekmedi (`0` değişiklik).
- **Bölge 2 (`ec`):** 23 Ağustos 2025 sonrası ≥ 6 ardışık tam `0` kaydı (`3.927` kayıt, en uzunu `3.423`) sensör arızası nedeniyle `NaN` yapıldı; 55 kısa sıfır kaydı korunarak bayraklandı.
- **Bölge 2 (`ph`):** Komşuları ~6 iken tek kayıtlık `pH = 3.0` değeri `NaN` yapılıp ≤ 30 dk boşluk içinde enterpolasyon (Interpolation) ile dolduruldu (`1` kayıt).
- **Bölge 5 (`ec`, `ph`, `soil_moisture`):** 11–14 Şubat bozuk sensör çerçeveleri (`31` kayıt: `EC` −32.256…+31.488, `pH` 0 veya 43–56) ve 5 Eylül sonrası uzun sıfır blokları (`EC`: `2.326`, toprak nemi: `410`) `NaN` yapıldı; `5` tekil `0.0` nem kaydı korundu.

## 7. Zaman Damgası Analizi ve Hedef Değişkenler
Örnekleme aralığı nominal 10 dakikadır (aralıkların %86–92'si tam 10 dk, %93–97'si ≤ 30 dk), ancak her bölgede 389–777 adet > 30 dk boşluk (en uzunu 14 gün) bulunmaktadır.
- **Eşleştirme toleransı:** **±10 dakika** (tek nominal örnekleme aralığı).
- **Eski sütun bulgusu:** `target_point_24h` gerçekte 24 saat değil, tam 144 **satır** kaydırmadır; `water_vol_to_24h` ise ölçülmüş değil, `sulama süresi × 1,1 L/dk` varsayımıyla yeniden yapılandırılmıştır (ana regresyon hedefi olarak uygun değildir).
- **Yeni hedefler (`zone_X_targets.csv`):** `target_sm_24h_point`, `target_sm_delta_24h`, `target_sm_24h_mean` (≥ 108 geçerli kayıt ve > 60 dk iç boşluk olmaması şartıyla) ve `irrigation_min_next_24h_UNVERIFIED`.

| Bölge | Geçerli Noktasal Hedef | Eksik Noktasal Hedef | Geçerli Ortalama Hedef | Eksik Ortalama Hedef |
|---|---:|---:|---:|---:|
| 1 | 7.822 | 1.709 | 4.852 | 4.679 |
| 2 | 9.791 | 2.138 | 7.264 | 4.665 |
| 4 | 10.756 | 1.920 | 7.694 | 4.982 |
| 5 | 9.833 | 1.981 | 6.005 | 5.809 |

## 8. Doğrulamalar
- `models/` dizininde eski model kalmamıştır (`.joblib`/`.pkl` dosyaları `.gitignore` kapsamındadır).
- Makine öğrenmesi modeli eğitilmemiştir; Bölge 3 arşivdedir; ham CSV dosyaları değişmemiştir.
