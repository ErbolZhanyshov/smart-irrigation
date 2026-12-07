# Veri Temizleme ve Eksik Değer İşleme Özeti (Data Cleaning & Missing Value Treatment)

**Yedek:** `data/backup/processed_before_cleaning/` (herhangi bir değişiklik yapılmadan önce oluşturulmuştur).  
**Girdi:** `data/processed/zone_{1,2,4,5}_cleaned.csv` (değiştirilmeden korunmuştur).  
**Çıktı:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv`.  
**Ham veriler:** `data/raw/` MD5 sağlama toplamları ile değişmediği doğrulanmıştır. Bölge 3 arşivde tutulmaya devam etmektedir (`data/archive/excluded_zone_3/`).  
**Betik:** [clean_processed_datasets.py](file:///Users/bozui/smart-irrigation/src/preprocessing/clean_processed_datasets.py)  
**Denetim Günlüğü (Audit Log):** [data_cleaning_log.csv](file:///Users/bozui/smart-irrigation/reports/data_cleaning_log.csv) (`6.832` toplam kayıt).  
**Grafikler:** `reports/figures/data_cleaning/` (`zone5_ph_before_after.png`, `missing_counts_before_after.png`, `quality_flags_breakdown.png`).

---

## 1. Şüpheli Sensör Okumalarının İncelenmesi

### Bölge 1 – Toprak Nemi (`81` adet > 20 puan ani sıçrama)
- **Kanıt:** ≤ 20 dk aralıktaki `118` ani değişimin `33`'ü sulama, `6`'sı yağış ile çakışmaktadır; `81`'i ise doğrudan sulama/yağış anına denk gelmemektedir. İncelemede bu `81` olayın **0'ının tek noktalı sıçrama (spike)** olduğu, **81'inin de kalıcı seviye değişimi** olduğu ve `25`'inde `water_vol_past_4h > 0` bulunduğu görülmüştür.
- **Karar:** **81 kaydın tamamı korunmuştur.** Bunlar tekil sensör hatası değil, gerçek ıslanma/kuruma adımlarıdır.

### Bölge 5 – EC (`144` adet > 100 ani değişim)
- **Kanıt:** `27`'si sulama, `40`'ı yağış, `65`'i `water_vol_past_4h > 0` ile birliktedir; `132` kalıcı değişim ve `12` sönümlenen tepe noktası (gübreleme/sulama döngüsü) mevcuttur; `24`'ünde eşzamanlı `pH > 0,3` değişimi vardır.
- **Karar:** **Makul EC değişimleri korunmuştur.** Onaylanmış sensör arıza dönemleri (`31` bozuk çerçeve + `2.326` uzun sıfır kesintisi) `NaN` (`ec_flag=1`) olarak tutulmuştur.

### Bölge 5 – Toprak Nemi (`441` NaN + `5` sıfır)
- **Kanıt:** `441` kayıt önceki adımda `NaN` yapılmıştır. Kalan `5` adet `0,0` kaydının (`2025-09-16` – `2025-09-19`) tamamı hemen öncesinde ve sonrasında `%1–2` toprak nemi okumalarıyla çevrilidir (`1,0 → 1,0 → 0,0 → 1,0 → 1,0`).
- **Karar:** **5 `0,0` kaydı makul kuru toprak ölçümü olarak korunmuş** ve `soil_moisture_flag=3`, `sm_zero_kept_flag=1` ile işaretlenmiştir.

### Bölge 4 – Toprak Nemi (`260` adet %100 kaydı)
- **Kanıt:** `49` günde gözlemlenmiştir; `155`'i yağış, sulama veya `water_vol_past_4h > 0` ile çakışmakta ve değerler %100'e pürüzsüz yaklaşmaktadır (`99,4–99,92 → 100,0`).
- **Karar:** **260 kaydın tamamı korunmuştur** (fiziksel doygunluk / sensör üst sınırı).

---

## 2. Düzeltmeler ve Eksik Değer Politikası

| Bölge | Sütun | İşlem | Sayı | Açıklama |
|---|---|---|---:|---|
| 5 | `ph` | `NaN` yapıldı (`ph_flag=1`) | 2 (toplam 33) | `2025-07-02 23:40` (`0,005814`) ve `23:50` (`0,011628`). Çok günlük boşluk yanındaki artık enterpolasyon hatası; enterpole edilmedi. |
| 5 | `ph` | Korundu ve bayraklandı (`ph_flag=3`) | 12 | Yüksek EC ile çakışan `pH 3,0–3,4` (olası gübreleme/asit dozlama). |
| 2 | `ec` | Korundu ve bayraklandı (`ec_flag=3`) | 55 | Kısa `EC == 0` serileri (< 6 ardışık kayıt) korundu; `3.927` uzun sıfır kesintisi `NaN` (`ec_flag=1`) kaldı. |
| 5 | `soil_moisture` | Korundu ve bayraklandı (`soil_moisture_flag=3`) | 5 | Makul kuru toprak `0,0` okumaları; `441` arıza/kesinti kaydı `NaN` (`soil_moisture_flag=1`) kaldı. |
| 2 | `ph` | Kısa boşluk enterpolasyonu (`ph_flag=2`) | 1 | `2025-03-03 11:20` (≤ 30 dk boşlukta önceki tekil `pH 3,0` aykırı değeri). |

- **Kısa boşluklar (≤ 30 dk):** Yalnızca `1` değer (Bölge 2 `ph`) zaman tabanlı doğrusal enterpolasyona uygundu. Toprak nemi, yağış/sulama içerebilecek boşluklarda otomatik enterpole edilmez.
- **Uzun boşluklar (> 30 dk):** `NaN` bırakıldı (`long_missing_period_flag=1`). İleri/geri doldurma (ffill/bfill) veya tam veri seti üzerinden Medyan/KNN ataması (Imputation) yapılmadı.
- **Hava durumu değişkenleri:** Eşleşen zaman damgalarında bölgeler arasında özdeştir (ortak kaynak).

---

## 3. Kalite Bayrakları (Quality Flags)
- `ec_flag`, `ph_flag`, `soil_moisture_flag`: `0` = Orijinal geçerli ölçüm, `1` = Onaylanmış hatalı ölçüm (`NaN`), `2` = Kısa boşluk enterpolasyonu (≤ 30 dk), `3` = Şüpheli ancak korunmuş ölçüm.
- `ec_zero_kept_flag`, `sm_zero_kept_flag`: Korunan sıfırlar için `1`.
- `long_missing_period_flag`: `gap_prev_min > 30` veya ≥ 6 ardışık `NaN` kesintisi için `1`.

---

## 4. Öncesi/Sonrası İstatistikler ve Doğrulama
- **Satır sayıları (değişmedi):** Bölge 1: `9.531`, Bölge 2: `11.929`, Bölge 4: `12.676`, Bölge 5: `11.814`.
- **Değişen istatistikler:** Yalnızca Bölge 5 `ph` değişti (`31 → 33` eksik; `min: 0,0058 → 3,0000`, `ortalama: 4,9864 → 4,9872`, `std: 0,4864 → 0,4821`, `medyan: 5,0` sabit).
- **Veri sızıntısı (Data Leakage) kontrolü:** Temiz dosyalarda gelecekten türetilmiş sütun yoktur; global istatistiklerle doldurma yapılmamıştır.
- **Testler:** `pytest -v tests` → **32/32 test geçti**.
