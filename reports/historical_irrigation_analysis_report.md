# Geçmiş Veri Analizi Modülü Uygulama ve Doğrulama Raporu

Bu rapor, Akıllı Sulama Sistemi web uygulamasına eklenen **Geçmiş Veri Analizi** (`📅 Geçmiş Veri Analizi`) özelliğinin mimarisini, API uç noktalarını, gerçek veri seti kullanımını, hesaplama formüllerini, örnek analiz sonuçlarını, bilimsel sınırlamalarını ve test sonuçlarını belgelemektedir.

---

## 1. Mimari ve Bileşenler

- **Arka Uç Servisi (`src/services/historical_analysis.py`):**
  - `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` dosyalarını doğrudan diskten okur; mock veri veya sabit örnek sonuç kullanmaz.
  - Günlük $ET_0$ hesabı için `src/irrigation/eto_calculator.py` (`calculate_daily_eto_from_10min`, `min_observations_per_day=120`) fonksiyonunu yeniden kullanır.
  - Günlük $ET_c$ hesabı için `src/irrigation/crop_water_requirement.py` (`calculate_etc`, `get_crop_stage_kc`) üzerinden `data/reference/crop_coefficients.json` dosyasını okur.
  - İsteğe bağlı sızıntısız 24 saatlik ML karşılaştırması için `app/services/ml_service.py` (`predict_simulator`) fonksiyonunu çağırır.
- **FastAPI Uç Noktaları (`app/main.py`):**
  - `GET /historical`: Geçmiş Veri Analizi sayfasını sunar.
  - `GET /api/historical/zones`: 4 sulama bölgesini (`zone_1`, `zone_2`, `zone_4`, `zone_5`), satır sayılarını ve geçerli tarih aralıklarını döndürür.
  - `GET /api/historical/available-dates?zone=zone_1`: Seçili bölgenin günlük gözlem sayılarını ve $ET_0$ uygunluk durumunu döndürür.
  - `POST /api/historical/analyze`: Seçili bölge, tarih aralığı, ürün, gelişim dönemi, isteğe bağlı `selected_kc` ve ML modeli için tam tarihsel analiz döndürür.
- **Ön Yüz (`app/templates/index.html`, `app/static/js/eda.js`, `app/static/js/historical.js`):**
  - Yan menüye `📅 Geçmiş Veri Analizi` sekmesi eklendi.
  - Bölge seçimi tarih aralığını dinamik olarak kısıtlar; ürün/$K_c$ verileri dinamik yüklenir (`blueberry` seçilirse uyarı verilir ve hesaplama engellenir; `tomato.end` aralığı korunur).
  - Sonuçlarda 6 özet KPI kartı, ML performans özeti (`MAE`, `RMSE`, `R²`), 4 etkileşimli Chart.js grafiği, günlük analiz tablosu ve bilimsel açıklama kartları sunulur.

---

## 2. Kullanılan Formüller ve Veri Kuralları

1. **Günlük $ET_0$:** FAO-56 Penman-Monteith günlük denklemi (`eto_calculator.py`); yalnızca `≥ 120/144` geçerli 10 dakikalık gözleme sahip günlerde hesaplanır, eksik günler `unavailable` olarak işaretlenir ve toplamda `0` sayılmaz.
2. **Günlük $ET_c$:** $ET_c = ET_0 \times K_c$ ($\text{mm/gün} \equiv \text{L/m}^2/\text{gün}$).
3. **Günlük Yağış (ERA5 İnterpolasyon Düzeltmesi):** `weather_rain` sütunu saatlik yağışın (`mm/saat`) 10 dakikalık ızgaraya enterpole edilmiş hali olduğundan:
   $$\text{daily\_rainfall\_mm} = \overline{\text{weather\_rain}} \times 24$$
4. **Toprak Nemi ve ML Karşılaştırması:**
   - Toprak nemi (`0–100`) göreceli sensör okumasıdır; hacimsel su içeriği değildir ve litreye/mm'ye dönüştürülmez.
   - ML tahmini için her gün `12:00`'ye en yakın anlık gözlem alınır (gelecek verisi sızıntısı yoktur) ve veri setinde `ts + 24h` gerçek nemi varsa karşılaştırma yapılır.

---

## 3. Gerçek Tarihsel Kayıtlarla Örnek Analiz (`zone_1`, `2025-07-24` – `2025-07-28`, `tomato`, `mid`)

- **Dönem:** 5 takvim günü $\rightarrow$ **3 geçerli gün** (`2025-07-24`, `2025-07-27`, `2025-07-28`), **2 yetersiz gün** (`2025-07-25`, `2025-07-26`, `< 120` gözlem).
- **Dönem $ET_0$ Toplamı (geçerli günler):** `18.08 mm`
- **Dönem $ET_c$ Toplamı ($K_c = 1.15$):** `20.79 mm` *(bitki su tüketimi; kesin sulama hacmi değildir)*
- **Dönem Yağış Toplamı:** `0.10 mm`
- **Toprak Nemi (641 gözlem):** Ortalama `%24.20`, Min `%11.00`, Maks `%25.00`, Eğilim `-1.26` puan
- **CatBoost 24s ML Karşılaştırması (`5` örnek):** `MAE = 0.616%`, `RMSE = 0.8441%` *(örnek: `2025-07-24 12:00` mevcut `%25.00`, ML tahmini `%26.69`, `2025-07-25 12:00` gerçek `%25.00`)*.

---

## 4. Bilimsel Sınırlamalar

- $ET_c$ tahmini bitki su tüketimidir; kök derinliği, tarla kapasitesi, solma noktası, etkili yağış katsayısı ve sulama randımanı olmadan kesin sulama litresi hesaplanamaz.
- Bölgelerdeki takvim günlerinin `%70–80`'i `120` gözlemin altında olduğundan dönem toplamları yalnızca geçerli günleri kapsar.
- `blueberry` için doğrulanmış $K_c$ bulunmadığından Bölge 5'te $ET_c$ hesaplanamaz.

---

## 5. Test Sonuçları

- **JS Sözdizimi:** `node --check app/static/js/historical.js` $\rightarrow$ `JS syntax OK`
- **Tam Test Paketi:**
  `.venv/bin/python -m pytest tests/test_historical_analysis.py tests/test_web_irrigation.py tests/test_irrigation_recommendation.py tests/test_crop_water_requirement.py tests/test_weather_forecast.py tests/test_eto_calculator.py tests/test_crop_coefficients.py tests/test_web_ml_simulator.py tests/test_web_eda.py tests/test_cleaned_data.py -v`
  - **Sonuç:** **74 passed, 0 failed** (`1.74s`)
