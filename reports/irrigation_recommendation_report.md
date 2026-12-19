# Sulama Önerisi ve Ön Su Dengesi Modülü Raporu

Bu rapor, Akıllı Sulama Sistemi için geliştirilen `src/irrigation/irrigation_recommendation.py` modülünün şeffaf 24 saatlik ön su dengesi hesabını, mevcut toprak nemi eşiklerinin anlamını, ML tahminleriyle birleşimini ve bilimsel sınırlamalarını belgelemektedir. Mevcut ML modellerine, eğitim hatlarına, veri setlerine, ön yüze veya API uç noktalarına dokunulmamıştır.

---

## 1. Mevcut Toprak Nemi Eşikleri ve Veri Seti Bulguları

Proje arayüzünde (`app/templates/index.html`, `app/static/js/ml.js`) ve `reports/manual_prediction_simulator_report.md` dosyasında tanımlı eşikler incelenmiştir:

- **Alt Referans Eşiği:** `%30` (`sim-thresh-low`)
- **Üst Referans Eşiği:** `%70` (`sim-thresh-high`)
- **Anlamı:** Bu eşikler, kalibre edilmiş agronomik tarla kapasitesi veya solma noktası **değildir**; simülatörde ML modelinin 24 saat sonraki toprak nemi tahminini yorumlamak için kullanılan **gösterim amaçlı karar-destek referans eşikleridir**.
- **Veri Setindeki Sensör Okumaları:** `zone_{1,2,4,5}_cleaned.csv` içindeki `soil_moisture` değerleri `0–100` arasında göreceli sensör okumalarıdır (ör. Bölge 1 medyan `%23`, Bölge 4 medyan `%80`).
- **Kritik Sınırlama:** Projede fiziksel toprak su tutma kapasitesi (tarla kapasitesi, solma noktası, etkili kök derinliği) ve sensör kalibrasyon eğrileri mevcut olmadığı için göreceli `0–100` sensör okumaları **doğrudan litreye veya mm'ye dönüştürülmez** ve kesin toprak su depolama açığı hesaplanamaz (`soil_storage_deficit_available: false`).

---

## 2. Şeffaf 24 Saatlik Ön Su Dengesi Hesabı

Modül aşağıdaki adımları açıkça ayırarak hesaplar:

1. **Bitki Su Tüketimi ($ET_c$):** `src/irrigation/crop_water_requirement.py` üzerinden $ET_c = ET_0 \times K_c$ ($\text{mm}$ ve $\text{L/m}^2$).
   - `blueberry` ($K_c = \text{null}$) desteklenmez ve reddedilir.
   - `tomato.end` (`0.70–0.90`) açıkça seçilmezse `preliminary_range_only` durumu ile aralık döndürülür.
2. **Tahmin Yağışı ($P$) ve Etkili Yağış ($P_e$):**
   - $P = 0.0\text{ mm}$ ise $P_e = 0.0\text{ mm}$ kesin olarak alınır.
   - $P > 0.0\text{ mm}$ ise yalnızca kullanıcı tarafından gerekçeli bir `effective_precip_fraction` $\in [0, 1]$ sağlandığında $P_e = P \times f$ hesaplanır; aksi halde uydurma katsayı üretilmez ve `insufficient_effective_precip_data` durumu döndürülür.
3. **Ön Net Sulama Gereksinimi:**
   $$\text{Ön Net Sulama} = \max(0,\ ET_c - P_e)\quad [\text{mm} \equiv \text{L/m}^2]$$
4. **Brüt Sulama Gereksinimi:** Yalnızca gerekçeli bir `irrigation_efficiency` ($E_a \in (0, 1]$) verildiğinde $\text{Brüt} = \text{Net} / E_a$ hesaplanır; aksi halde `null` bırakılır.

---

## 3. ML Toprak Nemi Tahmini ve Karar Durumları

- `predicted_soil_moisture_24h` değeri verildiğinde `[30%, 70%]` referans eşikleriyle karşılaştırılır.
- **Karar Durumları (`recommendation_status`):**
  - `preliminary_irrigation_needed`: $\text{Net} > 0$ ve tahmini nem üst eşiğin altında.
  - `hold_high_predicted_soil_moisture`: Atmosferik dengede $\text{Net} > 0$ olsa bile 24s ML tahmini üst eşiğin (`> %70`) üzerinde; aşırı sulamadan kaçınmak için sulama bekletilir.
  - `no_irrigation_needed_precipitation_sufficient`: Etkili yağış $ET_c$'yi karşılıyor ($\text{Net} = 0$).
  - `preliminary_range_only`: Domates sezon sonu $K_c$ aralığı seçilmediği için ön net aralık döndürüldü.
  - `insufficient_data` / `insufficient_effective_precip_data`: Eksik tahmin veya doğrulanmamış etkili yağış nedeniyle uydurma sulama hacmi üretilmedi.

---

## 4. Test Sonuçları

- **Yeni Modül Testleri (`tests/test_irrigation_recommendation.py`):** 7/7 geçti.
- **Tüm Sulama, $ET_0$, $K_c$, Hava Tahmini ve Simülatör/Temiz Veri Testleri:**
  - `.venv/bin/python -m pytest tests/test_irrigation_recommendation.py tests/test_crop_water_requirement.py tests/test_weather_forecast.py tests/test_eto_calculator.py tests/test_crop_coefficients.py tests/test_cleaned_data.py tests/test_web_ml_simulator.py -v` ile doğrulanmıştır.
