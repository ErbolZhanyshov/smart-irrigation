# Akıllı Sulama Sistemi Bölümü — Akademik Anlatım ve Görselleştirme Raporu

Bu rapor, mevcut **Akıllı Sulama Sistemi** (`#section-irrigation`, `/irrigation`) bölümünün sınıf sunumunda adım adım anlatılabilecek bilimsel bir eğitim alanına dönüştürülmesi kapsamında eklenen içerikleri, formülleri, gerçek veri grafiklerini ve test sonuçlarını belgelemektedir. Mevcut hesaplama mantığı, ML modelleri ve diğer web bölümleri korunmuştur.

---

## 1. Eklenen Akademik Yapı (8 Bölüm)

`app/templates/index.html` içinde mevcut hesaplama formunun hemen altında şu 8 bölüm oluşturulmuştur:
1. **Sistemin Amacı ve Çalışma Prensibi:** Ham meteorolojik veriden sulama önerisine uzanan 8 adımlı görsel iş akışı.
2. **Kullanılan Veri ve Özellikler:** `weather_temp`, `weather_humidity`, `weather_radiation`, `weather_wind_speed`, `weather_pressure`, `weather_rain`, `soil_moisture` ile kullanıcı seçimi parametrelerin (`crop`, `growth_stage`, `effective_precip_fraction`, `irrigation_efficiency`) ayrımını gösteren tablo.
3. **Referans Evapotranspirasyon ($ET_0$):** KaTeX ile tam FAO-56 Penman–Monteith denklemi, tüm sembol/birim açıklamaları, birim dönüşümleri ve Bölge 1 `2025-07-24` (`144/144` gözlem, $ET_0 = 6.2092\text{ mm/gün}$) örneği.
4. **Bitki Su Tüketimi ($ET_c$):** $ET_c = ET_0 \times K_c$, `crop_coefficients.json` (Domates `0.60 / 1.15 / 0.70–0.90`, Kabak `0.50 / 0.95 / 0.75`, Yaban Mersini `null`) ve $6.2092 \times 1.15 = 7.14\text{ mm/gün}$ ($7.14\text{ L/m}^2$) hesabı.
5. **Etkili Yağış ve Sulama İhtiyacı:** `irrigation_recommendation.py` ile birebir uyumlu $P_e$, $\text{Net} = \max(0, ET_c - P_e)$ ve $\text{Brüt} = \text{Net} / E_a$ denklemleri.
6. **"Bir Sulama Hesabı Nasıl Yapılır?" (8 Adımlı Yürüyüş):** Bölge 1 `2025-07-24` verisiyle Adım 1'den Adım 8'e (illüstratif $E_a = 0.90$ ile brüt `7.93 mm`) kadar ara sayısal sonuçlar.
7. **Sonuçların Görselleştirilmesi (4 Gerçek Chart.js Grafiği):**
   - **Grafik A (`chart-irr-meteo`):** `/api/historical/day-weather?zone=zone_1&date=2025-07-24` üzerinden saatlik sıcaklık, bağıl nem, radyasyon (`W/m² ÷ 10`), rüzgar ve yağış.
   - **Grafik B (`chart-irr-eto-etc`):** `POST /api/historical/analyze` (`zone_1`, `24–28 Temmuz 2025`) üzerinden günlük $ET_0$ ve $ET_c$ (eksik 25–26 Temmuz günleri açıkça boş bırakılır).
   - **Grafik C (`chart-irr-kc-compare`):** `/api/irrigation/crops` verisinden dinamik $K_c$ karşılaştırması.
   - **Grafik D (`chart-irr-water-balance`):** Başlangıçta Bölge 1 `2025-07-24` örneğiyle açılır ve kullanıcı canlı hesaplama çalıştırdığında dinamik olarak güncellenir.
8. **Varsayımlar, Toprak Nemi Sınırlaması ve Kaynakça:** `0–100` sensör okumalarının litreye dönüştürülememesi ve Allen vd. (1998) FAO-56 referansı.

---

## 2. Test Sonuçları

- **JS Sözdizimi (`node --check`):** 6/6 dosya `OK`.
- **Pytest:** `.venv/bin/python -m pytest tests/test_web_irrigation.py tests/test_historical_analysis.py tests/test_irrigation_recommendation.py tests/test_crop_water_requirement.py tests/test_weather_forecast.py tests/test_eto_calculator.py tests/test_crop_coefficients.py tests/test_web_ml_simulator.py tests/test_web_eda.py tests/test_cleaned_data.py -v`
  - **Sonuç:** **75 passed, 0 failed** (`2.12s`).

---

## 3. Bilinen Sınırlamalar

- `soil_moisture` (`0–100`) göreceli sensör okumasıdır; tarla kapasitesi, solma noktası ve kök derinliği olmadan kesin kök bölgesi su açığı hesaplanamaz.
- `blueberry` için doğrulanmış FAO-56 $K_c$ katsayısı bulunmamaktadır.
- KaTeX ve Chart.js CDN üzerinden yüklenmektedir.
