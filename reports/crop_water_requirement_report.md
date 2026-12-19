# Bitki Su Tüketimi ($ET_c$) Hesaplama Modülü Raporu

Bu rapor, Akıllı Sulama Sistemi projesinde `src/irrigation/crop_water_requirement.py` modülü ile uygulanan **24 saatlik bitki evapotranspirasyonu ($ET_c$)** hesaplama yöntemini, varsayımları, doğrulama kurallarını ve sınırlamaları belgelemektedir.

> **Önemli Ayrım:** $ET_c$ yalnızca bitkinin 24 saatlik su tüketimini temsil eder; nihai sulama suyu miktarı önerisi **değildir**. Sulama miktarı kararı için etkili yağış, mevcut/tahmini toprak nemi, sızma ve sulama sistemi randımanı gibi ek faktörler ayrıca değerlendirilmelidir.

---

## 1. Yöntem ve Birim Dönüşümü

FAO-56 tek bitki katsayısı yaklaşımı:

$$ET_c = ET_0 \times K_c$$

- **$ET_0$ ($\text{mm}$):** `src/services/weather_forecast.py` üzerinden alınan 24 saatlik referans evapotranspirasyon toplamı (`summary_24h.total_et0_24h_mm`) veya doğrulanmış 24 saatlik $ET_0$ değeri.
- **$K_c$ (boyutsuz):** `data/reference/crop_coefficients.json` dosyasından dinamik olarak okunur; Python kodunda hiçbir katsayı sabit olarak kopyalanmaz.
- **$ET_c$ ($\text{mm}$ ve $\text{L/m}^2$):** $1\text{ mm}$ su yüksekliği $1\text{ m}^2$ alanda $1\text{ litre}$ suya karşılık geldiğinden `etc_l_m2 = etc_24h_mm` olarak hesaplanır.

---

## 2. Desteklenen Ürünler, Dönemler ve Aralık Yönetimi

| Ürün | Başlangıç (`initial`) | Orta (`mid`) | Geç / Sezon Sonu (`end`) | Durum |
| :--- | :---: | :---: | :---: | :--- |
| **Domates (`tomato`)** | `0.60` (grup) | `1.15` (ürün) | `0.70 – 0.90` (aralık) | Desteklenir |
| **Kabak (`zucchini`)** | `0.50` (grup) | `0.95` (ürün) | `0.75` (ürün) | Desteklenir |
| **Yaban Mersini (`blueberry`)** | `null` | `null` | `null` | **Desteklenmez** (doğrulanmış $K_c$ yok) |

### Domates Sezon Sonu (`end`) Aralığının Açık Yönetimi
`tomato.end` için FAO-56 Tablo 12 tek bir değer yerine `0.70 – 0.90` aralığını verir:
- Kullanıcı açıkça `selected_kc` belirtmezse modül sessizce tek bir değer **seçmez**; `kc_mode = "range_unselected"`, `etc_24h_mm = null` ve açık `etc_range_mm` (`min` / `max`) döndürür.
- Kullanıcı `[0.70, 0.90]` aralığında açık bir `selected_kc` (ör. `0.80`) verirse `kc_mode = "range_explicit_selection"` ile nokta $ET_c$ hesaplanır; aralık dışındaki değerler reddedilir.
- Sabit tekil $K_c$ değerleri (`tomato.mid = 1.15` vb.) koddan geçersiz kılınamaz.

---

## 3. Girdi Doğrulama ve Sınırlamalar

- **Desteklenmeyen Ürünler:** `blueberry` (`kc: null`) ve JSON'da yer almayan tüm ürünler `CropWaterRequirementError` ile reddedilir.
- **Eksik Hava Tahmini:** `status != "ok"`, `is_complete_24h == False` veya `total_et0_24h_mm is None` olan tahmin çıktıları kabul edilmez.
- **Sayısal Doğrulama:** Negatif, `NaN` veya `inf` $ET_0$ değerleri reddedilir.
- **Sınırlamalar:**
  - `initial` dönem katsayıları grup düzeyindedir (*Solanaceae* ve *Cucurbitaceae*).
  - FAO-56 $K_c$ değerleri standart yarı nemli iklim ($\text{RH}_{\min} \approx \%45$, $u_2 \approx 2\text{ m/s}$) varsayar; yerel iklim ve sera koşullarında uyarlama gerekebilir.
  - Çıktıda `is_irrigation_recommendation: false` alanı ile bu sonucun nihai sulama hacmi olmadığı açıkça işaretlenir.

---

## 4. Örnek Sonuçlar ve Testler

1. **Domates Orta Dönem (`tomato`, `mid`, mock 24s tahmin $ET_0 = 3.15\text{ mm}$):**
   - `selected_kc = 1.15`
   - `etc_24h_mm = 3.6225 mm` (`etc_l_m2 = 3.6225 L/m²`)
   - `is_irrigation_recommendation = false`
2. **Domates Sezon Sonu (`tomato`, `end`, $ET_0 = 5.0\text{ mm}$, açık seçim yok):**
   - `kc_mode = "range_unselected"`, `selected_kc = null`
   - `etc_range_mm = {"min": 3.5, "max": 4.5}` (`3.5 – 4.5 L/m²`)
3. **Birim Testleri (`tests/test_crop_water_requirement.py`):** `.venv/bin/python -m pytest tests/test_crop_water_requirement.py -v` ile **6/6 test başarıyla geçmiştir**.
