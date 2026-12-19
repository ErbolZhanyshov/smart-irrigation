# Tarihsel Veri Tabanlı $ET_0$ ve Bitki Su Tüketimi Analizi Planı

Bu rapor, Akıllı Sulama Sistemi projesinde yalnızca canlı Open-Meteo hava tahminine bağlı kalmadan, mevcut temizlenmiş tarihsel veri setleri (`data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv`) üzerinden seçilen bir **bölge ve geçmiş tarih** için günlük $ET_0$, $ET_c$, tarihsel yağış, toprak nemi ve sonraki 24 saatlik ML tahminini birleştirecek yeni özelliğin bilimsel güvenilirliğini, veri yeterliliğini ve mimari uygulama planını sunmaktadır. *(Bu aşamada yalnızca inceleme ve planlama yapılmış, uygulama koduna dokunulmamıştır.)*

---

## 1. Veri Seti Kullanılabilirlik İstatistikleri (Bölge 1, 2, 4, 5)

`src/irrigation/eto_calculator.py` (`calculate_daily_eto_from_10min`, `min_observations_per_day=120`) ile tüm bölgeler incelenmiştir:

| Bölge | Tarih Aralığı | Toplam Satır | Takvim Günü | Tam Gün (`144` gözlem) | Kısmi Yeterli (`120–143`) | Geçerli Gün Toplamı | Yetersiz Gün (`<120`) | Geçerli Gün $ET_0$ (Min / Med / Ort / Maks mm/gün) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bölge 1** | `2025-02-28` – `2025-09-04` | 9.531 | 179 | 31 | 5 | **36** (%20.1) | 143 (%79.9) | `3.31 / 4.97 / 5.02 / 6.87` |
| **Bölge 2** | `2025-02-28` – `2025-09-23` | 11.929 | 185 | 49 | 5 | **54** (%29.2) | 131 (%70.8) | `3.24 / 4.57 / 4.76 / 6.87` |
| **Bölge 4** | `2025-03-01` – `2025-09-23` | 12.676 | 202 | 27 | 30 | **57** (%28.2) | 145 (%71.8) | `3.26 / 4.57 / 4.74 / 6.87` |
| **Bölge 5** | `2025-02-11` – `2025-09-22` | 11.814 | 195 | 15 | 36 | **51** (%26.2) | 144 (%73.8) | `3.19 / 4.35 / 4.53 / 6.51` |

### Kritik Veri Kalitesi Bulguları
1. **Zaman Boşlukları:** Her bölgede takvim günlerinin yaklaşık **%70–80'i** `120` gözlemin altındadır (bazı günlerde 1–12 satır). Mevcut `eto_calculator.py` bu günleri `insufficient_observations` olarak güvenle reddetmektedir.
2. **Yağış (`weather_rain`) Birim/İnterpolasyon Tuzağı:** Temizlenmiş veri setinde ERA5 saatlik yağışı (`mm/saat`) 10 dakikalık aralıklara enterpole edilmiştir (ör. Bölge 1 `2025-08-30` gününde 10 dakikalık satırların ham toplamı `168.00 mm` çıkmaktadır; gerçek günlük yağış `mean(weather_rain) * 24 = 28.00 mm` veya `sum / 6`'dır). **Doğrudan 10 dakikalık satırları toplamak yağışı 6 kat fazla sayar!**

---

## 2. Desteklenen ve Desteklenmeyen Hesaplamalar

- **Desteklenenler:**
  - Yeterli gözleme sahip (`≥ 120/144`) günlerde FAO-56 Penman-Monteith günlük $ET_0$ ($\text{mm/gün}$).
  - `tomato` ve `zucchini` için $ET_c = ET_0 \times K_c$ ($\text{mm}$ ve $\text{L/m}^2$); `tomato.end` için aralık (`0.70–0.90`).
  - Düzeltilmiş tarihsel günlük yağış ($\bar{P}_{\text{saatlik}} \times 24$, $\text{mm/gün}$).
  - Tarihsel toprak nemi özeti (`min`, `mean`, `max` `%`) ve `%30–%70` referans eşik değerlendirmesi.
  - Seçilen zaman damgasındaki anlık özelliklerle (`current_only`) sonraki 24 saatlik ML nem tahmini ve veri setinde `ts + 24h` varsa **gerçekleşen nem ile karşılaştırma**.
- **Desteklenmeyenler:**
  - `blueberry` ($K_c = \text{null}$).
  - `< 120` gözlemli eksik günlerde günlük $ET_0$ ve $ET_c$ üretimi.
  - Fiziksel toprak su kapasitesi, kök derinliği ve sensör kalibrasyonu olmadan **kesin litre cinsinden sulama reçetesi**.

---

## 3. Kullanılacak Formüller

1. **FAO-56 Penman-Monteith Günlük $ET_0$ (`eto_calculator.py`):**
   $$ET_0 = \frac{0.408 \, \Delta \, (R_n - G) + \gamma \, \frac{900}{T + 273} \, u_2 \, (e_s - e_a)}{\Delta + \gamma \, (1 + 0.34 \, u_2)}, \quad G = 0$$
2. **Bitki Su Tüketimi:** $ET_c = ET_0 \times K_c\quad [\text{mm/gün} \equiv \text{L/m}^2/\text{gün}]$
3. **Tarihsel Günlük Yağış (10 dk enterpole ERA5 düzeltmesi):**
   $$P_{\text{gün}} = \overline{\text{weather\_rain}} \times 24\quad [\text{mm/gün}]$$
4. **Ön Atmosferik Su Dengesi (etkili yağış katsayısı $f$ verilmişse veya $P_{\text{gün}} = 0$ ise):**
   $$\text{Ön Net} = \max(0,\ ET_c - P_e)$$

---

## 4. Gerçek Tarihsel Kayıtlarla Örnek Hesaplamalar

### Örnek 1 — Kurak Yaz Günü (Bölge 1, `2025-07-24`, `144/144` gözlem)
- **Meteoroloji:** $T_{\min}=22.91^\circ\text{C}$, $T_{\max}=36.50^\circ\text{C}$, $R_s=22.70\text{ MJ m}^{-2}\text{ gün}^{-1}$, $u_2=1.56\text{ m/s}$, $P_{\text{atm}}=100.75\text{ kPa}$, $P_{\text{yağış}}=0.00\text{ mm}$.
- **Sonuçlar:** $ET_0 = \mathbf{6.21\text{ mm/gün}}$, Domates (`mid`, $K_c=1.15$) $\Rightarrow ET_c = \mathbf{7.14\text{ mm/gün}}$ (`7.14 L/m²`).
- **ML Entegrasyonu (`2025-07-24 12:00`):** Mevcut nem `%25.00` $\rightarrow$ CatBoost 24s tahmini **`%26.69`** (gelecek verisi sızıntısı yok); veri setinde `2025-07-25 12:00` gerçekleşen nem **`%25.00`** (hata `+1.69` puan).

### Örnek 2 — Yağışlı Gün (Bölge 2, `2025-07-29`, `144/144` gözlem)
- **Sonuçlar:** $ET_0 = \mathbf{5.15\text{ mm/gün}}$, Kabak (`mid`, $K_c=0.95$) $\Rightarrow ET_c = \mathbf{4.89\text{ mm/gün}}$ (`4.89 L/m²`).
- **Düzeltilmiş Yağış:** $\overline{\text{weather\_rain}} \times 24 = \mathbf{1.00\text{ mm/gün}}$ (ham toplam `6.00 mm` değil); günlük ortalama toprak nemi `%20.07`.

---

## 5. Veri Sızıntısı Önleme ve Bilimsel Sınırlamalar

- **Sızıntı Önleme:** ML tahmini için yalnızca seçilen `ts` anındaki (veya öncesindeki) özellikler `predict_simulator` fonksiyonuna verilir; `ts + 24h` gerçek nemi modele girdi olarak verilmez, yalnızca kullanıcıya *"Gerçekleşen 24s Sonraki Nem (Referans)"* olarak ayrı gösterilir.
- **Sınırlamalar:** (1) Her bölgede yalnızca `36–57` gün $ET_0$ için yeterlidir; (2) `0–100` toprak nemi görecelidir, litreye çevrilemez; (3) `weather_rain` saatlik enterpole olduğu için ortalama $\times 24$ ile dönüştürülmelidir.

---

## 6. Gelecek Tahmin Modu vs. Tarihsel Analiz Modu Karşılaştırması

| Özellik | Canlı Tahmin Modu (Mevcut) | Tarihsel Analiz Modu (Önerilen) |
| :--- | :--- | :--- |
| **Hava Verisi Kaynağı** | Open-Meteo Forecast API (sonraki 24s) | `zone_{1,2,4,5}_cleaned.csv` (seçili geçmiş gün) |
| **$ET_0$ Yöntemi** | Open-Meteo saatlik $ET_0$ + yerel karşılaştırma | Yerel `eto_calculator.py` (FAO-56 Denk. 6) |
| **Toprak Nemi** | İsteğe bağlı simülatör tahmini | Gerçek tarihsel nem + ML 24s tahmini + (varsa) `ts+24h` gerçekleşen |
| **Kullanım Amacı** | Operasyonel 24s ön su dengesi | Geçmiş gün doğrulama, eğitim/sunum ve model-agronomi kıyaslaması |

---

## 7. Önerilen Mimari ve Adım Adım Uygulama Planı

### Gerekli Dosyalar ve Yeni API Uç Noktaları
- **Yeni Servis:** `src/services/historical_irrigation.py` (bölge/tarih kataloğu, `weather_rain` düzeltmeli günlük özet, `eto_calculator` + `crop_water_requirement` + `irrigation_recommendation` + isteğe bağlı `predict_simulator` çağrısı).
- **Yeni FastAPI Uç Noktaları (`app/main.py`):**
  - `GET /api/irrigation/historical/dates?zone_id=1` — Seçili bölgedeki geçerli (`≥120` gözlem) ve yetersiz tarihleri döndürür.
  - `POST /api/irrigation/historical/analyze` — Seçili `zone_id`, `date`, `crop`, `growth_stage`, opsiyonel `selected_kc`, `algorithm` ile tarihsel analizi döndürür.
- **Ön Yüz (`app/templates/index.html`, `app/static/js/irrigation.js`):** Mevcut **Sulama Önerisi** sekmesinin üstüne iki mod seçici eklenir: `Canlı 24s Tahmin (Open-Meteo)` ve `Tarihsel Veri Analizi (Veri Seti)`.
- **Testler:** `tests/test_historical_irrigation.py`.

### Adım Adım Uygulama Sırası
1. `src/services/historical_irrigation.py` modülünü yaz ve `weather_rain` $\times 24$ düzeltmesi ile `≥120` gözlem filtresini uygula.
2. Tarihsel `ts` için veri sızıntısız `predict_simulator` + `ts+24h` gerçek nem eşleştirmesini ekle.
3. `app/main.py` içine `GET /api/irrigation/historical/dates` ve `POST /api/irrigation/historical/analyze` uç noktalarını ekle.
4. `index.html` ve `irrigation.js` içinde mod geçişini (Canlı Tahmin / Tarihsel Analiz) uygula.
5. `tests/test_historical_irrigation.py` testlerini yaz ve tüm test paketini çalıştır.

### Sonuç
**Evet — Tarihsel veri tabanlı $ET_0$ ve $ET_c$ analizi, yalnızca `≥ 120` gözlemli günlerle sınırlandırıldığı, `weather_rain` enterpolasyon düzeltmesi uygulandığı ve `0–100` toprak nemi değerleri litreye çevrilmediği sürece Veri Madenciliği projemiz için bilimsel olarak güvenilir ve son derece uygundur.**
