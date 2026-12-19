# FAO-56 Penman-Monteith Referans Evapotranspirasyon ($ET_0$) Hesaplama Raporu

Bu rapor, Akıllı Sulama Sistemi projesinde `src/irrigation/eto_calculator.py` modülü ile uygulanan **günlük referans evapotranspirasyon ($ET_0$)** hesaplama yöntemini, veri seti inceleme bulgularını, birim dönüşümlerini, sınırlamaları ve doğrulama sonuçlarını belgelemektedir. Bu aşamada henüz $ET_c$ veya sulama suyu hacmi hesaplanmamaktadır.

---

## 1. Veri Seti İncelemesi ve Değişken Yeterliliği

`data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` dosyaları 10 dakikalık zaman serisi aralıklarıyla kaydedilmiş meteorolojik gözlemleri içermektedir:

| Sütun Adı | Veri Setindeki Birim | Gözlenen Aralık (Bölge 1–5) | FAO-56 Gereksinimi / Dönüşüm |
| :--- | :--- | :--- | :--- |
| `weather_temp` | $^\circ\text{C}$ | `1.76 – 41.29` | Günlük $T_{\min}$, $T_{\max}$ ve $T_{\text{mean}} = (T_{\max}+T_{\min})/2$ |
| `weather_humidity` | `%` (Bağıl nem) | `12.00 – 100.00` | Günlük $\text{RH}_{\min}$ ve $\text{RH}_{\max}$ |
| `weather_radiation` | $\text{W/m}^2$ | `0.00 – 813.33` | Günlük ortalama $\times\ 0.0864 \rightarrow R_s\ [\text{MJ m}^{-2}\text{ gün}^{-1}]$ |
| `weather_wind_speed` | $\text{km/h}$ (ERA5 10 m) | `0.02 – 41.82` | $\div 3.6 \rightarrow \text{m/s}$, ardından FAO-56 Denk. 47 ile $u_2$ (2 m) |
| `weather_pressure` | $\text{hPa}$ | `996.11 – 1029.49` | $\div 10.0 \rightarrow P\ [\text{kPa}]$ |

### Veri Setinde Bulunmayan Ancak FAO-56 İçin Zorunlu Parametreler
- **Enlem ($\varphi$, derece):** Güneş sapması ve atmosfer dışı radyasyon ($R_a$) hesabı için zorunludur.
- **Rakım ($z$, metre):** Açık gökyüzü güneş radyasyonu ($R_{so}$) hesabı için zorunludur.
- **Rüzgar Ölçüm Yüksekliği ($z_w$, metre):** ERA5 yeniden analiz verisi standart olarak 10 m yüksekliğe göre sağlandığından $u_2$ dönüşümü için açıkça belirtilmelidir.

> Bu parametreler CSV dosyalarında sütun olarak yer almadığı için kod içinde sessizce varsayılmamış, fonksiyon imzalarında açık parametreler (`latitude_deg`, `elevation_m`, `wind_height_m`) olarak zorunlu/yapılandırılabilir hale getirilmiştir. Arnesano, Lecce, İtalya konumu için referans değerler $\varphi = 40.335^\circ\text{ K}$, $z = 33.0\text{ m}$ ve $z_w = 10.0\text{ m}$ olarak kullanılmıştır.

---

## 2. FAO-56 Penman-Monteith Denklemi ve Türetilen Değişkenler

Günlük referans evapotranspirasyon (FAO-56 Bölüm 3, Denklem 6):

$$ET_0 = \frac{0.408 \, \Delta \, (R_n - G) + \gamma \, \frac{900}{T + 273} \, u_2 \, (e_s - e_a)}{\Delta + \gamma \, (1 + 0.34 \, u_2)}$$

### Türetilen Ara Değişkenler
1. **Ortalama Sıcaklık ($T$):** $T = (T_{\max} + T_{\min}) / 2$ (FAO-56 Denk. 9)
2. **Doymuş Buhar Basıncı ($e^\circ(T)$ ve $e_s$):**
   $$e^\circ(T) = 0.6108 \exp\left(\frac{17.27 \, T}{T + 237.3}\right), \quad e_s = \frac{e^\circ(T_{\max}) + e^\circ(T_{\min})}{2}$$
3. **Gerçek Buhar Basıncı ($e_a$):** Günlük $\text{RH}_{\min}$ ve $\text{RH}_{\max}$ kullanılarak (FAO-56 Denk. 17):
   $$e_a = \frac{e^\circ(T_{\min}) \frac{\text{RH}_{\max}}{100} + e^\circ(T_{\max}) \frac{\text{RH}_{\min}}{100}}{2}$$
4. **Buhar Basıncı Eğrisi Eğimi ($\Delta$):** $\Delta = \frac{4098 \, e^\circ(T)}{(T + 237.3)^2}$ (FAO-56 Denk. 13)
5. **Psikrometrik Sabit ($\gamma$):** Ölçülen atmosferik basınçtan ($P$ kPa) doğrudan hesaplanır: $\gamma = 0.665 \times 10^{-3} P$ (FAO-56 Denk. 8)
6. **2 m Rüzgar Hızı ($u_2$):** $u_2 = u_z \frac{4.87}{\ln(67.8 z_w - 5.42)}$ (FAO-56 Denk. 47)
7. **Net Radyasyon ($R_n = R_{ns} - R_{nl}$):**
   - Atmosfer dışı radyasyon ($R_a$, Denk. 21–25) ve açık gökyüzü radyasyonu ($R_{so} = (0.75 + 2\times 10^{-5} z) R_a$, Denk. 37)
   - Net kısa dalga radyasyonu ($R_{ns} = 0.77 R_s$, albedo $\alpha = 0.23$, Denk. 38)
   - Net uzun dalga radyasyonu ($R_{nl}$, Stefan-Boltzmann $\sigma = 4.903\times 10^{-9}$, Denk. 39; $R_s/R_{so} \in [0, 1]$)
8. **Toprak Isı Akısı ($G$):** Günlük zaman adımı için $G = 0\text{ MJ m}^{-2}\text{ gün}^{-1}$ (FAO-56 Denk. 42).

---

## 3. Eksik Veri, Kısmi Günler ve Sınırlamalar

- **Kısmi Gün Sorunu:** Tam bir günde `144` adet 10 dakikalık gözlem beklenir. Bölge 1'de incelenen 179 takvim gününün yalnızca `31` tanesinde 144 gözlem eksiksizdir; `143` günde ise 120'den az (bazı günlerde 1–12 adet) gözlem bulunmaktadır. Az sayıda gözlemden günlük $T_{\min}/T_{\max}$ veya ortalama radyasyon üretmek ciddi yanlılığa yol açacağından, varsayılan olarak en az `120` geçerli gözlem (`min_observations_per_day=120`) şartı uygulanmış; yetersiz günler `eto_mm_day = NaN` ve `status = "insufficient_observations"` olarak işaretlenmiştir.
- **Fiziksel Sınır Doğrulaması:** Sonlu olmayan (`NaN`/`inf`) değerler, $T_{\min} > T_{\max}$, $\text{RH} \notin [0, 100]$, negatif radyasyon/rüzgar veya fiziksel dışı basınç ($P \notin [50, 110]\text{ kPa}$) değerleri açıkça reddedilmektedir.
- **Geçmiş $ET_0$ ile Gelecek $ET_0$ Tahmini Ayrımı:** Bu modül **yalnızca geçmişte gözlemlenmiş** meteorolojik verilerden tarihsel $ET_0$ hesaplar. Gelecek günlerin gerçekleşmiş meteorolojik kayıtları hiçbir zaman "hava tahmini (forecast)" gibi kullanılmamalıdır; ileriye dönük $ET_0$ için yalnızca gerçek zamanlı tahmin servislerinden gelen meteorolojik öngörü verileri kullanılmalıdır.

---

## 4. Örnek Hesaplama Sonucu ve Testler

- **Gerçek Veri Örneği (`data/processed/cleaned/zone_1_cleaned.csv`, `2025-07-24`, 144/144 gözlem):**
  - $T_{\min} = 22.91^\circ\text{C}$, $T_{\max} = 36.50^\circ\text{C}$, $\text{RH}_{\min} = 20.08\%$, $\text{RH}_{\max} = 81.54\%$
  - $R_s = 22.70\text{ MJ m}^{-2}\text{ gün}^{-1}$, $u_2 = 1.56\text{ m/s}$, $P = 100.75\text{ kPa}$, $R_n = 13.17\text{ MJ m}^{-2}\text{ gün}^{-1}$
  - **Hesaplanan Günlük $ET_0$:** **`6.21 mm/gün`** (`status = "ok"`)
- **Bölge 1 Özeti (179 gün):** `31` tam gün (`ok`), `5` kısmi yeterli gün (`ok_partial_day`), `143` yetersiz gün (`insufficient_observations`).
- **Birim Testleri (`tests/test_eto_calculator.py`):** `.venv/bin/python -m pytest tests/test_eto_calculator.py -v` komutuyla **7/7 test başarıyla geçmiştir**.
