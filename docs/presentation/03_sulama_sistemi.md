# 3. Sulama Sistemi ve FAO-56 Hesaplama Mimarisi

## 1. Kullanılan Meteoroloji Değişkenleri
- **Sıcaklık (`weather_temp`, $^\circ\text{C}$):** Günlük $T_{\min}$, $T_{\max}$ ve $T_{\text{mean}} = (T_{\max} + T_{\min}) / 2$
- **Bağıl Nem (`weather_humidity`, $\%$):** Günlük $\text{RH}_{\min}$ ve $\text{RH}_{\max}$
- **Güneş Radyasyonu (`weather_radiation`, $\text{W/m}^2$):** Günlük ortalama $\times 0.0864 \rightarrow R_s\ [\text{MJ m}^{-2}\text{ gün}^{-1}]$
- **Rüzgar Hızı (`weather_wind_speed`, $\text{km/h}$, 10 m):** $\div 3.6 \rightarrow \text{m/s}$, ardından FAO-56 Denk. 47 ile 2 m yüksekliğe ($u_2$) dönüşüm
- **Atmosferik Basınç (`weather_pressure`, $\text{hPa}$):** $\div 10.0 \rightarrow P\ [\text{kPa}]$ $\rightarrow$ psikrometrik sabit $\gamma$

## 2. Referans Evapotranspirasyon ($ET_0$)
$ET_0$, iyi sulanan, hastalıksız standart bir çim örtüsünden gerçekleşen referans buharlaşma ve terleme miktarıdır ($\text{mm/gün}$). FAO-56 Penman-Monteith denklemi (Allen vd., 1998, Denk. 6) ile hesaplanır:

$$ET_0 = \frac{0.408 \, \Delta \, (R_n - G) + \gamma \, \frac{900}{T + 273} \, u_2 \, (e_s - e_a)}{\Delta + \gamma \, (1 + 0.34 \, u_2)}$$

## 3. Bitki Katsayısı ($K_c$) — FAO-56 Tablo 12
Bitkinin türü ve gelişim dönemi su tüketimini doğrudan belirler. Projemizdeki `data/reference/crop_coefficients.json` değerleri:

| Ürün | Başlangıç ($K_{c\text{ ini}}$) | Orta Dönem ($K_{c\text{ mid}}$) | Sezon Sonu ($K_{c\text{ end}}$) | Kaynak / Durum |
| :--- | :---: | :---: | :---: | :--- |
| **Domates** | `0.60` (*Solanaceae* grup) | `1.15` | `0.70 – 0.90` (aralık) | FAO-56 Tablo 12 |
| **Kabak (Zucchini)** | `0.50` (*Cucurbitaceae* grup) | `0.95` | `0.75` | FAO-56 Tablo 12 |
| **Yaban Mersini** | `null` | `null` | `null` | Doğrulanmış $K_c$ yok (desteklenmez) |

## 4. Bitki Su Tüketimi ($ET_c$) ve Karar Desteği
$$ET_c = ET_0 \times K_c \quad (1\text{ mm} = 1\text{ L/m}^2)$$

- $ET_c$, bitkinin tahmini su tüketimidir; doğrudan uygulanacak sulama miktarı değildir.
- Yağış ve mevcut toprak nemi durumu (`%30–%70` referans eşikleri) birlikte değerlendirilerek ön su dengesi yorumu üretilir.
- Fiziksel toprak su kapasitesi ve sensör kalibrasyonu olmadığı için kesin sulama litresi iddia edilmez.
