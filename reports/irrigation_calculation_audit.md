# Sulama Önerisi Hesaplama Akışı Bilimsel ve Matematiksel Denetim Raporu

Bu rapor, Akıllı Sulama Sistemi web uygulamasındaki **Sulama Önerisi ve Ön Su Dengesi** ekranında görüntülenen tüm değerlerin uçtan uca gerçek veri kaynağını, ara formüllerini, yuvarlanmamış sayısal değerlerini, varsayımlarını ve bilimsel savunulabilirliğini denetlemek amacıyla hazırlanmıştır. Denetim sırasında uygulama kodunda hiçbir değişiklik yapılmamış ve mock veri kullanılmamıştır.

---

## 1. Gerçek Veri Akışının İzlenmesi (*End-to-End Trace*)

Ekran görüntüsündeki değerlerin izlediği tam çağrı zinciri:

1. **Ön Yüz Formu (`app/templates/index.html`, L1685–1734):** Kullanıcı `Domates` (`tomato`), `Orta Dönem` (`mid`), Enlem `40.335`, Boylam `17.997`, Etkili Yağış Katsayısı `0`, Sulama Randımanı `0.65` değerlerini girer (`ML tahmini` kapalı).
2. **İstek Oluşturma (`app/static/js/irrigation.js`, `runIrrigationRecommendation`, L142–207):** Form değerlerini toplayıp `POST /api/irrigation/recommend` uç noktasına JSON olarak gönderir.
3. **FastAPI Uç Noktası (`app/main.py`, `api_irrigation_recommend`, L349–407):**
   - `get_crop_stage_kc` (`src/irrigation/crop_water_requirement.py`, L40) ile ürün/dönem doğrulaması yapar.
   - `fetch_next_24h_forecast` (`src/services/weather_forecast.py`, L203) ile canlı Open-Meteo verisini çeker.
4. **Open-Meteo Gerçek API İsteği (`src/services/weather_forecast.py`, `build_open_meteo_url`, L89–108 & `_default_http_get`, L64–86):**
   - **Gerçek İstek URL'si:**
     `https://api.open-meteo.com/v1/forecast?latitude=40.335000&longitude=17.997000&hourly=temperature_2m%2Crelative_humidity_2m%2Cwind_speed_10m%2Cshortwave_radiation%2Cprecipitation%2Cet0_fao_evapotranspiration&forecast_hours=24&wind_speed_unit=kmh&timezone=auto`
   - **Gerçek API Meta Yanıtı:** `latitude=40.353245`, `longitude=18.023607`, `elevation=39.0 m`, `timezone="Europe/Rome"`, `timezone_abbreviation="GMT+1"`, `utc_offset_seconds=3600`.
   - **Zaman Penceresi:** `2026-12-19T01:00:00+01:00` – `2026-12-20T00:00:00+01:00` (tam 24 saatlik gerçek tahmin serisi; mock veya önbellek değildir).
   - **Saatlik Birimler (API `hourly_units`):** `temperature_2m` (`°C`), `relative_humidity_2m` (`%`), `wind_speed_10m` (`km/h`), `shortwave_radiation` (`W/m²`), `precipitation` (`mm`), `et0_fao_evapotranspiration` (`mm`).
   - **Toplulaştırma (`fetch_next_24h_forecast`, L247–316):** 24 saatlik `et0_fao_evapotranspiration` değerleri toplanır (`sum = 1.17 mm`) ve `precipitation` değerleri toplanır (`sum = 0.0 mm`).
5. **ETc ve Su Dengesi (`src/irrigation/crop_water_requirement.py`, `calculate_etc_from_forecast`, L194 & `calculate_etc`, L95; `src/irrigation/irrigation_recommendation.py`, `calculate_irrigation_recommendation`, L107):**
   - `Kc = 1.15` değeri `data/reference/crop_coefficients.json` (`crops.tomato.kc.mid.value`) içinden okunur.
   - `ETc = 1.17 * 1.15 = 1.3455 mm` hesaplanır.
   - `Pe = 0.0 mm` (yağış `0.0 mm` olduğu için) ve `Ön Net Sulama = max(0, 1.3455 - 0.0) = 1.3455 mm` hesaplanır.
   - `Brüt Sulama = 1.3455 / 0.65 = 2.07 mm` arka uçta hesaplanır (`gross_irrigation_mm`).
6. **Ön Yüz Gösterimi (`app/static/js/irrigation.js`, `renderIrrigationResults`, L221–313):**
   - `.toFixed(2)` biçimlendirmesi nedeniyle `1.3455` değeri ekranda **`1.35 mm`** olarak gösterilir.
   - **Önemli Bulgu:** Arka uçta `gross_irrigation_mm = 2.07 mm` hesaplanıp `assumptions` metnine (*"Brüt sulama gereksinimi, açıkça sağlanan sulama randımanı Ea=0.65 ile (Net / Ea) hesaplanmıştır"*) yazılmasına rağmen, `renderIrrigationResults` (L279–285) içinde brüt sulama için bir KPI kartı render edilmemektedir.

---

## 2. Her Hesaplamanın Bağımsız Doğrulaması (Yuvarlanmamış Değerler)

Canlı Open-Meteo yanıtındaki 24 saatlik veriler (`2026-12-19T01:00` – `2026-12-20T00:00`) üzerinden bağımsız yeniden hesaplama:

- **Open-Meteo Saatlik $ET_0$ Toplamı:**
  - $\sum_{t=0}^{23} ET_{0,t} = 0.0\times 5 + 0.01\times 2 + 0.03 + 0.07 + 0.12 + 0.15 + 0.19 + 0.17 + 0.14 + 0.09 + 0.05 + 0.03 + 0.02\times 2 + 0.01\times 3 + 0.02\times 2 = \mathbf{1.1700000000000002\text{ mm}}$
- **Yerel Günlük FAO-56 Penman-Monteith (`src/irrigation/eto_calculator.py`, `calculate_daily_eto`, L180) Ara Değerleri:**
  - $T_{\min} = 12.4^\circ\text{C}$, $T_{\max} = 17.0^\circ\text{C} \Rightarrow T_{\text{mean}} = \mathbf{14.7^\circ\text{C}}$
  - $\text{RH}_{\min} = 74.0\%$, $\text{RH}_{\max} = 95.0\%$
  - $e_s = \mathbf{1.6888591508\text{ kPa}}$, $e_a = \mathbf{1.4009546113\text{ kPa}}$, $\text{VPD} = \mathbf{0.2879045395\text{ kPa}}$
  - $\Delta = \mathbf{0.1079407423\text{ kPa }^\circ\text{C}^{-1}}$
  - Basınç ($z=39.0\text{ m}$, FAO-56 Denk. 7): $P = \mathbf{100.8398438737\text{ kPa}} \Rightarrow \gamma = \mathbf{0.0670584962\text{ kPa }^\circ\text{C}^{-1}}$
  - Rüzgar ($\bar{u}_{10} = 16.1291666667\text{ km/h} = 4.480324\text{ m/s}$): $u_2 = \mathbf{3.3510632083\text{ m/s}}$
  - Radyasyon ($\bar{R}_s = 66.0416666667\text{ W/m}^2$): $R_s = \mathbf{5.706\text{ MJ m}^{-2}\text{ gün}^{-1}}$, $R_a = \mathbf{13.3019511545}$, $R_{so} = \mathbf{9.9868388877}$, $R_{ns} = \mathbf{4.39362}$, $R_{nl} = \mathbf{2.4731563706}$, $R_n = \mathbf{1.9204636294\text{ MJ m}^{-2}\text{ gün}^{-1}}$
  - **Yerel FAO-56 $ET_0$:** $\mathbf{1.1414584377\text{ mm/gün}}$ (çıktıda `1.1415 mm`)
- **Bitki Su Tüketimi ($ET_c$):**
  - $ET_c = 1.17 \times 1.15 = \mathbf{1.3455\text{ mm}}$ (`1.3455 L/m²`) $\rightarrow$ Ekranda `.toFixed(2)` ile **`1.35 mm`**.
- **Tahmin Yağışı ve Etkili Yağış:**
  - $P_{\text{tahmin}} = \mathbf{0.0\text{ mm}}$ (`0.00 mm`), $P_e = \mathbf{0.0\text{ mm}}$ (`0.00 mm`).
- **Ön Net Sulama Gereksinimi:**
  - $\text{Net} = \max(0,\ 1.3455 - 0.0) = \mathbf{1.3455\text{ mm}}$ (`1.3455 L/m²`) $\rightarrow$ Ekranda **`1.35 mm`**.
- **Brüt Sulama Gereksinimi (Arka Uçta Hesaplanan):**
  - $\text{Brüt} = 1.3455 / 0.65 = \mathbf{2.0700\text{ mm}}$ (`2.07 L/m²`). *(Ekranda kart olarak gösterilmemektedir.)*

---

## 3. Varsayılan Parametrelerin Denetimi

- **`effective_precip_fraction = 0`:** Kodda **varsayılan veya sabitlenmiş değildir**. `app/templates/index.html` (L1710) içinde `value` niteliği yoktur; `irrigation.js` (L168–170) yalnızca alan boş değilse gönderir. Kullanıcı arayüze manuel olarak `0` girmiştir. Bu örnekte yağış `0.0 mm` olduğu için `Pe = 0.0 mm` sonucu değişmemiştir; ancak yağışlı bir günde `0` kullanmak yağışın %100'ünün yüzey akışına gittiğini varsayar ve yalnızca geçirimsiz/doygun yüzeylerde savunulabilir.
- **`irrigation_efficiency = 0.65`:** Kodda **varsayılan veya sabitlenmiş değildir**. `app/templates/index.html` (L1714) içinde `value` niteliği yoktur; kullanıcı manuel olarak `0.65` girmiştir. Projemizdeki tarım alanı (Arnesano, Lecce) için `0.65` değerini doğrulayan hiçbir saha ölçümü veya kaynak yoktur (literatürde `0.60–0.65` genellikle karık/yüzey sulama için tipikken, damla sulama `0.85–0.95` mertebesindedir). Bu nedenle `0.65` yalnızca **kullanıcı varsayımıdır** ve bilimsel bir saha gerçeği olarak sunulmamalıdır.

---

## 4. Su Dengesi Denetimi

`calculate_irrigation_recommendation` (`src/irrigation/irrigation_recommendation.py`, L250–251) formülü:
$$\text{Ön Net Sulama} = \max(0,\ ET_c - P_e)$$

Bu formül gerçek bir kök bölgesi tam su bütçesi değil, yalnızca **24 saatlik atmosferik su dengesi ($ET_c - P_e$)** hesabıdır:
- **Toprak su depolaması ve kök bölgesi açığı:** Hesaba katılmamıştır (fiziksel tarla kapasitesi, solma noktası ve sensör kalibrasyonu yoktur).
- **Yağış etkinliği:** Bu örnekte yağış `0.0 mm` olduğu için sorun yaratmaz; yağışlı günlerde kullanıcı katsayısına bağlıdır.
- **Yüzey akışı ve derine sızma:** Modellenmemiştir.
- **Sulama randımanı:** Yalnızca kullanıcı girerse brüt hesaba uygulanır; bu örnekte arka uçta `2.07 mm` hesaplanmış ancak ön yüzde gizli kalmıştır.

---

## 5. $ET_0$ Karşılaştırması Denetimi (`1.17 mm` vs. `1.1415 mm`)

- İki değer **birebir aynı 24 saatlik pencereyi** (`2026-12-19T01:00+01:00` – `2026-12-20T00:00+01:00`) ve aynı meteorolojik tahmin serisini kapsamaktadır.
- **`+0.0285 mm` (%2.5) farkın nedenleri:**
  1. **Saatlik ve Günlük Entegrasyon Farkı:** Open-Meteo `et0_fao_evapotranspiration` değeri 24 saatlik saatlik Penman-Monteith adımlarının toplamıdır (saatlik net radyasyon, rüzgar ve buhar basıncı açığı ayrı hesaplanır, gece/gündüz $G_{\text{hr}} \neq 0$ kullanılır). Yerel `calculate_daily_eto` ise günlük $T_{\min}/T_{\max}$, günlük ortalama $R_s$, günlük ortalama $u_2$ ve $G_{\text{day}} = 0$ kullanır.
  2. **Atmosferik Basınç:** Yerel hesaplama basıncı rakımdan (`39.0 m` $\rightarrow 100.84\text{ kPa}$, FAO-56 Denk. 7) kestirir; Open-Meteo ise sayısal hava tahmini yüzey basıncını kullanır.

---

## 6. Nihai Denetim Tablosu

| Görüntülenen Değer | Gerçek Kaynak | Formül | Yuvarlanmamış Değer | Doğrulama Sonucu | Bilimsel Sınırlama |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Open-Meteo ET0:** `1.17 mm` | Open-Meteo canlı API (`weather_forecast.py`, L314) | $\sum_{t=0}^{23} ET_{0,t}$ | `1.1700000000000002` | **VERIFIED** | Sayısal hava tahmini modeline bağlıdır. |
| **Yerel FAO-56 ET0:** `1.1415 mm` | `eto_calculator.py` (`calculate_daily_eto`, L180) | FAO-56 Denk. 6 (günlük) | `1.1414584376679222` | **MATHEMATICALLY CORRECT BUT ASSUMPTION-DEPENDENT** | Basınç rakımdan kestirilir; saatlik yerine günlük ortalama kullanır. |
| **Kc:** `1.15` | `crop_coefficients.json` (`tomato.kc.mid.value`) | Doğrudan tablo okuma | `1.15` | **VERIFIED** | Standart yarı nemli iklim ($\text{RH}_{\min}\approx \%45$, $u_2\approx 2\text{ m/s}$) varsayar; kış koşullarında (RH %74–95) yerel düzeltme gerekebilir. |
| **ETc:** `1.35 mm` | `crop_water_requirement.py` (`calculate_etc`, L168) | $1.17 \times 1.15$ | `1.3455` | **MATHEMATICALLY CORRECT BUT ASSUMPTION-DEPENDENT** | Ekranda `.toFixed(2)` ile `1.35` yuvarlanır; bitki su tüketimidir, sulama hacmi değildir. |
| **Tahmin Yağışı:** `0.00 mm` | Open-Meteo canlı API (`weather_forecast.py`, L315) | $\sum_{t=0}^{23} P_t$ | `0.0` | **VERIFIED** | Tahmin belirsizliğine tabidir. |
| **Etkili Yağış:** `0.00 mm` | `irrigation_recommendation.py` (L231–233) | $P=0 \Rightarrow P_e=0$ | `0.0` | **VERIFIED** | Yağış `0.0 mm` olduğu için `effective_precip_fraction=0` sonucu etkilememiştir. |
| **Ön Net Sulama:** `1.35 mm` | `irrigation_recommendation.py` (L251) | $\max(0,\ 1.3455 - 0.0)$ | `1.3455` | **MATHEMATICALLY CORRECT BUT ASSUMPTION-DEPENDENT** | Gerçek kök bölgesi su bütçesi değil, yalnızca $ET_c - P_e$ atmosferik dengesidir; toprak su depolaması yoksayılır. |
| **Brüt Sulama:** *(Ekranda yok)* | `irrigation_recommendation.py` (L255) | $1.3455 / 0.65$ | `2.0700000000000003` | **NOT VERIFIED** *(UI eksik + randıman varsayımı)* | `0.65` kullanıcı varsayımıdır; arka uçta hesaplanıp `assumptions`'da yazılmasına rağmen ön yüz kartlarında gösterilmemektedir. |

---

## 7. Sunum İçin Nihai Karar (*Verdict*)

**Evet, ancak yalnızca "24 saatlik ön atmosferik su dengesi" olarak ve aşağıdaki şartlarla bilimsel olarak savunulabilir:**

1. Sunumda `1.35 mm` değerinin **kesin bir sulama reçetesi değil**, yalnızca $ET_c - P_e$ (`1.3455 mm` yuvarlanmış) **ön atmosferik su tüketimi dengesi** olduğu açıkça vurgulanmalıdır.
2. `0` ve `0.65` değerlerinin sistem varsayılanı değil, **kullanıcı tarafından girilen test varsayımları** olduğu; gerçek tarla için `0.65` sulama randımanının doğrulanmadığı belirtilmelidir.
3. Kış mevsimi (`19 Aralık`, yüksek bağıl nem `%74–95`) koşullarında FAO-56 Tablo 12 $K_c$ değerinin standart iklim varsayımından sapabileceği ve fiziksel toprak su kapasitesi olmadığı için kök bölgesi su açığının hesaplanamadığı dürüstçe ifade edilmelidir.
4. Teknik bir iyileştirme notu olarak, arka uçta hesaplanan `gross_irrigation_mm` (`2.07 mm`) değerinin ön yüz KPI kartlarına eklenmesi önerilir (bu denetimde koda dokunulmamıştır).
