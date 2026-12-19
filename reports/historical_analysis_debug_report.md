# Geçmiş Veri Analizi Hata Ayıklama (Debugging) Raporu

Bu rapor, **Geçmiş Veri Analizi** özelliğinde *"seçilen günlerin yetersiz olarak işaretlenmesi"* şikayeti üzerine yapılan teknik incelemeyi, zorunlu yeniden üretim (*reproduction*) testlerini, kod hatası ile gerçek veri yetersizliği arasındaki ayrımı ve uygulanan küçük UX iyileştirmesini belgelemektedir.

---

## 1. İncelenen Bileşenler ve Kontroller

`src/services/historical_analysis.py` ve `src/irrigation/eto_calculator.py` üzerinde şu kontroller yapılmıştır:
1. **Zaman Damgası ve Tarih Gruplama:** `pd.read_csv(..., parse_dates=["ts"])` ile naive yerel zaman damgaları okunur; herhangi bir zaman dilimi kaydırması yapılmaz, gözlemler başka günlere kaymaz.
2. **Gözlem Sayımı:** `calculate_daily_eto_from_10min` (`eto_calculator.py`) yalnızca 5 zorunlu meteoroloji sütununda (`weather_temp`, `weather_humidity`, `weather_radiation`, `weather_wind_speed`, `weather_pressure`) eksik olmayan satırları sayar (`valid_obs >= 120`); `soil_moisture` eksikliği nedeniyle meteoroloji satırı atılmaz ve yinelenen zaman damgası silme hatası yoktur.
3. **Tarih Filtresi:** `analyze_historical_period` içinde `(ts.dt.date >= start_d) & (ts.dt.date <= end_d)` filtresi başlangıç ve bitiş günlerini kapsar.
4. **Eşik Sırası:** `min_observations_per_day=120` eşiği, eksik meteoroloji değerleri filtrelendikten sonra uygulanır (bilimsel olarak doğrudur).

---

## 2. Zorunlu Yeniden Üretim Testi (Bölge 1 — `2025-07-24` ile `2025-07-28`)

| Tarih | Toplam Satır | Benzersiz `ts` | Tam Meteoroloji Satırı | `eto_calculator` Durumu | Hesaplanan $ET_0$ (mm/gün) | Domates `mid` $ET_c$ (mm/gün) | Yağış (mm) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **`2025-07-24`** | `144` | `144` | `144` | `ok` (`valid`) | **`6.21`** (`6.2092`) | **`7.14`** | `0.00` |
| **`2025-07-25`** | `100` | `100` | `100` | `insufficient_observations` | `None` | `None` | `None` |
| **`2025-07-26`** | `109` | `109` | `109` | `insufficient_observations` | `None` | `None` | `None` |
| **`2025-07-27`** | `144` | `144` | `144` | `ok` (`valid`) | **`5.97`** (`5.9705`) | **`6.87`** | `0.00` |
| **`2025-07-28`** | `144` | `144` | `144` | `ok` (`valid`) | **`5.90`** (`5.8967`) | **`6.78`** | `0.10` |

- **5 Günlük Dönem Özeti:** **3 geçerli gün**, **2 yetersiz gün**, Dönem $ET_0 = \mathbf{18.08\text{ mm}}$, Dönem $ET_c = \mathbf{20.79\text{ mm}}$, Yağış = $\mathbf{0.10\text{ mm}}$.
- Önceki bağımsız doğrulama sonuçlarıyla **%100 birebir eşleşmektedir**.

---

## 3. Kök Neden: Kod Hatası mı, Gerçek Veri Yetersizliği mi?

- **Arka Uç Hesaplama Hatası YOKTUR:** `eto_calculator.py` ve `historical_analysis.py` doğru çalışmaktadır.
- **Gerçek Kaynak Veri Yetersizliği:** Tüm 4 bölgede (`zone_1`, `zone_2`, `zone_4`, `zone_5`) **`2025-07-24` tarihinden önceki** günlerin tamamı (`2025-02-11` – `2025-07-23`, yaklaşık 140+ gün) kaynak CSV dosyasında günde yalnızca 1–12 satır (yani `< 120` gözlem) içermektedir.
  - Bölge 1 geçerli $ET_0$ günleri: `2025-07-24` – `2025-09-03` (`36/179` gün)
  - Bölge 2 geçerli $ET_0$ günleri: `2025-07-24` – `2025-09-22` (`54/185` gün)
  - Bölge 4 geçerli $ET_0$ günleri: `2025-07-24` – `2025-09-22` (`57/202` gün)
  - Bölge 5 geçerli $ET_0$ günleri: `2025-07-24` – `2025-09-20` (`51/195` gün)
- **Kullanıcı Arayüzü (UX) Eksikliği:** Ön yüz (`historical.js`) toplam veri aralığını (`2025-02-28` – `2025-09-04`) gösteriyor ancak geçerli $ET_0$ günlerinin hangi alt aralıkta yoğunlaştığını (`2025-07-24` sonrası) açıkça belirtmiyordu; bu nedenle ilkbahar/yaz başı tarihlerini seçen kullanıcılar tüm günleri yetersiz görüyordu.

---

## 4. Uygulanan En Küçük Güvenli İyileştirme ve Testler

- **`src/services/historical_analysis.py` (`get_available_dates`):** Yanıta `first_valid_date` ve `last_valid_date` alanları eklendi.
- **`app/static/js/historical.js` (`loadAvailableDatesForZone`):** Bilgilendirme metni *"Geçerli ET0 günleri (≥120 gözlem): 2025-07-24 – 2025-09-03 (36 gün; önceki tarihlerde kaynak veri seyrektir)"* şeklinde güncellendi.
- **Regresyon Testleri (`tests/test_historical_analysis.py`):** `2025-07-24` günü için geçerli $ET_0 = 6.21\text{ mm}$ ve `first_valid_date == "2025-07-24"` doğrulamaları çalıştırıldı.
- **Test Sonucu:** `74 passed, 0 failed` (`1.69s`), `JS syntax OK`.
