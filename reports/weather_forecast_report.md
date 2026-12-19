# Open-Meteo Hava Durumu Tahmini Entegrasyonu Raporu

Bu rapor, Akıllı Sulama Sistemi için geliştirilen Open-Meteo Forecast API entegrasyonunu (`src/services/weather_forecast.py`) ve FastAPI uç noktasını (`GET /api/weather/forecast`) belgelemektedir. Bu aşamada henüz $ET_c$ veya sulama suyu hacmi hesaplanmamaktadır.

---

## 1. API Kullanımı ve Uç Nokta

- **Harici Kaynak:** `https://api.open-meteo.com/v1/forecast`
- **Uygulama Uç Noktası:** `GET /api/weather/forecast`
- **Sorgu Parametreleri:**
  - `latitude` (varsayılan: `40.335`) — Tarım alanı enlemi (`[-90, 90]`)
  - `longitude` (varsayılan: `17.997`) — Tarım alanı boylamı (`[-180, 180]`)
  - `elevation_m` (isteğe bağlı) — Rakım (m); verilmezse API yanıtındaki `elevation` veya varsayılan `33.0 m` kullanılır
  - `timezone` (varsayılan: `"auto"`) — Zaman dilimi (`auto` veya IANA zaman dilimi)
  - `include_comparison` (varsayılan: `true`) — API $ET_0$ değeri ile yerel FAO-56 hesaplamasının karşılaştırması

---

## 2. Alınan Değişkenler ve Birimler

Sonraki **24 saat** (`forecast_hours=24`, `wind_speed_unit=kmh`) için saatlik olarak şu 6 değişken çekilir:

| Değişken | Birim | Açıklama |
| :--- | :--- | :--- |
| `temperature_2m` | $^\circ\text{C}$ | 2 m yükseklikte hava sıcaklığı |
| `relative_humidity_2m` | `%` | 2 m yükseklikte bağıl nem |
| `wind_speed_10m` | $\text{km/h}$ | 10 m yükseklikte rüzgar hızı |
| `shortwave_radiation` | $\text{W/m}^2$ | Kısa dalga güneş radyasyonu |
| `precipitation` | $\text{mm}$ | Saatlik yağış miktarı |
| `et0_fao_evapotranspiration` | $\text{mm}$ | Open-Meteo tarafından hesaplanan saatlik FAO-56 $ET_0$ |

---

## 3. Konum Varsayımları ve Zaman Dilimi Yönetimi

- **Varsayılan Konum:** Kullanıcının bulunduğu konum yerine tarımsal veri setinin toplandığı **Arnesano, Lecce, İtalya** (`latitude = 40.335`, `longitude = 17.997`, `elevation = 33.0 m`) varsayılan kabul edilmiştir.
- **Yapılandırılabilirlik:** `latitude` ve `longitude` parametreleri uç noktada açıkça yapılandırılabilir; ileride başka bir tarım alanı seçilebilir.
- **Zaman Dilimi Farkındalığı:** `timezone=auto` ile API'den dönen `utc_offset_seconds` bilgisi her saatlik zaman damgasına (`+02:00` gibi) eklenerek zaman dilimi farkındalıklı (*timezone-aware*) ISO-8601 zaman damgaları üretilir.

---

## 4. Hata, Eksik Veri ve Yöntem Ayrımı

1. **Eksik veya Kısmi 24 Saatlik Pencere:** 24 saatten az veri döndüğünde veya `et0_fao_evapotranspiration` / `precipitation` serisinde `null` değer bulunduğunda `status = "incomplete_forecast"` atanır, ilgili 24 saatlik toplam `null` bırakılır ve `warnings` listesinde açık uyarı verilir.
2. **API Hataları ve Zaman Aşımı:** HTTP hataları (`502`), bağlantı hataları (`502`), zaman aşımı (`504`) ve Open-Meteo `{"error": true}` yanıtları `WeatherForecastError` ile yakalanarak uygun HTTP durum koduna dönüştürülür.
3. **API $ET_0$ ile Yerel FAO-56 $ET_0$ Ayrımı:** Open-Meteo'nun saatlik `et0_fao_evapotranspiration` toplamı (`summary_24h.total_et0_24h_mm`) ile `src/irrigation/eto_calculator.py` üzerinden hesaplanan günlük FAO-56 Penman-Monteith değeri (`et0_method_comparison.local_fao56_24h_mm`) **hiçbir zaman sessizce karıştırılmaz**; ayrı alanlarda raporlanır.

---

## 5. Sınırlamalar

- Open-Meteo saatlik `et0_fao_evapotranspiration` toplamı saatlik adımlarla, yerel `eto_calculator.py` ise günlük $T_{\min}/T_{\max}$ ve ortalama radyasyonla hesaplandığından iki yöntem arasında yöntem/adım kaynaklı fark oluşabilir.
- Open-Meteo'nun istenen 6 değişkeni arasında yüzey basıncı yer almadığından, yerel karşılaştırmada atmosferik basınç rakımdan (FAO-56 Denk. 7) kestirilmektedir.
- Tahmin verileri harici bir servise bağlıdır; çevrimdışı veya ağ kesintisi durumunda uç nokta `502`/`504` döner.

---

## 6. Örnek Çıktı (Mocked Test Yanıtından)

```json
{
  "source": "Open-Meteo Forecast API",
  "status": "ok",
  "location": {
    "name": "Arnesano, Lecce, Italy",
    "is_default_dataset_location": true,
    "latitude": 40.335,
    "longitude": 17.997,
    "elevation_m": 33.0,
    "timezone": "Europe/Rome",
    "utc_offset_seconds": 7200
  },
  "window": {
    "start_time": "2025-07-24T00:00:00+02:00",
    "end_time": "2025-07-24T23:00:00+02:00",
    "hours_received": 24,
    "expected_hours": 24,
    "is_complete_24h": true
  },
  "summary_24h": {
    "total_et0_24h_mm": 3.15,
    "total_precipitation_24h_mm": 1.4,
    "temp_min_c": 22.0,
    "temp_max_c": 32.0,
    "rh_min_pct": 35.0,
    "rh_max_pct": 80.0
  },
  "et0_method_comparison": {
    "comparable": true,
    "api_et0_24h_mm": 3.15,
    "local_fao56_24h_mm": 5.164,
    "difference_mm": -2.014,
    "estimated_pressure_kpa": 100.911
  }
}
```
