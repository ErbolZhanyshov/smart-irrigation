# 4. Geçmiş Veri Analizi ve Canlı Tahmin Modları

## Geçmiş Veri Analizi Adımları (`Geçmiş Veri Analizi` Sekmesi)
1. Kullanıcı sulama bölgesini seçer (`zone_1`, `zone_2`, `zone_4`, `zone_5`).
2. Sistem temizlenmiş CSV dosyasından geçerli tarih aralığını ve her günün gözlem yeterliliğini (`/api/historical/available-dates`) getirir.
3. Kullanıcı tarih aralığı, ürün ve gelişim dönemini seçer.
4. Sistem yalnızca `≥ 120` geçerli 10 dakikalık gözleme sahip günlerde FAO-56 $ET_0$ hesaplar; eksik günleri `unavailable` olarak işaretler ve toplamda `0` saymaz.
5. Seçili ürünün $K_c$ katsayısı ile $ET_c = ET_0 \times K_c$ hesaplanır.
6. Günlük yağış ERA5 enterpolasyon düzeltmesiyle ($\overline{\text{weather\_rain}} \times 24$) hesaplanır.
7. Toprak nemi istatistikleri (`min`, `ort`, `maks`, eğilim) özetlenir.
8. İsteğe bağlı olarak seçilen ML modeli ile sızıntısız 24 saatlik nem tahmini üretilip `ts + 24h` gerçekleşen nemle karşılaştırılır.

## Yağış Düzeltmesi ve 120 Gözlem Kuralı
- **Yağış Kuralı:** `weather_rain` sütunu saatlik ERA5 yağışının (`mm/saat`) 10 dakikalık ızgaraya enterpole edilmiş halidir. Bu nedenle 144 satırı doğrudan toplamak yağışı **6 kat** fazla sayar; doğru formül `mean(weather_rain) × 24`'tür.
- **120 Gözlem Kuralı:** Tam bir günde 144 gözlem beklenir. En az 120 geçerli gözlem (%83.3 kapsama) olmayan günler yanlı $T_{\min}/T_{\max}$ ve radyasyon ortalaması üretmemek için dışlanır.

## Canlı Hava Tahmini Modu (`Sulama Önerisi` Sekmesi)
- Open-Meteo Forecast API (`https://api.open-meteo.com/v1/forecast`) üzerinden gelecek 24 saatin saatlik meteoroloji ve $ET_0$ tahminini çeker.
- Tarihsel gözlem verisi ile gelecek tahmin verisi hiçbir zaman sessizce karıştırılmaz.
