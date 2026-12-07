# Keşifsel Veri Analizi (EDA) Aşama 4: Zamansal Analiz Raporu (Temporal Analysis)

**Analiz edilen veri setleri:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (salt okunur; Bölge 3 hariç tutulmuş ve arşivlenmiştir).  
**Betik:** [eda_phase_4.py](file:///Users/bozui/smart-irrigation/src/data/eda_phase_4.py)  
**Notebook:** [04_temporal_analysis.ipynb](file:///Users/bozui/smart-irrigation/notebooks/04_temporal_analysis.ipynb)  
**Tablolar (`reports/eda/phase_4/`):** `daily_hourly_profile.csv`, `weekly_trends.csv`, `irrigation_event_response.csv`, `rain_event_response.csv`, `lag_correlations.csv`  
**Grafikler (`reports/figures/eda/phase_4/`):** `01_soil_moisture_timeseries_by_zone.png` – `06_lag_correlations.png`

*Metodoloji notu:* Uzun zaman boşlukları (`> 30 dk`) grafiklerde kesilmiş, olay pencerelerinde (`> 60 dk` kesintilerde) atlanmıştır. Tüm gecikmeli analizler 10 dakikalık satır sayısına göre değil, **gerçek zaman damgası (`ts - τ`)** eşleştirmesiyle yapılmıştır.

---

## 1. Zaman Serisi, Günlük ve Haftalık Eğilimler

- **Mevsimsel Seyir:**
  - **Bölge 1 ve Bölge 2:** İlkbahar başında (~%45–60) daha nemli olan toprak, Mayıs–Haziran sonrasında kuru bir tabana (~%15–25) inmekte ve yalnızca sulama/yağış olaylarıyla geçici tepe noktaları oluşturmaktadır.
  - **Bölge 4:** Tüm sezon boyunca yüksek ve görece dar bir bantta (%65–100) tutulmaktadır.
  - **Bölge 5:** Temmuz ortasına kadar yüksek nemli (~%65–85) seyretmekte, Ağustos–Eylül döneminde kademeli olarak kuruyarak Eylül ortasında %0–20 bandına gerilemektedir.
- **Gün İçi (Saatlik) Örüntü:** Toprak nemi sabah ve öğlen/öğleden sonra sulama saatlerinde (06:00 ve 12:00–16:00 civarı) yükselmekte, gece boyunca kademeli azalmaktadır.

---

## 2. Sulama ve Yağış Etkisi (Olay Analizi)

Öncesinde en az 60 dk sıfır olan olay başlangıçları ($t_0$) etrafında gerçek zamanlı ortalama toprak nemi değişimleri ($\Delta\text{Nem}$, yüzde puan):

### Sulama Olayları
| Bölge | +10 dk | +20 dk | +30 dk | +60 dk | Tepe Süresi |
|---|---:|---:|---:|---:|---|
| **Bölge 1** | +7,92 | +10,27 | +11,45 | **+12,50** | ~60 dakika |
| **Bölge 2** | +2,25 | +3,22 | +4,03 | **+6,72** | ~60 dakika (3 saat yüksek) |
| **Bölge 4** | +3,26 | +5,20 | **+5,60** | +5,19 | ~30 dakika |
| **Bölge 5** | +5,54 | **+7,23** | +3,45 | +0,49 | ~20 dakika (hızlı süzülme) |

- **Bölgeler arası farklar:** Bölge 1 kuru tabandan başladığı için sulamaya en büyük mutlak artışı (+12,50 puan) vermektedir. Bölge 4 zaten doygunluğa yakın (%77–80) olduğundan artışı +5,60 puanla sınırlıdır. Bölge 5'te artış 20. dakikada tepe yapıp 60. dakikada sönümlenmektedir (hızlı drenaj veya sensör tepki farkı).

### Yağış Olayları
- **Bölge 2** (`+30 dk: +4,03` puan) ve **Bölge 5** (`+20 dk: +2,51` puan) yağış sonrasında belirgin kısa süreli nem artışı göstermektedir.
- **Bölge 1** (~`0` / hafif negatif) ve **Bölge 4** (`+30 dk: +0,33` puan) ortalamada zayıf tepki göstermektedir. Bölge 4'ün zaten ıslak olması bunu açıklayabilir; Bölge 1 içinse yağışın ortak meteoroloji kaynağından gelmesi (yerel yağış farkı veya örtü altı/sera koşulları) olasıdır (doğrulanmaya muhtaçtır).

---

## 3. Gecikmeli İlişki Analizi (Lag Analysis — Spearman $\rho$)

| Değişken | En Güçlü Gecikme ($\tau$) | Bölge 1 | Bölge 2 | Bölge 4 | Bölge 5 |
|---|---|---:|---:|---:|---:|
| `irrigation_duration_minutes` | **10–30 dk** (0,17–0,50 sa) | +0,238 | +0,270 | +0,294 | +0,155 |
| `weather_rain` | **0–10 dk** (0–0,17 sa) | −0,087 (0,5–1 sa) | +0,167 (0 sa) | +0,141 (2 sa) | **+0,245** (10 dk) |
| `weather_humidity` | **1–2 sa** & **24 sa** | **−0,611** (1 sa) | **−0,339** (2 sa) | **−0,415** (24 sa) | −0,254 (0 sa) |
| `weather_temp` | **1 sa** & **24 sa** | **+0,486** (1 sa) | −0,220 (0 sa) | +0,369 (24 sa) | −0,232 (10 dk) |

- **Önemli gözlem:** `weather_humidity` ve `weather_temp` korelasyonları 1–2 saatte güçlenip 12. saatte (ters gece/gündüz fazı) sıfıra yaklaşmakta ve **24. saatte yeniden yükselmektedir**. Bu durum, sıcaklık veya nemin doğrudan toprak nemini artırmasından değil, **günlük sulama saatlerinin gün içi sıcaklık/nem döngüsüyle aynı saatlere denk gelmesinden** kaynaklanmaktadır. Korelasyon nedensellik olarak yorumlanmamalıdır.

---

## 4. Veri Sınırlılıkları
1. **Zaman boşlukları:** 30 dakikadan uzun yüzlerce kesinti nedeniyle olay analizi ve gecikmeli eşleştirme yalnızca kesintisiz gözlem çiftlerini kullanabilmektedir.
2. **Ortak hava kaynağı:** `weather_rain`, `weather_temp` ve `weather_humidity` dört bölgede ortak kaynaktan gelmektedir.
3. **Sezon sonu EC eksikliği:** Bölge 2 (%32,9) ve Bölge 5 (%20,0) EC verileri sezon sonunda eksiktir.
4. **Nedensellik sınırı:** Gözlemsel gecikmeli korelasyonlar sulama programı periyodikliğinden etkilenir; nedensellik kurmaz.
