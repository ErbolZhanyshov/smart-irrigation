# Keşifsel Veri Analizi (EDA) Aşama 3: Korelasyon Analizi Raporu (Correlation Analysis)

**Analiz edilen veri setleri:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (salt okunur; Bölge 3 hariç tutulmuş ve arşivlenmiştir).  
**Notebook:** [03_correlation_analysis.ipynb](file:///Users/bozui/smart-irrigation/notebooks/03_correlation_analysis.ipynb)  
**Tablolar (`reports/eda/phase_3/`):** [pearson_correlations_by_zone.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/pearson_correlations_by_zone.csv), [spearman_correlations_by_zone.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/spearman_correlations_by_zone.csv), [soil_moisture_correlations.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/soil_moisture_correlations.csv), [correlation_sample_counts.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/correlation_sample_counts.csv)  
**Grafikler (`reports/figures/eda/phase_3/`):** `pearson_heatmap_zone_{1,2,4,5}.png`, `spearman_heatmap_zone_{1,2,4,5}.png`, `soil_moisture_correlation_comparison.png`, `strongest_correlations_summary.png`

*Kapsam notu:* Yalnızca eş zamanlı (contemporaneous) korelasyonlar hesaplanmıştır (gecikmeli değişken, gelecek hedefi veya kalite bayrağı yoktur). `water_vol_past_4h`, `irrigation_duration_minutes` değişkeninin 4 saatlik gecikmeli toplamı olduğu için hariç tutulmuştur. İkili tam gözlemler (pairwise complete) kullanılmıştır.

---

## 1. Bölgelere Göre Toprak Nemi Korelasyonları (`Pearson r` / `Spearman rho` / `N`)

| Özellik | Bölge 1 (`r` / `rho` / `N`) | Bölge 2 (`r` / `rho` / `N`) | Bölge 4 (`r` / `rho` / `N`) | Bölge 5 (`r` / `rho` / `N`) |
|---|---|---|---|---|
| `ec` | **+0,926 / +0,953** (9.531) | **+0,939 / +0,943** (8.002) | **+0,573 / +0,582** (12.676) | **+0,685 / +0,575** (9.457) |
| `ph` | **+0,845 / +0,752** (9.531) | **+0,771 / +0,800** (11.929) | −0,177 / −0,110 (12.676) | +0,235 / **+0,427** (11.371) |
| `irrigation_duration_minutes` | +0,222 / +0,207 (9.531) | +0,292 / +0,265 (11.929) | +0,190 / +0,202 (12.676) | +0,097 / +0,126 (11.373) |
| `weather_rain` | −0,024 / −0,057 (9.531) | +0,045 / +0,167 (11.929) | +0,041 / +0,139 (12.676) | +0,056 / +0,222 (11.373) |
| `weather_humidity` | −0,382 / −0,471 (9.531) | −0,044 / −0,188 (11.929) | −0,279 / −0,346 (12.676) | −0,198 / −0,254 (11.373) |
| `weather_radiation` | +0,365 / +0,389 (9.531) | +0,117 / +0,193 (11.929) | +0,255 / +0,384 (12.676) | +0,178 / +0,417 (11.373) |
| `weather_temp` | +0,113 / +0,230 (9.531) | **−0,506** / −0,220 (11.929) | +0,033 / +0,156 (12.676) | −0,103 / −0,109 (11.373) |
| `soil_temperature_0-7cm` | +0,109 / +0,230 (9.531) | **−0,506** / −0,194 (11.929) | +0,015 / +0,123 (12.676) | −0,118 / −0,144 (11.373) |
| `soil_temperature_7-18cm` | −0,278 / +0,045 (9.531) | **−0,790 / −0,175** (11.929) | −0,217 / +0,118 (12.676) | −0,259 / −0,193 (11.373) |
| `weather_pressure` | +0,281 / +0,240 (9.531) | +0,075 / −0,167 (11.929) | −0,288 / −0,210 (12.676) | −0,243 / −0,177 (11.373) |
| `weather_wind_speed` | +0,257 / +0,291 (9.531) | +0,222 / +0,218 (11.929) | +0,159 / +0,207 (12.676) | +0,128 / +0,206 (11.373) |

---

## 2. Temel Bulgular
- **En güçlü pozitif korelasyonlar:** Tüm bölgelerde `soil_moisture` ile `ec` (`r = +0,57 ile +0,94`, `rho = +0,57 ile +0,95`); Bölge 1 ve 2'de `soil_moisture` ile `ph` (`r = +0,845` ve `+0,771`); ortak hava bloğunda `soil_temperature_0-7cm` ile `weather_temp` (`r ≈ +0,94`).
- **En güçlü negatif korelasyonlar:** Ortak hava bloğunda `weather_temp` ile `weather_humidity` (`r = −0,79`, `rho = −0,84`) ve `weather_humidity` ile `weather_radiation` (`r = −0,79`, `rho = −0,82`); Bölge 2'de `soil_moisture` ile `soil_temperature_7-18cm` (`r = −0,790`).
- **Zayıf eş zamanlı korelasyonlar:** `weather_rain` (`r = −0,024 ile +0,056`) ve `irrigation_duration_minutes` (`r = +0,097 ile +0,292`). Sıfır yığılması (%90–98) ve nem tepkisinin gecikmeli (lagged) gerçekleşmesi nedeniyle eş zamanlı ilişki düşüktür.
- **Pearson vs. Spearman farkları:** Bölge 2'de `soil_moisture`–`soil_temperature_7-18cm` arasında Pearson `r = −0,7904`, Spearman `rho = −0,1750` çıkmıştır (`0,615` fark). İlkbahar soğuk kuyruğu doğrusal eğimi yapay olarak büyütmektedir.

## 3. Sınırlılıklar
1. Bölge 2 (`%32,9` eksik, `n = 8.002`) ve Bölge 5 (`%20,0` eksik, `n = 9.457`) EC korelasyonları sezon sonu dönemini kapsamaz.
2. Hava durumu ve toprak sıcaklığı verileri dört bölgede ortak kaynaktan gelmektedir.
3. Korelasyon nedensellik anlamına gelmez; gecikmeli etkiler ayrı bir aşamada incelenmelidir.
