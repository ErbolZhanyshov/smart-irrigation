# Keşifsel Veri Analizi (EDA) Aşama 2: Dağılım Analizi Raporu (Distribution Analysis)

**Analiz edilen veri setleri:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (salt okunur; Bölge 3 hariç tutulmuş ve arşivlenmiştir).  
**Notebook:** [02_distribution_analysis.ipynb](file:///Users/bozui/smart-irrigation/notebooks/02_distribution_analysis.ipynb)  
**Tablolar (`reports/eda/phase_2/`):** [distribution_statistics.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_2/distribution_statistics.csv), [skewness_summary.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_2/skewness_summary.csv), [kurtosis_summary.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_2/kurtosis_summary.csv)  
**Grafikler (`reports/figures/eda/phase_2/`):** `hist_kde_zone_{1,2,4,5}.png`, `kde_comparison_by_feature.png`, `boxplots_by_feature.png`, `zero_inflated_distributions.png`

*(Not: Basıklık (Kurtosis), Fisher fazlalık basıklığı olarak raporlanmıştır; Normal dağılım = 0,0. Eksik değerler değişken bazında hariç tutulmuş, sıfır olarak alınmamıştır.)*

---

## 1. Bölgelere Göre Çarpıklık (Skewness) ve Fazlalık Basıklığı (Excess Kurtosis) Özeti

| Değişken | B1 Çarp. / Bas. | B2 Çarp. / Bas. | B4 Çarp. / Bas. | B5 Çarp. / Bas. |
|---|---|---|---|---|
| `soil_moisture` | +0,87 / −0,72 | +1,25 / +0,08 | −0,37 / −0,54 | −1,19 / −0,09 |
| `soil_temperature_0-7cm` | −0,29 / −0,07 | −0,35 / −0,15 | −0,27 / −0,05 | −0,27 / −0,31 |
| `soil_temperature_7-18cm` | −2,05 / +4,31 | −1,41 / +0,85 | −1,99 / +3,57 | −1,25 / +0,25 |
| `ec` | +0,71 / −1,01 | +0,57 / −1,25 | +1,49 / +4,82 | +0,92 / +7,22 |
| `ph` | +0,65 / −0,97 | +0,91 / +0,29 | −1,42 / +1,51 | −0,001 / −0,18 |
| `weather_temp` | −0,49 / +0,40 | −0,49 / +0,27 | −0,43 / +0,31 | −0,37 / +0,02 |
| `weather_humidity` | +0,23 / −0,97 | +0,01 / −1,06 | +0,12 / −1,06 | −0,03 / −1,03 |
| `weather_rain` | +29,67 / +1032,9 | +27,95 / +1006,7 | +31,53 / +1261,6 | +27,39 / +1068,1 |
| `irrigation_duration_minutes` | +5,32 / +26,68 | +4,43 / +17,90 | +3,29 / +8,99 | +8,19 / +67,68 |

---

## 2. İstatistiksel Yorumlama

### Yaklaşık Simetrik Değişkenler
- **`weather_temp`** (`çarpıklık −0,37 ile −0,49`) ve **`soil_temperature_0-7cm`** (`−0,27 ile −0,35`) yaklaşık simetriktir.
- **`weather_humidity`** neredeyse simetriktir (`−0,03 ile +0,23`), ancak günlük nem salınımları nedeniyle basık/düz (platykurtic, `basıklık ≈ −1,0`) bir yapı gösterir.
- **`ph` (Bölge 5)** neredeyse tam simetriktir (`çarpıklık = −0,001`, `basıklık = −0,18`).

### Güçlü Çarpık Değişkenler
- **`weather_rain`** (`+27,4 ile +31,5`) ve **`irrigation_duration_minutes`** (`+3,29 ile +8,19`) **aşırı sağa çarpık ve sıfır yığılmalıdır (zero-inflated)** (`%89,6–92,4` yağış sıfırı; `%91,6–98,1` sulama sıfırı).
- **`soil_temperature_7-18cm`** tüm bölgelerde **güçlü sola çarpıktır** (`−1,25 ile −2,05`), çünkü yaz platosundaki `27–29 °C` kümelenmesi ve ilkbahar soğuk kuyruğu bir aradadır.
- **`ec`** (Bölge 4: `çarpıklık +1,49`, `basıklık +4,82`; Bölge 5: `basıklık +7,22`) sağ kuyruk sıçramalarına sahiptir.
- **`soil_moisture`**, Bölge 2'de güçlü sağa çarpık (`+1,25`), Bölge 5'te ise güçlü sola çarpıktır (`−1,19`).

### Çok Tepeli (Multimodal) Dağılımlar
- **`soil_moisture`**, Bölge 1, 2 ve 4'te **2 KDE tepesi** gösterir (kuru taban ve sulama/yağış sonrası ıslak rejim).
- **`ec`** ve **`ph`**, Bölge 1 ve 2'de **2 KDE tepesi** gösterir.
- **`soil_temperature_7-18cm`**, Bölge 2 ve 5'te **3 KDE tepesi** gösterir.

### En Geniş Dağılımlar ve Bölgeler Arası Farklar
- En geniş `soil_moisture` yayılımı Bölge 5'te (`std = %25,79`, aralık `%0–100`), en geniş `soil_moisture` IQR'ı Bölge 1'de (`%26,46`), en geniş `ec` IQR'ı Bölge 2'de (`216,0`, `%32,92` eksik veri ile) ve en geniş `ph` yayılımı Bölge 1'dedir (`std = 0,68`).
- Toprak özellikleri bölgeler arasında belirgin biçimde ayrışırken, ortak hava durumu değişkenlerinin dağılım şekilleri benzerdir.
