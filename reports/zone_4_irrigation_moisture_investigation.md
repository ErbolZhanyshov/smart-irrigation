# Bölge 4 – Sulama Süresi ve Toprak Nemi İlişkisi Araştırması

## 1. Araştırmanın Amacı
Bu araştırmanın amacı, Bölge 4'te hem ortalama toprak neminin (`%76,73`) hem de toplam sulama süresinin (`9.163` dakika) diğer bölgelerden (Bölge 1, 2 ve 5) belirgin şekilde yüksek olmasının nedenlerini yalnızca mevcut temizlenmiş gözlemlere dayanarak incelemek; sulama olayları öncesi ve sonrası nem dinamiklerini, süre–nem ilişkisini ve karıştırıcı faktörleri ortaya koymaktır.

---

## 2. Kullanılan Veri Dosyaları ve Sütunlar
- **Ana dosya:** `data/processed/cleaned/zone_4_cleaned.csv` (`12.676` satır, `26` sütun; `soil_moisture` sütununda `0` eksik değer).
- **Karşılaştırma dosyaları:** `data/processed/cleaned/zone_1_cleaned.csv` (`9.531`), `zone_2_cleaned.csv` (`11.929`), `zone_5_cleaned.csv` (`11.814`).
- **İncelenen temel sütunlar:** `ts`, `soil_moisture`, `irrigation_duration_minutes`, `weather_rain`, `weather_temp`, `weather_humidity`, `water_vol_past_4h`.
- **Grafikler (`reports/figures/zone_4_investigation/`):**
  - `01_zone4_irrigation_event_profile.png`
  - `02_zone4_duration_vs_moisture_gain.png`
  - `03_zone4_confounders_and_comparison.png`

---

## 3. Ölçüm Zamanlarının İncelenmesi
- **Zaman kapsamı ve sıklık:** Bölge 4 verisi `2025-03-01 07:10:00` ile `2025-09-23 14:40:00` arasında (`207` takvim günü, veri içeren `202` gün) yer almaktadır. Tüm zaman damgaları `:00, :10, :20, :30, :40, :50` dakika dilimlerinde hizalanmıştır.
- **Gerçek zaman aralıkları:** `12.675` aralığın `11.689`'u (`%92,2`) `10` dakika iken, `641` aralık `> 30` dakikadır (en uzun kesinti `4.180` dk = `69,7` saat). Yani örnekleme düzenli 10 dakika varsayılamaz.
- **Sulama kayıtlarının yapısı:** Veri setinde ayrı bir "aktüatör açılış/kapanış zaman damgası" bulunmamaktadır; bunun yerine her 10 dakikalık zaman dilimindeki aktif sulama dakikası (`0–10` tam sayı) `irrigation_duration_minutes` sütununda tutulmaktadır (`1.060` pozitif kayıt: `744`'ü tam `10` dk, `316`'sı `1–9` dk kısmi sulama).
- **Sulama olaylarının gruplanması:** Bitişik (`≤ 10` dk aralıklı) pozitif kayıtlar tek bir sulama olayı olarak birleştirildiğinde **310 ayrı sulama olayı** ortaya çıkmaktadır (ortalama olay süresi `29,56` dk, en uzun kesintisiz blok `15` kayıt / `150` dk). Sulama olayları en çok saat `06:00` (`142` kayıt) ve `11:00–16:00` arasında yoğunlaşmaktadır.
- **Zamanlama örtüşmesi:** `310` olayın `185`'inde sulama başlangıcının hemen öncesindeki `-10` dk diliminde ölçüm yoktur (`n = 125` olayda `-10` dk ölçümü vardır). Bu durum olay başlangıcından hemen önceki veri boşluklarını göstermektedir.

---

## 4. Sulama Öncesi ve Sonrası Toprak Nemi Analizi

`310` ayrı sulama olayı için gerçek zaman damgası eşleştirmesiyle hesaplanan toprak nemi profili (baz olarak `-30 dk` ve `-10 dk` öncesi ayrı ayrı verilmiştir):

| Zaman Noktası | Geçerli Ölçüm (`n`) | Ortalama Nem (%) | Medyan Nem (%) | Δ Nem (`-30 dk`'ya göre) | Δ Nem (`-10 dk`'ya göre) |
|---|---:|---:|---:|---:|---:|
| `-60 dk` (öncesi) | 174 | 83,41 | 83,54 | +0,46 (`n=123`) | +1,15 (`n=97`) |
| `-30 dk` (öncesi) | 151 | 82,29 | 82,50 | 0,00 (`n=151`) | +0,76 (`n=97`) |
| `-10 dk` (öncesi) | 125 | 80,22 | 81,00 | −0,76 (`n=97`) | 0,00 (`n=125`) |
| **Başlangıç (`t_start`)** | 310 | 81,61 | 81,00 | −0,66 (`n=151`) | +0,70 (`n=125`) |
| **Bitiş (`t_end`)** | 310 | 85,10 | 84,50 | +3,23 (`n=151`) | +5,28 (`n=125`) |
| **`+10 dk` (sonrası)** | 167 | **86,65** | **87,50** | **+5,78** (`n=101`) | **+6,64** (`n=81`) |
| `+30 dk` (sonrası) | 188 | 86,30 | 85,50 | +3,65 (`n=120`) | +5,30 (`n=94`) |
| `+60 dk` (sonrası) | 173 | 85,62 | 84,40 | +2,89 (`n=104`) | +4,90 (`n=87`) |
| `+120 dk` (sonrası) | 163 | 84,54 | 83,00 | +1,81 (`n=106`) | +3,82 (`n=89`) |
| `+180 dk` (sonrası) | 167 | 84,32 | 83,67 | +1,83 (`n=103`) | +3,65 (`n=92`) |

---

## 5. Sulama Süresi ve Nem İlişkisi (Soruların Yanıtları)

1. **Sulama süresi arttıkça toprak nemi de artıyor mu?**
   Eş zamanlı korelasyon pozitif ancak zayıf-orta düzeydedir (`Pearson r = +0,190`, `Spearman rho = +0,202`, `n = 12.676`). Olay bazında ise sulama bitişindeki nem artışı (`t_end − (−10 dk)`, `n = 125`) toplam olay süresiyle anlamlı pozitif sıra korelasyonu göstermektedir (`Spearman rho = +0,2567`, `p = 0,00385`; `Pearson r = +0,1586`, `p = 0,0773`).
2. **Uzun süreli sulamalardan sonra daha fazla nem artışı gözleniyor mu?**
   `60` dakikaya kadar evet, sonrasında hayır (tavan etkisi): Bitiş anındaki ortalama artış (`−10 dk`'ya göre) `1–10 dk` için `+0,70` (`n=7`), `11–30 dk` için `+4,84` (`n=80`), `31–60 dk` için **`+7,69`** (`n=20`), ancak `>60 dk` için **`+6,31`** (`n=18`) olmuştur. Hatta `+30 dk` sonrasında süre ile artış arasındaki korelasyon negatife dönmektedir (`Pearson r = −0,1987`, `Spearman rho = −0,1821`, `n = 120`), çünkü uzun sulamalar çoğunlukla zaten yüksek nemli veya `%100` doygunluk tavanına yakın durumlarda gerçekleştiğinde ek yüzde artışı sınırlanmaktadır.
3. **Toprak nemi sulamadan hemen sonra mı, yoksa gecikmeyle mi yükseliyor?**
   Sulama süresi boyunca yükselmeye başlayıp (`t_end`: `%85,10`) **sulama bitiminden +10 dakika sonra tepe noktasına** (`%86,65`, medyan `%87,50`) ulaşmaktadır.
4. **Sulama bittikten sonra nem ne kadar süre yüksek kalıyor?**
   Tepe noktasından sonra yavaşça düşse de **`+180 dakika` (3 saat) sonra bile** ortalama `%84,32` seviyesinde kalarak sulama öncesinin (`−10 dk`ya göre `+3,65` puan, `−30 dk`'ya göre `+1,83` puan) üzerinde seyretmektedir.
5. **Sulama yapılmayan dönemlerde toprak nemi nasıl değişiyor?**
   Sulama ve yağış olmayan kesintisiz 10 dakikalık adımlarda (`n = 9.822`) ortalama değişim **`−0,0434%/10 dk`** (yaklaşık `−0,26%/saat`, medyan `0,0%`) düzeyindedir; yani Bölge 4 toprağı sulama dışında çok yavaş kurumaktadır.
6. **Bölge 4'ün yüksek nemi, yüksek sulama süresiyle açıklanabilir mi?**
   *Kısmen evet, ancak tek başına yeterli değildir:* Bölge 4 aktif gün başına en sık (`1,53 olay/gün`) ve en uzun (`45,36 dk/gün`) sulanan bölgedir ve sulamalar arası yavaş kuruma (`−0,0434%/10 dk`) nemi yüksek tutmaktadır. Ancak Bölge 4 **zaten veri başlangıcında (`2025-03-01 07:10:00`) `%100,0` nemle başlamaktadır**. Dolayısıyla yüksek başlangıç nemi + yavaş drenaj + yüksek sulama sıklığı birlikte rol oynamaktadır.

---

## 6. Yağış ve Diğer Karıştırıcı Faktörlerin Etkisi
- **Yağış:** `962` kayıtta yağış (`> 0`) vardır ve bunların `75`'inde aynı anda sulama da aktiftir. Yağışlı anlarda ortalama nem `%81,86`, yağışsız anlarda `%76,26`'dır; ancak yağış verisi dört bölgede ortak bir hava kaynağından geldiği için Bölge 4'e özgü yüksek nemin tek açıklaması olamaz.
- **Hava Sıcaklığı ve Bağıl Nem:** Ortak kaynaktan gelmekte olup Bölge 4'te nemle zayıf eş zamanlı ilişki gösterir (`weather_temp`: `r = +0,033`, `weather_humidity`: `r = −0,279`).
- **Yakın Sulama Olayları ve Veri Boşlukları:** `97` çift sulama kaydı arasında `10 < ara ≤ 60` dk mesafe vardır (aynı sulama oturumunun parçalı/kesintili devamı). `gap_thr = 60 dk` alındığında olay sayısı `310`'dan `213`'e düşmektedir. Ayrıca `310` olayın `185`'inde `-10 dk` öncesinde veri boşluğu olması, tüm olaylar için aynı baz çizginin kullanılmasını sınırlar.
- **Sulama Süresi vs. Su Hacmi:** `irrigation_duration_minutes` yalnızca vananın/aktüatörün açık kaldığı süreyi (dk) temsil eder; `water_vol_past_4h` ise ölçülmüş bir debi sayacı verisi değil, `süre × varsayılan 1,1 L/dk` ile yeniden yapılandırılmış bir değerdir. Bölge 4'ün gerçek damlatıcı debisi diğer bölgelerden farklıysa aynı dakika farklı su hacmine karşılık gelebilir.

---

## 7. Diğer Bölgelerle Karşılaştırma

| Bölge | Takvim Günü | Aktif Gün | Toplam Sulama (dk) | Günlük Ort. Sulama (dk/aktif gün) | Sulama Olayı (olay/gün) | Ort. Olay Süresi (dk) | Sulama Sonrası Δ (+10 vs −10 dk) | Sulamasız 10 dk Δ (%) | İlk Nem (%) | Ort. Nem (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Bölge 1** | 189 | 179 | 3.012 | 16,83 | 0,56 (`100`) | 30,1 | +21,75 (`n=17`) | −0,0287 (`n=7.650`) | 55,0 | 32,44 |
| **Bölge 2** | 207 | 185 | 5.262 | 28,44 | 1,31 (`242`) | 21,7 | +12,98 (`n=7`) | +0,0211 (`n=9.407`) | 47,0 | 25,51 |
| **Bölge 4** | 207 | 202 | 9.163 | **45,36** | **1,53** (`310`) | 29,6 | +6,64 (`n=81`) | −0,0434 (`n=9.822`) | **100,0** | **76,73** |
| **Bölge 5** | 224 | 195 | 1.607 | 8,24 | 0,63 (`122`) | 13,2 | +4,52 (`n=29`) | −0,6350 (`n=8.969`) | 68,0 | 56,19 |

- Veri kapsamındaki gün sayısına normalize edildiğinde bile Bölge 4 (`45,36 dk/gün`, `1,53 olay/gün`), en yakın bölge olan Bölge 2'den (`28,44 dk/gün`) yaklaşık **%60 daha fazla** günlük sulama almaktadır.
- Buna karşılık sulama başına nem artışı Bölge 1 (`+21,75` puan) ve Bölge 2'de (`+12,98` puan) çok daha büyüktür; Bölge 4'te (`+6,64` puan) yüksek başlangıç/taban nemi ve `%100` doygunluk tavanı artışı sınırlamaktadır.

---

## 8. Bulgular ve Sınırlılıklar
- **Temel bulgular:** Bölge 4'te sulama olayları nemi bitimden `+10 dk` sonra tepeye çıkarmakta ve en az 3 saat yüksek tutmaktadır; aktif gün başına sulama süresi (`45,36 dk/gün`) ve sıklığı (`1,53 olay/gün`) en yüksektir; sulama yapılmayan dönemlerde kuruma hızı çok düşüktür (`−0,043%/10 dk`); seri zaten `%100` nemle başlamaktadır.
- **Sınırlılıklar:** Aktüatör debisi (L/dk) ölçülmemiştir; toprak tekstürü, bitki türü ve sensör kalibrasyon bilgisi veri setinde yoktur; `185` olayda `-10 dk` öncesinde veri boşluğu vardır; hava ve yağış verisi ortak kaynaktır; gözlemsel korelasyonlar nedenselliği tek başına kanıtlamaz.

---

## 9. Sonuç
**Bölge 4'teki yüksek toprak nemi, büyük ölçüde yüksek sulama süresinin bir sonucu olabilir mi?**

Mevcut veri **bunu kısmen desteklemekte, ancak tek başına tam olarak açıklamamaktadır:**
- **Destekleyen kanıtlar:** Gün sayısına göre normalize edildiğinde dahi Bölge 4 açık ara en fazla (`45,36 dk/gün`) ve en sık (`1,53 olay/gün`) sulanan bölgedir; her sulama olayı ortalama `+5,78` ila `+6,64` puan ek nem sağlamakta ve bu etki 3 saatten uzun süre korunmaktadır; sulama dışı kuruma hızı da çok yavaştır (`−0,0434%/10 dk`).
- **Ek bilgi gerektiren noktalar:** Bölge 4 daha veri başlangıcında `%100` nemle başlamakta, uzun sulamalarda tavan etkisine çarpmakta ve sulama süresi gerçek su hacmini (L) değil yalnızca vana açık kalma süresini göstermektedir. Bu hipotezi kesinleştirmek için **gerçek damlatıcı debisi (L/dk), toprak yapısı/su tutma kapasitesi, bitki türü ve sensör kalibrasyon** bilgilerine ihtiyaç vardır.
