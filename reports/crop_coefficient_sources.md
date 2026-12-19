# Bitki Katsayıları ($K_c$) Referans Verisi Denetim ve Kaynak Raporu

Bu rapor, Akıllı Sulama Sistemi projesinde sulama gereksinimi hesaplamalarına geçilmeden önce `data/reference/crop_coefficients.json` dosyasında tutulan bitki katsayısı ($K_c$) referans değerlerinin doğrulanması, yapılandırılması ve sınırlamalarının belgelenmesi amacıyla hazırlanmıştır. Bu aşamada henüz $ET_0$, $ET_c$ veya sulama miktarı hesaplaması uygulanmamıştır.

---

## 1. Ana Referans Kaynağı

- **Yayın:** FAO Irrigation and Drainage Paper No. 56 — *Crop Evapotranspiration - Guidelines for Computing Crop Water Requirements*
- **Bölüm / Tablo:** Chapter 6 (*$ET_c$ – Single crop coefficient ($K_c$)*), **Table 12** (*Single (time-averaged) crop coefficients, $K_c$, and mean maximum plant heights for non-stressed, well-managed crops in sub-humid climates*)
- **Kaynak URL:** https://www.fao.org/4/x0490e/x0490e0b.htm
- **Veri Dosyası:** `data/reference/crop_coefficients.json`

> **Not:** Önceki JSON dosyasında genel içindekiler bağlantısı (`X0490E00.htm`) ve domates sezon sonu için tekil `0.70` değeri yer almaktaydı. Denetim sonrasında doğrudan Tablo 12 URL'sine (`x0490e0b.htm`) ve Tablo 12'deki gerçek aralık gösterimine (`0.70–0.90`) güncellenmiştir.

---

## 2. Doğrulanan Referans Değerleri ($K_c$)

| Ürün (TR) | FAO-56 Tablo 12 Adı | Gelişim Dönemi | Değer / Aralık | Sınıflandırma | Açıklama |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Domates** | Tomato | Başlangıç ($K_{c\text{ ini}}$) | `0.60` | Grup düzeyi (*Solanaceae*) | Patlıcangiller grubu ortak başlangıç katsayısı |
| **Domates** | Tomato | Orta ($K_{c\text{ mid}}$) | `1.15` | Ürün bazlı | Tam gelişim / orta dönem katsayısı |
| **Domates** | Tomato | Geç / Sezon Sonu ($K_{c\text{ end}}$) | `0.70 – 0.90` | Ürün bazlı (aralık) | Tek değer yerine min–maks aralığı olarak saklanır |
| **Kabak (Zucchini)** | Squash, Zucchini | Başlangıç ($K_{c\text{ ini}}$) | `0.50` | Grup düzeyi (*Cucurbitaceae*) | Kabakgiller grubu ortak başlangıç katsayısı |
| **Kabak (Zucchini)** | Squash, Zucchini | Orta ($K_{c\text{ mid}}$) | `0.95` | Ürün bazlı | Tam gelişim / orta dönem katsayısı |
| **Kabak (Zucchini)** | Squash, Zucchini | Geç / Sezon Sonu ($K_{c\text{ end}}$) | `0.75` | Ürün bazlı | Sezon sonu / yaşlanma dönemi katsayısı |
| **Yaban Mersini** | — | Tümü | `null` (Mevcut değil) | Doğrulanmamış / Yok | FAO-56 Tablo 12'de doğrudan karşılığı yoktur |

### Yaban Mersini (*Blueberry*) Durumu
FAO-56 Tablo 12'de yaban mersini için doğrudan bir referans katsayısı bulunmamaktadır. Doğrulanmamış veya tahmini bir değer uydurulmamış, JSON dosyasında `kc: null` ve `status: "unavailable"` olarak bırakılmıştır. Yaban mersini için uygun bilimsel ve tarımsal literatür (ör. bölgeye ve yetiştirme sistemine uygun hakemli çalışmalar veya tarım bakanlığı / üniversite rehberleri) ayrıca araştırılmalıdır.

---

## 3. Grup Düzeyi Varsayımlar (*Group-Level Assumptions*)

FAO-56 Tablo 12, başlangıç dönemindeki ($K_{c\text{ ini}}$) evapotranspirasyonun büyük ölçüde çıplak toprak yüzeyinden gerçekleşen buharlaşmaya bağlı olması nedeniyle birçok ürün için tür bazlı değil, **botanik familya / ürün grubu bazlı** başlangıç katsayıları verir:

- **Domates (*Tomato*) — `0.60`:** *Solanaceae* (patlıcangiller; domates, biber, patlıcan vb.) grubu için verilen ortak başlangıç katsayısıdır.
- **Kabak (*Squash, Zucchini*) — `0.50`:** *Cucurbitaceae* (kabakgiller; sakız kabağı, hıyar, kavun, karpuz vb.) grubu için verilen ortak başlangıç katsayısıdır.

Bu değerler doğrudan tek bir çeşide veya yerel tarla denemesine ait olmayıp, grup ortalamasını temsil eder.

---

## 4. Standart İklim ve Yetiştirme Koşulları

FAO-56 Tablo 12'deki tüm $K_c$ değerleri aşağıdaki **standart referans koşulları** altında tanımlanmıştır:

- **İklim Tipi:** Yarı nemli (*sub-humid*) iklim
- **Günlük Minimum Bağıl Nem ($\text{RH}_{\min}$):** Yaklaşık **%45**
- **2 m Yükseklikteki Ortalama Rüzgar Hızı ($u_2$):** Yaklaşık **2.0 m/s**
- **Bitki Sağlığı ve Yönetimi:** Hastalıksız, besin ve su stresi yaşamayan, iyi yönetilen ve standart dikim yoğunluğuna sahip açık alan bitkileri

---

## 5. Sınırlamalar ve Yerel Uyarlama Gereksinimi

FAO-56 referans değerleri evrensel olarak her koşulda doğrudan geçerli kabul edilmemelidir. Uygulama öncesinde aşağıdaki sınırlamalar dikkate alınmalıdır:

1. **İklim Sapmaları ($\text{RH}_{\min}$ ve $u_2$):** Kurak/yarı kurak ve rüzgarlı bölgelerde ($\text{RH}_{\min} < \%45$ veya $u_2 > 2\text{ m/s}$) özellikle $K_{c\text{ mid}}$ ve $K_{c\text{ end}}$ değerleri yükselir; nemli ve sakin bölgelerde ise düşer. İleride $ET_c$ hesaplaması yapılırken FAO-56'daki rüzgar hızı, bağıl nem ve bitki boyu ($h$) tabanlı iklim düzeltme denklemlerinin değerlendirilmesi gerekir.
2. **Başlangıç Dönemi ($K_{c\text{ ini}}$) Duyarlılığı:** Başlangıç evresinde toprak yüzeyinin ıslanma sıklığı (yağış veya sulama aralığı), sulama yöntemi (damla sulama, yağmurlama, karık) ve plastik/organik malç kullanımı toprak buharlaşmasını doğrudan değiştirdiğinden $K_{c\text{ ini}}$ grup değerinden belirgin şekilde sapabilir.
3. **Domates Sezon Sonu Aralığı (`0.70 – 0.90`):** Alt sınır (`0.70`) genellikle hasat öncesi sulamanın azaltıldığı/kesildiği sanayi tipi domateslere; üst sınır (`0.90`) ise hasat sonuna kadar düzenli sulanan taze tüketim (sofralık) domateslere karşılık gelir. Yetiştirme amacı ve hasat pratiği bilinmeden tek bir sayı seçilmemelidir.
4. **Sera ve Örtü Altı Üretim Farkı:** Tablo 12 değerleri açık tarla koşulları içindir. Sera içi radyasyon, rüzgar hızı (genellikle $u_2 \approx 0$–$0.5\text{ m/s}$), bağıl nem ve sırık/askılı yetiştirme yüksekliği $K_c$ değerlerini değiştirebilir.
5. **Veri Seti Bağlamı:** Bu projedeki sensör ve modelleme verileri için ürün türü, fenolojik gelişim evresi ve yerel iklim parametreleri doğrulanmadan bu katsayılar doğrudan otomatik sulama kararına dönüştürülmemelidir.
