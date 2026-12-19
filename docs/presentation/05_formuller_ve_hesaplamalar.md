# 5. Formüller ve Gerçek Hesaplama Örnekleri

## Temel Formüller
- **FAO-56 Penman-Monteith ($ET_0$):**
  $$ET_0 = \frac{0.408 \, \Delta \, (R_n - G) + \gamma \, \frac{900}{T + 273} \, u_2 \, (e_s - e_a)}{\Delta + \gamma \, (1 + 0.34 \, u_2)}$$
  - $\Delta$: Buhar basıncı eğrisi eğimi ($\text{kPa }^\circ\text{C}^{-1}$)
  - $R_n$: Net radyasyon ($\text{MJ m}^{-2}\text{ gün}^{-1}$), $G = 0$ (günlük adım)
  - $\gamma$: Psikrometrik sabit ($\text{kPa }^\circ\text{C}^{-1}$)
  - $T$: Ortalama sıcaklık ($^\circ\text{C}$), $u_2$: 2 m rüzgar hızı ($\text{m s}^{-1}$)
  - $e_s - e_a$: Buhar basıncı açığı ($\text{kPa}$)
- **Bitki Su Tüketimi:** $ET_c = ET_0 \times K_c$ ($\text{mm/gün} \equiv \text{L/m}^2/\text{gün}$)
- **Düzeltilmiş Tarihsel Yağış:** $P_{\text{gün}} = \overline{\text{weather\_rain}} \times 24$ ($\text{mm/gün}$)

---

## Doğrulanmış Tek Günlük Örnek (Bölge 1, `2025-07-24`)
- **Gözlem Sayısı:** `144 / 144` (tam gün)
- **$ET_0$:** `6.2092 mm/gün`
- **Ürün / Dönem:** Domates (`tomato`), Orta Dönem (`mid`), $K_c = 1.15$
- **Hesaplama:**
  $$ET_c = 6.2092 \times 1.15 = 7.14058\text{ mm/gün} \approx \mathbf{7.14\text{ mm/gün}}$$
- **Alan Eşdeğerliği:** $1\text{ mm} = 1\text{ L/m}^2 \Rightarrow \mathbf{7.14\text{ L/m}^2}$
- **Yorum:** Bu değer metrekare başına tahmini **bitki su tüketimidir**; kesin sulama reçetesi değildir.

---

## Doğrulanmış 5 Günlük Örnek (Bölge 1, `2025-07-24` – `2025-07-28`)
- `2025-07-24`: `144` gözlem $\rightarrow$ $ET_0 = 6.21\text{ mm}$, $ET_c = 7.14\text{ mm}$
- `2025-07-25`: `100` gözlem (`< 120`) $\rightarrow$ **Yetersiz gün** (toplama dahil edilmez)
- `2025-07-26`: `109` gözlem (`< 120`) $\rightarrow$ **Yetersiz gün** (toplama dahil edilmez)
- `2025-07-27`: `144` gözlem $\rightarrow$ $ET_0 = 5.97\text{ mm}$, $ET_c = 6.87\text{ mm}$
- `2025-07-28`: `144` gözlem $\rightarrow$ $ET_0 = 5.90\text{ mm}$, $ET_c = 6.78\text{ mm}$, Yağış = `0.10 mm`
- **Dönem Toplamı (yalnızca 3 geçerli gün üzerinden):**
  - **Toplam $ET_0$:** `18.08 mm`
  - **Toplam $ET_c$:** `20.79 mm`
  - **Toplam Yağış:** `0.10 mm`
