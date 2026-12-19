# 6. Veri Seti Sınırlılıkları ve Bilimsel Kaynaklar

## Bilimsel Sınırlamalar
1. **Göreceli Toprak Nemi (`0–100`):** Sensör okumaları kalibre edilmiş hacimsel su içeriği ($\text{m}^3/\text{m}^3$) değildir; litreye veya mm'ye dönüştürülemez.
2. **Eksik Fiziksel Toprak Parametreleri:** Kök derinliği, tarla kapasitesi, solma noktası ve toprak su depolama açığı veri setinde bulunmamaktadır; bu nedenle kesin sulama litresi hesaplanamaz.
3. **Günlük Gözlem Eksikliği:** `2025-07-24` öncesi dönemlerde kaynak veri günde yalnızca 1–12 satır içerdiği için bölgelerdeki günlerin `%70–80`'i günlük $ET_0$ için yetersizdir.
4. **Yaban Mersini ($K_c$):** FAO-56 Tablo 12'de doğrulanmış katsayısı olmadığı için `null` bırakılmıştır; tahminî değer uydurulmamıştır.
5. **Etkili Yağış ve Sulama Randımanı:** Gerekçeli saha parametresi girilmeden varsayılmaz.

## Veri Katmanlarının Ayrımı
- **Gerçek Veri Seti Ölçümleri:** Temizlenmiş 10 dakikalık sensör ve ERA5 meteoroloji kayıtları.
- **ML Tahminleri:** 24 saat sonraki toprak nemi tahmini (`%`).
- **Hava Tahmini API'si:** Open-Meteo gelecek 24 saatlik tahmin.
- **Matematiksel Hesaplamalar:** FAO-56 $ET_0$, $ET_c$ ve ön atmosferik su dengesi.

## Referans Kaynak
- Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). *Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements*. FAO Irrigation and Drainage Paper No. 56. https://www.fao.org/4/x0490e/x0490e0b.htm
