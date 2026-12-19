# 1. Proje Genel Bakış — Akıllı Sulama Sistemi

## Projenin Amacı ve Çözdüğü Problem
**Akıllı Sulama Sistemi**, tarımsal sulama yönetimini hem **veri madenciliği / makine öğrenmesi** hem de **fiziksel tarım meteorolojisi (FAO-56)** yaklaşımlarıyla destekleyen bütünleşik bir karar destek sistemidir. Geleneksel zamanlayıcı tabanlı sulama yöntemleri, değişen hava koşullarını, güneş radyasyonunu ve bitkinin gelişim dönemini dikkate almadığı için aşırı veya yetersiz sulamaya yol açabilmektedir.

## Tarımda Veri Madenciliği ve Makine Öğrenmesi Neden Önemlidir?
- Sensörlerden ve meteoroloji kaynaklarından toplanan yüksek frekanslı (10 dakikalık) verilerdeki doğrusal olmayan ilişkileri öğrenir.
- Toprak neminin 24 saat sonraki seyrini önceden tahmin ederek proaktif karar verilmesine yardımcı olur.
- Eksik veri, sensör gürültüsü ve sıfır yığılması gibi gerçek dünya veri kalitesi sorunlarını sistematik temizleme ve özellik mühendisliğiyle yönetir.

## Veri Seti ve Sulama Bölgeleri
- **Konum:** Arnesano, Lecce, İtalya (`40.335° K`, `17.997° D`, rakım `33 m`)
- **Dönem:** Şubat–Eylül 2025 (10 dakikalık zaman serisi, 45.950 aktif temizlenmiş kayıt)
- **Aktif Bölgeler:**
  - **Bölge 1:** Açık Alan Domates (`9.531` kayıt)
  - **Bölge 2:** Açık Alan Domates (`11.929` kayıt)
  - **Bölge 4:** Kabak / Zucchini (`12.676` kayıt)
  - **Bölge 5:** Yaban Mersini (`11.814` kayıt)

## Kullanılan Teknolojiler
- **Backend & API:** Python, FastAPI, Uvicorn, Pydantic
- **Veri İşleme & Modelleme:** Pandas, NumPy, Scikit-learn, XGBoost, CatBoost, PyTorch (LSTM)
- **Ön Yüz & Görselleştirme:** HTML5, CSS3, Vanilla JavaScript, Chart.js
- **Dış Hava Tahmini:** Open-Meteo Forecast API (`https://api.open-meteo.com/v1/forecast`)
- **Test:** Pytest (birim, entegrasyon ve veri kalitesi testleri)

## Sistem İş Akışı

```text
Geçmiş Sensör ve Hava Durumu Verileri
   → Veri Temizleme ve Ön İşleme
   → Keşifsel Veri Analizi (EDA)
   → Makine Öğrenmesi Modelleri (7 Algoritma)
   → 24 Saatlik Toprak Nemi Tahmini
   → FAO-56 ET0 ve ETc Hesaplamaları
   → Sulama Karar Desteği (Ön Su Dengesi)
```

> **Kritik Ayrım:** Makine öğrenmesi modelleri **24 saat sonraki göreceli toprak nemini (`%`)** tahmin eder; fiziksel evapotranspirasyon modülleri ise meteorolojik verilerden **referans ($ET_0$) ve bitki su tüketimini ($ET_c$, $\text{mm/gün}$)** hesaplar. İki süreç birbirini tamamlar, ancak birbirinin yerine geçmez.
