# 2. Makine Öğrenmesi Modelleri ve Doğrulama Sonuçları

## Hedef Değişken ve Değerlendirme Metrikleri
- **Hedef Değişken:** 24 saat sonraki toprak nemi (`target_sm_24h_point`, `%` cinsinden `0–100` göreceli sensör okuması).
- **Bölünme Stratejisi:** Kronolojik ayrım (`%70` eğitim, `%15` doğrulama, `%15` test) ve 24 saatlik ambargo boşluğu (gelecek verisi sızıntısını önlemek için).
- **Metrikler:**
  - **MAE (Ortalama Mutlak Hata):** Tahmin ile gerçek değer arasındaki ortalama mutlak fark (düşük olması iyidir).
  - **RMSE (Kök Ortalama Kare Hata):** Büyük hataları daha ağır cezalandıran hata metriği (düşük olması iyidir).
  - **R² (Belirlilik Katsayısı):** Hedef değişkendeki varyansın açıklanma oranı (`1.0`'a yakın olması iyidir).

## Projede Kullanılan 7 Algoritma
1. **Linear Regression (OLS):** Özelliklerin doğrusal birleşimini öğrenen temel istatistiksel referans modelidir; yorumlanabilirliği yüksektir ancak doğrusal olmayan nem dinamiklerini yakalamakta sınırlıdır.
2. **Decision Tree:** Veriyi eşik kurallarıyla dallara ayırır; doğrusal olmayan ilişkileri yakalar ancak tek başına aşırı öğrenmeye (overfitting) eğilimlidir.
3. **Random Forest:** Çok sayıda karar ağacının ortalamasını alarak varyansı düşürür ve kararlılığı artırır.
4. **SVR (Support Vector Regression):** Çekirdek (RBF) fonksiyonu ile yüksek boyutlu uzayda tolerans bandı içinde regresyon yapar.
5. **XGBoost:** Gradyan artırmalı ağaçlarla hataları ardışık olarak azaltır; yüksek doğruluk sunar.
6. **CatBoost:** Simetrik karar ağaçları ve yerel kategorik/eksik değer işleme desteğiyle Birleşik Modelde en düşük MAE değerini üretmiştir.
7. **LSTM (Long Short-Term Memory):** Ardışık zaman serisi pencerelerini (12 veya 24 adet 10 dakikalık adım) işleyen derin öğrenme modelidir; tek satırlı anlık simülasyon yerine zaman serisi penceresi gerektirir.

## Ortak-Örnek Doğrulama Sonuçları (Birleşik Model — EC Dahil, `n = 4.968` Doğrulama Örneği)

| Algoritma | Doğrulama MAE (%) | Doğrulama RMSE (%) | Doğrulama R² |
| :--- | :---: | :---: | :---: |
| **CatBoost** | **3.0393** | 4.9878 | 0.9595 |
| **XGBoost** | 3.1645 | **4.8852** | **0.9612** |
| **Random Forest** | 3.5283 | 6.1323 | 0.9388 |
| **Decision Tree** | 3.5326 | 6.1183 | 0.9391 |
| **SVR** | 3.8648 | 6.4716 | 0.9318 |
| **LSTM** | 4.9087 | 7.2072 | 0.9155 |
| **Linear Regression** | 5.2733 | 8.0407 | 0.8948 |

*(Not: Yukarıdaki değerler `reports/phase_6` ve `reports/phase_7` doğrulama seti sonuçlarıdır; test seti değildir.)*
