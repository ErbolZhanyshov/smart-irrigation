# Akıllı Sulama Sistemi (Smart Irrigation System)

Temiz başlangıç: veri hazırlığı ve Keşifsel Veri Analizi (Exploratory Data Analysis - EDA) tamamlanmıştır; **henüz makine öğrenmesi (Machine Learning) modeli geliştirilmemiştir**.

## Proje Yapısı
- `data/raw/` – Orijinal bölge CSV dosyaları (Bölge 1, 2, 4, 5); hiçbir şekilde değiştirilmez. Bölge 3 kapsam dışı bırakılarak `data/archive/excluded_zone_3/` dizinine arşivlenmiştir.
- `data/processed/` – İlk işlenmiş veri setleri (`zone_X_cleaned.csv`) ve gelecek hedef dosyaları (`zone_X_targets.csv`, kaynak veriyle `ts` üzerinden 1:1 hizalı). Bölgeler doğal satır sayılarını korur: Bölge 1 (`9.531`), Bölge 2 (`11.929`), Bölge 4 (`12.676`), Bölge 5 (`11.814`).
- `data/processed/cleaned/` – Veri temizleme ve kalite bayrakları uygulanmış nihai temiz veri setleri (`zone_{1,2,4,5}_cleaned.csv`).
- `src/preprocessing/` – Tekrarlanabilir veri hazırlama (`build_processed_datasets.py`) ve temizleme (`clean_processed_datasets.py`) betikleri.
- `src/data/` – Veri kalite analizi (`analyze_data_quality.py`) ve EDA Aşama 1–3 (`eda_phase_1.py`, `eda_phase_2.py`, `eda_phase_3.py`) betikleri.
- `notebooks/` – Türkçe açıklamalı ve çalıştırılmış Jupyter Notebook'lar (`01_descriptive_statistics.ipynb`, `02_distribution_analysis.ipynb`, `03_correlation_analysis.ipynb`).
- `src/{clustering,classification,regression}/`, `models/`, `app/` – Yeni modelleme aşaması için hazır, boş dizinler.
- `reports/` – Proje sıfırlama, veri kalitesi, temizleme ve EDA Aşama 1–3 raporları ile `figures/` altındaki tüm grafikler.

## Modelleme İçin Temel Kurallar
- Girdi matrisi `X` yalnızca `data/processed/cleaned/zone_X_cleaned.csv` içindeki (geçmiş/anlık) bilgileri içermelidir; hedef vektörü `y` ise `zone_X_targets.csv` dosyasından alınmalıdır.
- 24 saatlik hedefler gerçek zaman damgalarına (Timestamp) göre hesaplanır (tolerans ±10 dakika; eşleşen gerçek zaman `target_ts_24h` sütunundadır). Geçerli gelecek gözlemi yoksa hedef `NaN` bırakılır.
- `legacy_*` sütunları kesinlikle girdi veya hedef olarak kullanılmamalıdır; `irrigation_min_next_24h_UNVERIFIED` ise doğrulanmadan model eğitiminde kullanılmamalıdır.
- Eğitim/test ayrımı kronolojik yapılmalı, arada en az 24 saat tampon (buffer) bırakılmalı ve zaman serisi rastgele karıştırılmamalıdır.

Doğrulama testlerini çalıştırmak için: `pytest tests`
