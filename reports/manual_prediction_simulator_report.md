# Akıllı Sulama Simülatörü — Uygulama ve Doğrulama Raporu

## 1. Yapılan Değişiklikler
Mevcut Manuel Tahmin sayfası (`/ml?page=predict`), sitenin görsel dili, kenar çubuğu, tipografisi ve renk paleti korunarak etkileşimli bir **Akıllı Sulama Simülatörü** panosuna dönüştürülmüştür:
- **Çoklu Model Seçimi (`app/services/ml_service.py`, `app/main.py`):** Yeni `POST /api/ml/simulate` uç noktası eklenmiştir; tek-satırlı anlık çıkarımı destekleyen **6 kayıtlı algoritma** (`CatBoost`, `XGBoost`, `Random Forest`, `Decision Tree`, `SVR`, `Linear Regression`) ile gerçek zamanlı çıkarım yapılmakta ve gerçek arka uç çıkarım süresi (`inference_ms`) ölçülmektedir. Önceki `/api/ml/linear-regression/predict` uç noktası geriye dönük uyumlu olarak korunmuştur.
- **Gösterim Senaryoları (Preset):** Eğitim veri setinin (`combined_all_zones/train.csv`) gerçek dağılım aralıklarına dayalı üç hazır senaryo (`Normal Koşullar`, `Kuraklık Senaryosu`, `Yağışlı Koşullar`) eklenmiş ve gerçek sensör ölçümü olmadıkları açıkça belirtilmiştir.
- **Tahmin Sonuçları Panosu ve Nem Göstergesi:** Mevcut nem, 24 saat sonraki tahmin, yüzde puan değişimi (`Δ`), seçili algoritma, bölge, hedef zaman ve çıkarım süresi görsel nem ilerleme çubuğuyla birlikte sunulmaktadır.
- **Karar Destek Yorumu (`Sulama Durumu Değerlendirmesi`):** Kullanıcının yapılandırabildiği gösterim amaçlı referans eşik aralığına göre ihtiyatlı Türkçe yorumlar üretilmektedir (*Tahmini nem seviyesi düşük görünüyor / referans aralığında / yüksek görünüyor*). Modelin doğrudan sulama gereksinimi veya su hacmi tahmin etmediği açıkça belirtilmiştir.
- **What-if Senaryo Simülatörü:** Baz senaryo ile değiştirilmiş girdilerin (`soil_moisture`, `weather_temp`, `weather_rain`, `irrigation_duration_minutes`) gerçek model çıkarımları karşılaştırılmakta ve Chart.js çubuk grafiğiyle görselleştirilmektedir.
- **Model Şeffaflığı:** Kullanılan algoritma, seçili bölge, girilen/doldurulan özellik sayıları ve kayıtlı ön işleme hattı durumu şeffaf biçimde gösterilmektedir.

## 2. Model Destek Sınırlamaları (LSTM)
- **LSTM (Faz 7):** LSTM modeli tek bir anlık gözlem satırı yerine **12 veya 24 ardışık 10 dakikalık zaman serisi penceresi** gerektirdiğinden tek-satırlı manuel simülasyonda desteklenmemektedir. Bu sınırlama hem arayüzde (`#sim-lstm-notice`) hem de şema/API yanıtında açıkça belgelenmiştir ve `algorithm="lstm"` isteği HTTP 400 ile reddedilmektedir.

## 3. Test ve Doğrulama Sonuçları
- **Yeni Simülatör Testleri (`tests/test_web_ml_simulator.py`):** 6 algoritmanın tamamıyla gerçek tahmin, bölge seçimi, what-if senaryo farkı, LSTM ve geçersiz girdi reddi test edilmiştir.
- **Tam Test Paketi (`.venv/bin/python -m pytest -q`):** **172 passed** (`4.16s`, 30 uyarı — yalnızca Faz 6.1 `linear_regression` matmul uyarıları).
- **Canlı Sunucu ve Tarayıcı Doğrulama Durumu:** `http://127.0.0.1:8000` üzerindeki canlı sunucuda `/ml?page=predict`, `/api/ml/linear-regression/schema`, `POST /api/ml/simulate`, `/ml?page=lstm`, `/api/ml/lstm` ve `/api/ml/comparison` HTTP 200 ile doğrulanmıştır. *(Not: Bu ortamda Chrome uzaktan hata ayıklama portu `DevToolsActivePort` etkin olmadığı için görsel tarayıcı otomasyonu çalıştırılmamıştır; doğrulama canlı HTTP istekleri, `node --check app/static/js/ml.js` ve FastAPI `TestClient` testleriyle yapılmıştır.)*
