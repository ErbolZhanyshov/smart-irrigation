# Akıllı Sulama Simülatörü — Rastgele Senaryo Üretici Raporu

## 1. Uygulanan Özellik ve Yöntem
Akıllı Sulama Simülatörü (`/ml?page=predict`) sayfasına, kullanıcının tüm alanları elle doldurmasına gerek kalmadan tek tıkla tutarlı ve gerçekçi test senaryoları oluşturmasını sağlayan **"🎲 Rastgele Senaryo Oluştur"** butonu eklendi.

### Tutarlı Senaryo Üretim Mekanizması (`app/services/ml_service.py`)
- Her değişkeni birbirinden bağımsız rastgele üretmek yerine, orijinal eğitim veri seti (`data/processed/modeling/regression/combined_all_zones/train.csv`, 26.593 eksiksiz satır; `test.csv`'ye kesinlikle dokunulmaz) beş doğal rejim kümesine ayrılmıştır:
  1. `dry_hot` (Düşük toprak nemi ≤%30, yüksek sıcaklık ≥28°C — 3.381 şablon)
  2. `rainy_wet` (Aktif yağış >0 mm — 2.646 şablon)
  3. `irrigated` (Aktif sulama >0 dk — 1.513 şablon)
  4. `moderate` (Orta nem %30–%60, yağışsız — 3.658 şablon)
  5. `high_sm_humid` (Yüksek nem >%60, yağışsız — 12.419 şablon)
- Ardışık tıklamalarda aynı senaryonun tekrarlanmasını önlemek için `exclude_regime` parametresiyle rejim döndürülür, her seferinde farklı bir şablon satırı seçilir ve sürekli sensör değerlerine şema sınırları (`INSTANTANEOUS_SCHEMA`) içinde küçük kontrollü varyasyon uygulanır.
- Üretilen her senaryo `Senaryo #N`, başlık, kısa Türkçe açıklama, seçili bölge ve **"Simüle Edilmiş Gösterim Verisi (Gerçek Canlı Sensör Ölçümü Değildir)"** etiketiyle gösterilir.
- Önceki üç hızlı senaryo butonu (`Normal Koşullar`, `Kuraklık Senaryosu`, `Yağışlı Koşullar`), seçili algoritma koruması, sonuç panosu ve What-if simülatörü eksiksiz korunmuştur.

## 2. Değiştirilen ve Eklenen Dosyalar
- [app/services/ml_service.py](file:///Users/bozui/smart-irrigation/app/services/ml_service.py) (`_load_scenario_pools`, `generate_random_scenario`)
- [app/main.py](file:///Users/bozui/smart-irrigation/app/main.py) (`GET /api/ml/simulator/random-scenario`)
- [app/templates/index.html](file:///Users/bozui/smart-irrigation/app/templates/index.html) (`#btn-random-scenario`, `#sim-random-info`, `ml.js?v=20261214rand`)
- [app/static/js/ml.js](file:///Users/bozui/smart-irrigation/app/static/js/ml.js) (`generateAndApplyRandomScenario`)
- [tests/test_web_ml_simulator.py](file:///Users/bozui/smart-irrigation/tests/test_web_ml_simulator.py) (`test_random_scenario_generator_consecutive_variation_plausibility_and_inference`)

## 3. Test ve Doğrulama Sonuçları
- **Sözdizimi Kontrolü:** `node --check app/static/js/ml.js` hatasız geçti.
- **Tam Test Paketi (`.venv/bin/python -m pytest -q`):** **173 passed** (`4.70s`, 30 uyarı — yalnızca Faz 6.1 `linear_regression` matmul uyarıları).
- **Canlı Sunucu (`http://127.0.0.1:8000`):** `/ml?page=predict` ve ardışık `/api/ml/simulator/random-scenario` istekleri HTTP 200 ile farklı rejimler döndürerek doğrulandı. *(Not: Chrome uzaktan hata ayıklama portu etkin olmadığı için görsel tarayıcı otomasyonu çalıştırılmamıştır.)*
