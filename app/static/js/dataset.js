/* Akıllı Sulama Sistemi – Veri Seti ve Keşifsel Veri Analizi (Sunum Tasarımı) İstemcisi */
const datasetState = {
    loaded: false,
    charts: {},
    activeCat: "all",
};

const DS_ZONE_META = {
    1: { emoji: "🍅", crop: "Domates (Açık Alan)", color: "#16a34a" },
    2: { emoji: "🍅", crop: "Domates (Açık Alan)", color: "#0ea5e9" },
    4: { emoji: "🥒", crop: "Kabak (Zucchini)", color: "#f59e0b" },
    5: { emoji: "🫐", crop: "Yaban Mersini", color: "#7c3aed" },
};

// Verified 26 columns from data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv
const DS_FEATURES_CATALOG = [
    // A. Toprak Sensör Değişkenleri (5)
    { cat: "soil", catLabel: "A. Toprak Sensörü", name: "soil_moisture", desc: "Toprak nemi sensör okuması (kalibre edilmemiş göreceli değer)", unit: "0–100 (%)" },
    { cat: "soil", catLabel: "A. Toprak Sensörü", name: "soil_temperature_0-7cm", desc: "Üst kök bölgesi (0–7 cm) toprak sıcaklığı", unit: "°C" },
    { cat: "soil", catLabel: "A. Toprak Sensörü", name: "soil_temperature_7-18cm", desc: "Alt kök bölgesi (7–18 cm) toprak sıcaklığı", unit: "°C" },
    { cat: "soil", catLabel: "A. Toprak Sensörü", name: "ec", desc: "Toprak elektriksel iletkenliği (tuzluluk / gübreleme göstergesi)", unit: "µS/cm" },
    { cat: "soil", catLabel: "A. Toprak Sensörü", name: "ph", desc: "Toprak asitlik-bazlık düzeyi", unit: "pH" },
    // B. Meteorolojik Değişkenler (6)
    { cat: "meteo", catLabel: "B. Meteoroloji", name: "weather_temp", desc: "2 m hava sıcaklığı (ET₀ buhar basıncı hesabı)", unit: "°C" },
    { cat: "meteo", catLabel: "B. Meteoroloji", name: "weather_humidity", desc: "2 m bağıl nem (atmosferik kuruma talebi)", unit: "%" },
    { cat: "meteo", catLabel: "B. Meteoroloji", name: "weather_radiation", desc: "Kısa dalga güneş radyasyonu (ET₀ enerji terimi)", unit: "W/m²" },
    { cat: "meteo", catLabel: "B. Meteoroloji", name: "weather_wind_speed", desc: "10 m yükseklikte rüzgar hızı (FAO-56 u₂ dönüşümü)", unit: "km/h" },
    { cat: "meteo", catLabel: "B. Meteoroloji", name: "weather_pressure", desc: "Yüzey atmosferik basıncı (psikrometrik sabit γ)", unit: "hPa" },
    { cat: "meteo", catLabel: "B. Meteoroloji", name: "weather_rain", desc: "10 dk ızgaraya enterpole saatlik ERA5 yağış hızı", unit: "mm/saat" },
    // C. Sulama Aktüatörü Değişkenleri (2)
    { cat: "actuator", catLabel: "C. Aktüatör", name: "irrigation_duration_minutes", desc: "10 dakikalık aralıktaki sulama vanası açık kalma süresi", unit: "dk" },
    { cat: "actuator", catLabel: "C. Aktüatör", name: "water_vol_past_4h", desc: "Geçmiş 4 saatte uygulanan yeniden yapılandırılmış su hacmi", unit: "m³" },
    // D. Veri Kalitesi & Durum Değişkenleri (7)
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "ec_flag", desc: "EC temizleme ve müdahale kalite bayrağı", unit: "Kod (0–3)" },
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "ph_flag", desc: "pH temizleme ve ≤30 dk enterpolasyon bayrağı", unit: "Kod (0–3)" },
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "soil_moisture_flag", desc: "Toprak nemi temizleme ve kalite bayrağı", unit: "Kod (0–3)" },
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "ec_zero_kept_flag", desc: "Sensör arızası olmayan korunan sıfır EC okuması bayrağı", unit: "0 / 1" },
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "sm_zero_kept_flag", desc: "Korunan sıfır toprak nemi okuması bayrağı", unit: "0 / 1" },
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "gap_prev_min", desc: "Bir önceki gözlemle arasındaki zaman farkı", unit: "dk" },
    { cat: "quality", catLabel: "D. Kalite & Durum", name: "long_missing_period_flag", desc: "Uzun süreli sensör kesintisi (>30 dk) göstergesi", unit: "0 / 1" },
    // E. Zaman Değişkenleri (6)
    { cat: "time", catLabel: "E. Zaman", name: "ts", desc: "Yerel 10 dakikalık gözlem zaman damgası", unit: "YYYY-AA-GG SS:DD" },
    { cat: "time", catLabel: "E. Zaman", name: "month", desc: "Gözlemin ait olduğu ay", unit: "1–12" },
    { cat: "time", catLabel: "E. Zaman", name: "day", desc: "Ayın günü", unit: "1–31" },
    { cat: "time", catLabel: "E. Zaman", name: "hour", desc: "Günün saati", unit: "0–23" },
    { cat: "time", catLabel: "E. Zaman", name: "day_period", desc: "Günün zaman dilimi indeksi (gece/sabah/öğle/akşam)", unit: "Kod" },
    { cat: "time", catLabel: "E. Zaman", name: "quarter", desc: "Yılın çeyreği", unit: "1–4" },
];

function destroyDsChart(key) {
    if (datasetState.charts[key]) {
        datasetState.charts[key].destroy();
        delete datasetState.charts[key];
    }
}

async function initDatasetSection() {
    if (!datasetState.loaded) {
        bindDatasetTabs();
        renderFeaturesTable("all");
    }

    const zonesGrid = document.getElementById("dataset-zones-grid");
    const zone3El = document.getElementById("ds-zone3-note");
    if (!zonesGrid) return;

    try {
        const res = await fetch("/api/eda/overview");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        const info = d.dataset_info;
        const zones = d.zone_stats || [];
        const dq = d.data_quality || {};

        const rEl = document.getElementById("ds-m-rows");
        const zEl = document.getElementById("ds-m-zones");
        const cEl = document.getElementById("ds-m-cols");
        if (rEl) rEl.textContent = info.total_rows.toLocaleString("tr-TR");
        if (zEl) zEl.textContent = `${zones.length} Bölge`;
        if (cEl) cEl.textContent = String(info.columns_per_zone);

        zonesGrid.innerHTML = zones
            .map((z) => {
                const meta = DS_ZONE_META[z.zone] || { emoji: "🌱", crop: "-", color: "#1e6f4c" };
                return `
                    <div class="ds-zone-tile z${z.zone}">
                        <div class="ds-zone-emoji">${meta.emoji}</div>
                        <div class="ds-zone-name">BÖLGE ${z.zone}</div>
                        <div class="ds-zone-crop">${meta.crop}</div>
                        <div class="ds-zone-count">${z.rows.toLocaleString("tr-TR")} kayıt</div>
                        <div class="ds-zone-dates">${z.ts_start.slice(0, 10)} – ${z.ts_end.slice(0, 10)} (${z.active_days} gün)</div>
                    </div>
                `;
            })
            .join("");

        if (zone3El && info.excluded_zone) {
            zone3El.innerHTML = `
                <strong>Bölge 3 Neden Hariç Tutuldu?</strong>
                Bölge 3 veri seti yalnızca <strong>${info.excluded_zone.rows.toLocaleString("tr-TR")}</strong> satır ve kronik sensör kopuklukları içerdiği için aktif modellemeden çıkarılarak arşivlenmiştir.
            `;
        }

        renderDatasetCharts(zones, dq.missing_summary || []);
        datasetState.loaded = true;
    } catch (err) {
        zonesGrid.innerHTML = `<div class="callout callout-warn">Veri seti bilgileri yüklenemedi (${err.message}).</div>`;
    }
}

function bindDatasetTabs() {
    document.querySelectorAll("#ds-cat-tabs .ds-cat-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
            const cat = btn.dataset.dsCat;
            datasetState.activeCat = cat;
            document.querySelectorAll("#ds-cat-tabs .ds-cat-tab").forEach((b) => b.classList.toggle("active", b === btn));
            renderFeaturesTable(cat);
        });
    });
}

function renderFeaturesTable(catFilter) {
    const tbody = document.querySelector("#ds-features-table tbody");
    if (!tbody) return;
    const rows = catFilter === "all" ? DS_FEATURES_CATALOG : DS_FEATURES_CATALOG.filter((f) => f.cat === catFilter);

    tbody.innerHTML = rows
        .map(
            (f) => `
            <tr>
                <td><span class="ds-cat-pill ${f.cat}">${f.catLabel}</span></td>
                <td><code>${f.name}</code></td>
                <td>${f.desc}</td>
                <td><strong>${f.unit}</strong></td>
            </tr>
        `
        )
        .join("");
}

function renderDatasetCharts(zones, missingSummary) {
    if (typeof Chart === "undefined") return;

    const c1 = document.getElementById("chart-ds-zone-obs");
    if (c1) {
        destroyDsChart("zoneObs");
        datasetState.charts.zoneObs = new Chart(c1, {
            type: "bar",
            data: {
                labels: zones.map((z) => `Bölge ${z.zone} (${(DS_ZONE_META[z.zone]?.crop || "").split(" ")[0]})`),
                datasets: [
                    {
                        label: "Temizlenmiş Gözlem Sayısı",
                        data: zones.map((z) => z.rows),
                        backgroundColor: zones.map((z) => DS_ZONE_META[z.zone]?.color || "#1e6f4c"),
                        borderRadius: 8,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { display: false } },
                    y: { beginAtZero: true, title: { display: true, text: "Gözlem Sayısı (satır)" } },
                },
            },
        });
    }

    const c4 = document.getElementById("chart-ds-timeline");
    if (c4) {
        destroyDsChart("timeline");
        datasetState.charts.timeline = new Chart(c4, {
            type: "bar",
            data: {
                labels: zones.map((z) => `Bölge ${z.zone}: ${z.ts_start.slice(5, 10)} → ${z.ts_end.slice(5, 10)}`),
                datasets: [
                    {
                        label: "Aktif Takvim Günü",
                        data: zones.map((z) => z.active_days),
                        backgroundColor: "#0f2234",
                        borderRadius: 8,
                    },
                ],
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { grid: { display: false } },
                    x: { beginAtZero: true, title: { display: true, text: "Aktif Gün Sayısı" } },
                },
            },
        });
    }

    const c2 = document.getElementById("chart-ds-var-cats");
    if (c2) {
        destroyDsChart("varCats");
        datasetState.charts.varCats = new Chart(c2, {
            type: "doughnut",
            data: {
                labels: [
                    "A. Toprak Sensörleri (5)",
                    "B. Meteoroloji ERA5 (6)",
                    "C. Sulama Aktüatörü (2)",
                    "D. Kalite & Durum (7)",
                    "E. Zaman Değişkenleri (6)",
                ],
                datasets: [
                    {
                        data: [5, 6, 2, 7, 6],
                        backgroundColor: ["#16a34a", "#2563eb", "#06b6d4", "#f59e0b", "#64748b"],
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "right" } },
            },
        });
    }

    const c3 = document.getElementById("chart-ds-quality");
    if (c3) {
        destroyDsChart("quality");
        datasetState.charts.quality = new Chart(c3, {
            type: "bar",
            data: {
                labels: missingSummary.map((r) => `Bölge ${r.zone} – ${r.column}`),
                datasets: [
                    {
                        label: "Eksik Değer Oranı (%)",
                        data: missingSummary.map((r) => r.missing_after_pct),
                        backgroundColor: missingSummary.map((r) => DS_ZONE_META[r.zone]?.color || "#dc2626"),
                        borderRadius: 8,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { display: false } },
                    y: { beginAtZero: true, title: { display: true, text: "Eksik Oranı (%)" } },
                },
            },
        });
    }
}
