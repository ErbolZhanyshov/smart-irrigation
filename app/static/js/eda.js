/* Akıllı Sulama Sistemi – Etkileşimli EDA Sunum İstemcisi */
const ZONE_COLORS = {
    1: "#1b9e77",
    2: "#d95f02",
    4: "#7570b3",
    5: "#e7298a",
};

const PHASE_TITLES = {
    overview: "Genel Bakış – Veri Setini Tanıyalım",
    phase1: "Phase 1 – Betimsel İstatistiksel Analiz",
    phase2: "Phase 2 – Dağılım Analizi",
    phase3: "Phase 3 – Korelasyon Analizi",
    phase4: "Phase 4 – Zamansal Analiz",
    phase5: "Aşama 5 – Toprak Durumu Modeli EDA",
};

const P4_INTERPRETATIONS = {
    1: "Bölge 1: İlkbahar sonrası kuru tabana (%15–25) inen toprak, sulamadan 60 dakika sonra ortalama +12,50 puan artışla tepe noktasına ulaşmaktadır. Gecikmeli sıcaklık/nem korelasyonları 24 saatlik günlük sulama döngüsünü yansıtır.",
    2: "Bölge 2: Sulamadan 60 dakika sonra ortalama +6,72 puan artmakta ve 3 saat boyunca yüksek kalmaktadır (+5,85 puan). Yağış sonrası +30 dakikada +4,03 puanlık belirgin artış gözlenir. Sezon sonu EC verileri eksiktir.",
    4: "Bölge 4: Aktif gün başına 45,36 dk/gün ile en çok sulanan bölgedir. Nem sulama bitiminden +10 dk sonra tepe yapar (%86,65) ve +180 dk sonra bile yüksek kalır (%84,32). Yüksek başlangıç nemi ve yavaş kuruma nedeniyle artış tavan etkisine girer.",
    5: "Bölge 5: Sulamadan +20 dk sonra hızlı bir artış (+7,23 puan) görülür, ardından +60 dk içinde hızla sönümlenir (+0,49 puan). Ağustos–Eylül döneminde belirgin kuruma eğilimi ve sezon sonu sensör kesintisi vardır.",
};

const charts = {};
let cache = { overview: null, phase1: null };

function destroyChart(id) {
    if (charts[id]) {
        charts[id].destroy();
        delete charts[id];
    }
}

function fmtNum(v, dec = 2) {
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    return Number(v).toLocaleString("tr-TR", { maximumFractionDigits: dec });
}

/* ---------------- Navigasyon & Phase Seçimi ---------------- */
function showSection(section, phase = "overview", scrollTarget = null) {
    const resolvedSection = section === "historical" ? "irrigation" : section;
    const resolvedPhase = section === "historical" ? "historical" : phase;
    const targetSectionEl = document.getElementById(`section-${resolvedSection}`);
    if (!targetSectionEl) return;

    document.body.classList.toggle("home-active", resolvedSection === "home");
    document.querySelectorAll(".page-section").forEach((el) => el.classList.add("hidden"));
    targetSectionEl.classList.remove("hidden");

    document.querySelectorAll(".nav-item").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.section === resolvedSection);
    });

    if (resolvedSection === "eda") {
        showPhase(resolvedPhase, scrollTarget);
    } else if (resolvedSection === "ml") {
        if (typeof showMlPage === "function") showMlPage(resolvedPhase);
    } else if (resolvedSection === "dataset") {
        if (typeof initDatasetSection === "function") initDatasetSection();
    } else if (resolvedSection === "irrigation") {
        if (typeof initIrrigationSection === "function") initIrrigationSection();
        if (typeof initHistoricalSection === "function") initHistoricalSection();
        if (typeof renderAllMath === "function") {
            renderAllMath(targetSectionEl);
        }
        if (resolvedPhase === "historical") {
            setTimeout(() => {
                document.getElementById("historical-data-calc")?.scrollIntoView({ behavior: "smooth" });
            }, 80);
        }
    } else {
        loadOverviewForHome();
    }

    // Mobilde sidebar'ı kapat
    document.getElementById("sidebar")?.classList.remove("open");
}

function showPhase(phase, scrollTarget = null) {
    const resolvedPhase = phase === "overview" ? "phase1" : phase;
    document.querySelectorAll(".eda-panel").forEach((el) => el.classList.add("hidden"));
    const targetPanel = document.getElementById(`eda-panel-${resolvedPhase}`);
    if (targetPanel) targetPanel.classList.remove("hidden");

    document.getElementById("eda-main-title").textContent = PHASE_TITLES[resolvedPhase] || PHASE_TITLES.phase1;

    document.querySelectorAll(".phase-tab, .subnav-item").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.phase === resolvedPhase);
    });

    if (resolvedPhase === "phase1") loadPhase1();
    else if (resolvedPhase === "phase2") loadPhase2();
    else if (resolvedPhase === "phase3") loadPhase3();
    else if (resolvedPhase === "phase4") loadPhase4();
    else if (resolvedPhase === "phase5" && typeof loadPhase5 === "function") loadPhase5();
}

/* ---------------- Ana Sayfa KPI Yükleme ---------------- */
async function loadOverviewForHome() {
    if (!cache.overview) {
        const res = await fetch("/api/eda/overview");
        cache.overview = await res.json();
    }
    const d = cache.overview;
    const rowsEl = document.getElementById("home-total-rows");
    const colsEl = document.getElementById("home-total-cols");
    if (rowsEl) rowsEl.textContent = d.dataset_info.total_rows.toLocaleString("tr-TR");
    if (colsEl) colsEl.textContent = d.dataset_info.columns_per_zone;
}

function syncSidebarToggleLabel() {
    const btn = document.getElementById("desktop-sidebar-toggle");
    if (!btn) return;
    const collapsed = document.body.classList.contains("sidebar-collapsed");
    btn.textContent = collapsed ? "☰ Menü" : "✕ Menüyü Gizle";
}

/* ---------------- Genel Bakış ---------------- */
async function loadOverview(scrollTarget = null) {
    if (!cache.overview) {
        const res = await fetch("/api/eda/overview");
        cache.overview = await res.json();
    }
    const d = cache.overview;
    const info = d.dataset_info;

    document.getElementById("home-total-rows").textContent = info.total_rows.toLocaleString("tr-TR");
    document.getElementById("home-total-cols").textContent = info.columns_per_zone;

    document.getElementById("ov-general-info").innerHTML = `
        <div class="info-item"><strong>Veri Seti Adı</strong>${info.name}</div>
        <div class="info-item"><strong>Kaynak Dosyalar</strong><code>data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv</code></div>
        <div class="info-item"><strong>Toplama Amacı</strong>${info.purpose}</div>
        <div class="info-item"><strong>Veri Toplama Dönemi</strong>${info.collection_period}</div>
        <div class="info-item"><strong>Konum &amp; Ortak Kaynak Notu</strong>${info.location_note}</div>
        <div class="info-item"><strong>Ölçüm Sıklığı</strong>${info.sampling_frequency}</div>
    `;

    const dtypesStr = Object.entries(info.dtypes_summary).map(([k, v]) => `${v} ${k}`).join(", ");
    document.getElementById("ov-size-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-value">${info.total_rows.toLocaleString("tr-TR")}</div><div class="kpi-label">Toplam Gözlem</div><div class="kpi-sub">4 Aktif Bölge</div></div>
        <div class="kpi-card"><div class="kpi-value">${info.columns_per_zone}</div><div class="kpi-label">Sütun / Özellik Sayısı</div><div class="kpi-sub">${dtypesStr}</div></div>
        <div class="kpi-card"><div class="kpi-value">4 Bölge</div><div class="kpi-label">Aktif Bölgeler</div><div class="kpi-sub">Bölge 1, 2, 4 ve 5</div></div>
    `;

    const zBody = document.querySelector("#ov-zones-table tbody");
    zBody.innerHTML = d.zone_stats.map((z) => `
        <tr>
            <td><strong>Bölge ${z.zone}</strong></td>
            <td>${z.rows.toLocaleString("tr-TR")}</td>
            <td>${z.columns}</td>
            <td>${z.ts_start}</td>
            <td>${z.ts_end}</td>
            <td>${z.active_days} gün</td>
            <td>%${fmtNum(z.pct_10min_intervals, 1)}</td>
            <td>${z.gaps_over_30min}</td>
        </tr>
    `).join("");

    document.getElementById("ov-zone3-note").innerHTML = `
        <strong>Bölge 3 Neden Hariç Tutuldu?</strong> Bölge 3 veri seti yalnızca <strong>${info.excluded_zone.rows.toLocaleString("tr-TR")}</strong> satır içermektedir. ${info.excluded_zone.reason}
    `;

    document.getElementById("ov-feature-catalog").innerHTML = d.feature_catalog.map((cat) => `
        <div class="catalog-card">
            <h4>${cat.category}</h4>
            ${cat.items.map((it) => `
                <div class="catalog-item">
                    <code>${it.name}</code> <span class="muted">(${it.type})</span><br>
                    <span>${it.desc}</span>
                </div>
            `).join("")}
        </div>
    `).join("");

    // Veri Kalitesi Vurguları
    document.getElementById("ov-quality-highlights").innerHTML = d.data_quality.highlights.map((h) => `
        <div class="kpi-card">
            <div class="kpi-value">${h.value}</div>
            <div class="kpi-label">${h.label}</div>
            <div class="kpi-sub">${h.detail}</div>
        </div>
    `).join("");

    // Eksik Değer Grafiği
    destroyChart("chart-ov-missing");
    const ms = d.data_quality.missing_summary;
    charts["chart-ov-missing"] = new Chart(document.getElementById("chart-ov-missing"), {
        type: "bar",
        data: {
            labels: ms.map((r) => `Bölge ${r.zone} – ${r.column}`),
            datasets: [{
                label: "Eksik Değer Oranı (%)",
                data: ms.map((r) => r.missing_after_pct),
                backgroundColor: ms.map((r) => ZONE_COLORS[r.zone]),
                borderRadius: 6,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true, title: { display: true, text: "Eksik Oranı (%)" } } },
        },
    });

    // Zaman Boşlukları Grafiği
    destroyChart("chart-ov-gaps");
    const gs = d.data_quality.gap_summary;
    charts["chart-ov-gaps"] = new Chart(document.getElementById("chart-ov-gaps"), {
        type: "bar",
        data: {
            labels: gs.map((g) => `Bölge ${g.zone}`),
            datasets: [
                { label: ">30 dk Boşluk Sayısı", data: gs.map((g) => g.gaps_gt_30min), backgroundColor: "#285640", borderRadius: 5 },
                { label: ">24 Saat Kesinti", data: gs.map((g) => g.gaps_gt_24h), backgroundColor: "#d95f02", borderRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, title: { display: true, text: "Kesinti Sayısı" } } },
        },
    });

    // Kalite Bayrakları Tablosu
    const fBody = document.querySelector("#ov-flags-table tbody");
    fBody.innerHTML = d.data_quality.flag_summary.map((f) => `
        <tr>
            <td><strong>Bölge ${f.zone}</strong></td>
            <td>${f.ec_invalid_nan.toLocaleString("tr-TR")}</td>
            <td>${f.ec_kept_suspicious}</td>
            <td>${f.ph_invalid_nan}</td>
            <td>${f.ph_interpolated}</td>
            <td>${f.ph_kept_suspicious}</td>
            <td>${f.sm_invalid_nan}</td>
            <td>${f.sm_kept_suspicious}</td>
            <td>${f.long_missing_flagged.toLocaleString("tr-TR")}</td>
        </tr>
    `).join("");

    if (scrollTarget) {
        const el = document.getElementById(scrollTarget);
        if (el) el.scrollIntoView({ behavior: "smooth" });
    }
}

/* ---------------- Phase 1: Betimsel İstatistiksel Analiz ---------------- */
async function loadPhase1() {
    if (!cache.phase1) {
        const res = await fetch("/api/eda/phase1");
        cache.phase1 = await res.json();
    }
    const d = cache.phase1;
    const comp = d.zone_comparison;
    const labels = comp.map((c) => c.zone.replace("Zone ", "Bölge "));

    // 1. Toprak Nemi Ort vs Medyan
    destroyChart("chart-p1-sm");
    charts["chart-p1-sm"] = new Chart(document.getElementById("chart-p1-sm"), {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Ortalama (%)", data: comp.map((c) => c.avg_soil_moisture), backgroundColor: "#285640", borderRadius: 5 },
                { label: "Medyan (%)", data: comp.map((c) => c.median_soil_moisture), backgroundColor: "#8cc9a6", borderRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, max: 100, title: { display: true, text: "Toprak Nemi (%)" } } },
        },
    });

    // 2. EC & pH
    destroyChart("chart-p1-ec-ph");
    charts["chart-p1-ec-ph"] = new Chart(document.getElementById("chart-p1-ec-ph"), {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Ortalama EC (µS/cm*)", data: comp.map((c) => c.avg_ec), backgroundColor: "#1b9e77", yAxisID: "y", borderRadius: 5 },
                { label: "Ortalama pH", data: comp.map((c) => c.avg_ph), backgroundColor: "#d95f02", yAxisID: "y1", borderRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { beginAtZero: true, position: "left", title: { display: true, text: "Ortalama EC (µS/cm*)" } },
                y1: { beginAtZero: true, max: 9, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Ortalama pH" } },
            },
        },
    });

    // 3. Sıcaklık
    destroyChart("chart-p1-temp");
    charts["chart-p1-temp"] = new Chart(document.getElementById("chart-p1-temp"), {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Hava Sıcaklığı (°C)", data: comp.map((c) => c.avg_air_temp_shared), backgroundColor: "#e68a00", borderRadius: 5 },
                { label: "Toprak Sıcaklığı 0-7 cm (°C)", data: comp.map((c) => c.avg_soil_temp_0_7_shared), backgroundColor: "#7570b3", borderRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, title: { display: true, text: "Sıcaklık (°C)" } } },
        },
    });

    // 4. Sulama Süresi
    destroyChart("chart-p1-irr");
    charts["chart-p1-irr"] = new Chart(document.getElementById("chart-p1-irr"), {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Toplam Sulama (dk)", data: comp.map((c) => c.total_irr_minutes), backgroundColor: [1, 2, 4, 5].map((z) => ZONE_COLORS[z]), borderRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { y: { beginAtZero: true, title: { display: true, text: "Toplam Sulama Süresi (dk)" } } },
        },
    });

    // 5. Yağış
    destroyChart("chart-p1-rain");
    charts["chart-p1-rain"] = new Chart(document.getElementById("chart-p1-rain"), {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Yağışlı Kayıt Sayısı (>0)", data: comp.map((c) => c.rain_events_n), backgroundColor: "#2b7bba", yAxisID: "y", borderRadius: 5 },
                { label: "Ortalama Yağış (ham birim)", data: comp.map((c) => c.avg_rain_shared), backgroundColor: "#74add1", yAxisID: "y1", borderRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { beginAtZero: true, position: "left", title: { display: true, text: "Yağışlı Kayıt Sayısı" } },
                y1: { beginAtZero: true, position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Ortalama Yağış" } },
            },
        },
    });

    renderPhase1Table(Number(document.getElementById("p1-zone-filter").value));
}

function renderPhase1Table(zone) {
    if (!cache.phase1) return;
    const rows = cache.phase1.descriptive_stats.filter((r) => r.zone === zone);
    document.querySelector("#p1-stats-table tbody").innerHTML = rows.map((r) => `
        <tr>
            <td><code>${r.feature}</code></td>
            <td>${r.valid_count.toLocaleString("tr-TR")}</td>
            <td>%${fmtNum(r.missing_pct, 2)}</td>
            <td>${fmtNum(r.mean, 3)}</td>
            <td>${fmtNum(r.median, 3)}</td>
            <td>${fmtNum(r.std, 3)}</td>
            <td>${fmtNum(r.min, 3)}</td>
            <td>${fmtNum(r.q1, 3)}</td>
            <td>${fmtNum(r.q3, 3)}</td>
            <td>${fmtNum(r.max, 3)}</td>
        </tr>
    `).join("");
}

/* ---------------- Phase 2: Dağılım Analizi ---------------- */
async function loadPhase2() {
    const zone = Number(document.getElementById("p2-zone-select").value);
    const feature = document.getElementById("p2-feature-select").value;
    const res = await fetch(`/api/eda/phase2?zone=${zone}&feature=${encodeURIComponent(feature)}`);
    const d = await res.json();

    const rowStat = d.distribution_stats.find((r) => r.zone === zone && r.variable === feature);
    document.getElementById("p2-feature-kpis").innerHTML = rowStat ? `
        <div class="kpi-card"><div class="kpi-value">${rowStat.valid_count.toLocaleString("tr-TR")}</div><div class="kpi-label">Geçerli Gözlem</div><div class="kpi-sub">Eksik: %${fmtNum(rowStat.missing_pct, 2)}</div></div>
        <div class="kpi-card"><div class="kpi-value">${fmtNum(rowStat.skewness, 3)}</div><div class="kpi-label">Çarpıklık (Skewness)</div><div class="kpi-sub">0 = Simetrik</div></div>
        <div class="kpi-card"><div class="kpi-value">${fmtNum(rowStat.excess_kurtosis, 2)}</div><div class="kpi-label">Fazlalık Basıklığı</div><div class="kpi-sub">Normal = 0</div></div>
        <div class="kpi-card"><div class="kpi-value">${rowStat.kde_peaks} Tepe</div><div class="kpi-label">Dağılım Şekli</div><div class="kpi-sub">${rowStat.distribution_shape}</div></div>
    ` : "";

    // Histogram + KDE
    destroyChart("chart-p2-hist");
    document.getElementById("p2-hist-title").textContent = `Bölge ${zone} – ${feature} Histogramı`;
    document.getElementById("p2-hist-note").textContent = d.histogram.zero_pct > 75
        ? `Sıfır yığılmalı dağılım: Geçerli gözlemlerin %${fmtNum(d.histogram.zero_pct, 2)}'si tam 0 değerindedir.`
        : `Geçerli gözlem sayısı n=${d.histogram.n_valid.toLocaleString("tr-TR")}; sıfır oranı %${fmtNum(d.histogram.zero_pct, 2)}.`;

    charts["chart-p2-hist"] = new Chart(document.getElementById("chart-p2-hist"), {
        type: "bar",
        data: {
            labels: d.histogram.centers,
            datasets: [{
                label: "Gözlem Sayısı",
                data: d.histogram.counts,
                backgroundColor: ZONE_COLORS[zone],
                borderRadius: 3,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: feature } },
                y: {
                    type: d.histogram.zero_pct > 75 ? "logarithmic" : "linear",
                    beginAtZero: d.histogram.zero_pct <= 75,
                    title: { display: true, text: d.histogram.zero_pct > 75 ? "Gözlem Sayısı (Log)" : "Gözlem Sayısı" },
                },
            },
        },
    });

    // Kutu özeti (Min, Q1, Medyan, Q3, Max)
    destroyChart("chart-p2-box");
    const bs = d.box_summary;
    charts["chart-p2-box"] = new Chart(document.getElementById("chart-p2-box"), {
        type: "bar",
        data: {
            labels: bs.map((b) => `Bölge ${b.zone}`),
            datasets: [
                { label: "Q1 (%25)", data: bs.map((b) => b.q1), backgroundColor: "#a6cee3", borderRadius: 4 },
                { label: "Medyan", data: bs.map((b) => b.median), backgroundColor: "#285640", borderRadius: 4 },
                { label: "Q3 (%75)", data: bs.map((b) => b.q3), backgroundColor: "#1f78b4", borderRadius: 4 },
                { label: "Max", data: bs.map((b) => b.max), backgroundColor: "#d95f02", borderRadius: 4 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { title: { display: true, text: feature } } },
        },
    });

    // Her Bölge İçin Gerçek Boxplot Dağılım Analizi (IQR Kutusu + Medyan + Ortalama + Tukey Bıyıkları)
    destroyChart("chart-p2-boxplot");
    document.getElementById("p2-boxplot-title").textContent = `Her Bölge İçin Boxplot Dağılım Analizi (${feature})`;
    const yMin = Math.min(...bs.map((b) => b.min));
    const yMax = Math.max(...bs.map((b) => b.max));
    const yPad = (yMax - yMin) * 0.08 || 1;
    const boxplotPlugin = {
        id: "p2BoxplotOverlay",
        afterDatasetsDraw(chart) {
            const { ctx } = chart;
            const meta = chart.getDatasetMeta(0);
            const yScale = chart.scales.y;
            ctx.save();
            bs.forEach((b, i) => {
                const elem = meta.data[i];
                if (!elem) return;
                const x = elem.x;
                const boxW = Math.max(18, elem.width || 36);
                const capW = boxW * 0.45;
                const lwY = yScale.getPixelForValue(b.lower_whisker);
                const uwY = yScale.getPixelForValue(b.upper_whisker);
                const q1Y = yScale.getPixelForValue(b.q1);
                const q3Y = yScale.getPixelForValue(b.q3);
                const medY = yScale.getPixelForValue(b.median);
                const meanY = yScale.getPixelForValue(b.mean);

                // Alt ve üst bıyıklar
                ctx.strokeStyle = "#1e293b";
                ctx.lineWidth = 1.6;
                ctx.beginPath();
                ctx.moveTo(x, q1Y);
                ctx.lineTo(x, lwY);
                ctx.moveTo(x - capW / 2, lwY);
                ctx.lineTo(x + capW / 2, lwY);
                ctx.moveTo(x, q3Y);
                ctx.lineTo(x, uwY);
                ctx.moveTo(x - capW / 2, uwY);
                ctx.lineTo(x + capW / 2, uwY);
                ctx.stroke();

                // Medyan çizgisi
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = 2.6;
                ctx.beginPath();
                ctx.moveTo(x - boxW / 2 + 1, medY);
                ctx.lineTo(x + boxW / 2 - 1, medY);
                ctx.stroke();

                // Ortalama noktası
                ctx.fillStyle = "#f59e0b";
                ctx.strokeStyle = "#0f172a";
                ctx.lineWidth = 1.2;
                ctx.beginPath();
                ctx.arc(x, meanY, 4.2, 0, Math.PI * 2);
                ctx.fill();
                ctx.stroke();
            });
            ctx.restore();
        },
    };
    charts["chart-p2-boxplot"] = new Chart(document.getElementById("chart-p2-boxplot"), {
        type: "bar",
        data: {
            labels: bs.map((b) => `Bölge ${b.zone}`),
            datasets: [{
                label: "IQR (Q1 – Q3)",
                data: bs.map((b) => [b.q1, b.q3]),
                backgroundColor: bs.map((b) => ZONE_COLORS[b.zone]),
                borderColor: "#1e293b",
                borderWidth: 1.5,
                borderSkipped: false,
                barPercentage: 0.48,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: (ctx) => {
                            const b = bs[ctx.dataIndex];
                            return [
                                `Max: ${b.max} | Üst Bıyık: ${b.upper_whisker}`,
                                `Q3 (%75): ${b.q3} | Ortalama: ${b.mean}`,
                                `Medyan: ${b.median} | Q1 (%25): ${b.q1}`,
                                `Alt Bıyık: ${b.lower_whisker} | Min: ${b.min}`,
                                `IQR: ${b.iqr} | Aykırı Değer: ${b.outlier_count}`,
                            ];
                        },
                    },
                },
            },
            scales: {
                y: {
                    min: yMin - yPad,
                    max: yMax + yPad,
                    title: { display: true, text: feature },
                },
            },
        },
        plugins: [boxplotPlugin],
    });

    // Sıfır yığılma tablosu
    document.querySelector("#p2-zero-table tbody").innerHTML = d.zero_inflation.map((z) => `
        <tr>
            <td><strong>Bölge ${z.zone}</strong></td>
            <td>%${fmtNum(z.irrigation_zero_pct, 2)}</td>
            <td>%${fmtNum(z.rain_zero_pct, 2)}</td>
        </tr>
    `).join("");

    // Seçili bölge dağılım tablosu
    const zRows = d.distribution_stats.filter((r) => r.zone === zone);
    document.querySelector("#p2-dist-table tbody").innerHTML = zRows.map((r) => `
        <tr>
            <td><code>${r.variable}</code></td>
            <td>${r.valid_count.toLocaleString("tr-TR")}</td>
            <td>%${fmtNum(r.missing_pct, 2)}</td>
            <td>${fmtNum(r.skewness, 3)}</td>
            <td>${fmtNum(r.excess_kurtosis, 2)}</td>
            <td>${r.kde_peaks}</td>
            <td>${r.distribution_shape}</td>
        </tr>
    `).join("");
}

/* ---------------- Phase 3: Korelasyon Analizi ---------------- */
function corrColor(val) {
    if (val === null || val === undefined) return { bg: "#f4f7f5", fg: "#18352b" };
    const abs = Math.min(1, Math.abs(val));
    if (val >= 0) {
        const g = Math.round(240 - abs * 130);
        const r = Math.round(245 - abs * 200);
        const b = Math.round(240 - abs * 165);
        return { bg: `rgb(${r},${g},${b})`, fg: abs > 0.55 ? "#fff" : "#102d24" };
    }
    const r = Math.round(245 - abs * 45);
    const g = Math.round(240 - abs * 175);
    const b = Math.round(240 - abs * 175);
    return { bg: `rgb(${r},${g},${b})`, fg: abs > 0.55 ? "#fff" : "#102d24" };
}

async function loadPhase3() {
    const zone = Number(document.getElementById("p3-zone-select").value);
    const method = document.getElementById("p3-method-select").value;
    const res = await fetch(`/api/eda/phase3?zone=${zone}&method=${method}`);
    const d = await res.json();

    const methLabel = method === "pearson" ? "Pearson (Doğrusal r)" : "Spearman (Monoton ρ)";
    document.getElementById("p3-matrix-title").textContent = `Bölge ${zone} – ${methLabel} Korelasyon Matrisi`;

    // Kare Alt Üçgen Matris
    const n = d.labels.length;
    let html = `<table class="corr-table"><thead><tr><th></th>`;
    d.labels.forEach((lbl) => { html += `<th class="col-label">${lbl}</th>`; });
    html += `</tr></thead><tbody>`;

    for (let i = 0; i < n; i++) {
        html += `<tr><th class="row-label">${d.labels[i]}</th>`;
        for (let j = 0; j < n; j++) {
            if (j > i) {
                html += `<td class="corr-empty"></td>`;
            } else {
                const v = d.matrix[i][j];
                const cnt = d.counts[i][j];
                const { bg, fg } = corrColor(v);
                const tip = cnt ? `N = ${cnt.toLocaleString("tr-TR")}` : "Köşegen (1.00)";
                html += `<td class="corr-cell" style="background:${bg};color:${fg}" title="${d.labels[i]} vs ${d.labels[j]} | ${tip}">${v.toFixed(2)}</td>`;
            }
        }
        html += `</tr>`;
    }
    html += `</tbody></table>`;
    document.getElementById("p3-heatmap-container").innerHTML = html;

    // Seçili bölgede Toprak Nemi Korelasyonları çubuk grafiği
    destroyChart("chart-p3-sm-bar");
    const smRows = d.soil_moisture_correlations.filter((r) => r.zone === zone);
    charts["chart-p3-sm-bar"] = new Chart(document.getElementById("chart-p3-sm-bar"), {
        type: "bar",
        data: {
            labels: smRows.map((r) => r.feature),
            datasets: [
                { label: "Pearson r", data: smRows.map((r) => r.pearson_r), backgroundColor: "#285640", borderRadius: 4 },
                { label: "Spearman ρ", data: smRows.map((r) => r.spearman_rho), backgroundColor: "#8cc9a6", borderRadius: 4 },
            ],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            scales: { x: { min: -1, max: 1, title: { display: true, text: "Korelasyon Katsayısı" } } },
        },
    });
}

/* ---------------- Phase 4: Zamansal Analiz ---------------- */
async function loadPhase4() {
    const zone = Number(document.getElementById("p4-zone-select").value);
    const res = await fetch(`/api/eda/phase4?zone=${zone}`);
    const d = await res.json();

    document.getElementById("p4-ts-title").textContent = `Bölge ${zone} – Günlük Ortalama Toprak Nemi Zaman Serisi`;
    document.getElementById("p4-zone-interpretation").innerHTML = `<strong>Bölge ${zone} Yorumu:</strong> ${P4_INTERPRETATIONS[zone]}`;

    // 1. Günlük Zaman Serisi (null boşlukları birleştirmeden)
    destroyChart("chart-p4-timeseries");
    charts["chart-p4-timeseries"] = new Chart(document.getElementById("chart-p4-timeseries"), {
        type: "line",
        data: {
            labels: d.daily_series.dates,
            datasets: [{
                label: `Bölge ${zone} Ortalama Toprak Nemi (%)`,
                data: d.daily_series.mean_sm,
                borderColor: ZONE_COLORS[zone],
                backgroundColor: "rgba(40, 86, 64, 0.1)",
                spanGaps: false,
                pointRadius: 1.5,
                borderWidth: 2,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { min: 0, max: 100, title: { display: true, text: "Toprak Nemi (%)" } } },
        },
    });

    // 2. Saatlik Profil (Tüm bölgeler, seçili bölge kalın)
    destroyChart("chart-p4-hourly");
    const hours = [...new Set(d.hourly_profile.map((r) => r.hour))].sort((a, b) => a - b);
    charts["chart-p4-hourly"] = new Chart(document.getElementById("chart-p4-hourly"), {
        type: "line",
        data: {
            labels: hours.map((h) => `${String(h).padStart(2, "0")}:00`),
            datasets: [1, 2, 4, 5].map((z) => ({
                label: `Bölge ${z}`,
                data: d.hourly_profile.filter((r) => r.zone === z).map((r) => Number(r.mean_sm.toFixed(2))),
                borderColor: ZONE_COLORS[z],
                borderWidth: z === zone ? 3 : 1.3,
                pointRadius: z === zone ? 3 : 1,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { title: { display: true, text: "Ortalama Nem (%)" } } },
        },
    });

    // 3. Haftalık Eğilim (Seçili bölge)
    destroyChart("chart-p4-weekly");
    const wk = d.weekly_trends.filter((r) => r.zone === zone);
    charts["chart-p4-weekly"] = new Chart(document.getElementById("chart-p4-weekly"), {
        type: "line",
        data: {
            labels: wk.map((r) => String(r.week_start).slice(0, 10)),
            datasets: [{
                label: `Bölge ${zone} Haftalık Ortalama Nem (%)`,
                data: wk.map((r) => Number(r.mean_sm.toFixed(2))),
                borderColor: ZONE_COLORS[zone],
                borderWidth: 2.2,
                pointRadius: 2.5,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { min: 0, max: 100, title: { display: true, text: "Ortalama Nem (%)" } } },
        },
    });

    // 4. Sulama Öncesi/Sonrası (Tüm bölgeler karşılaştırmalı, seçili bölge vurgulu)
    destroyChart("chart-p4-irr-event");
    const offsets = [-60, -30, -10, 0, 10, 20, 30, 60, 120, 180, 240, 360];
    const zIrr = d.irrigation_response.filter((r) => r.zone === zone);
    const peakRow = zIrr.reduce((best, r) => (r.offset_min > 0 && (best === null || r.mean_sm_delta > best.mean_sm_delta) ? r : best), null);
    document.getElementById("p4-irr-note").textContent = peakRow
        ? `Bölge ${zone} için sulama sonrası tepe artış: +${peakRow.offset_min} dakikada ortalama ${peakRow.mean_sm_delta >= 0 ? "+" : ""}${fmtNum(peakRow.mean_sm_delta, 2)} puan (n=${peakRow.n_matched} olay).`
        : "";

    charts["chart-p4-irr-event"] = new Chart(document.getElementById("chart-p4-irr-event"), {
        type: "line",
        data: {
            labels: offsets.map((o) => `${o > 0 ? "+" : ""}${o} dk`),
            datasets: [1, 2, 4, 5].map((z) => ({
                label: `Bölge ${z}`,
                data: d.irrigation_response.filter((r) => r.zone === z).map((r) => r.mean_sm_delta),
                borderColor: ZONE_COLORS[z],
                borderWidth: z === zone ? 3.2 : 1.4,
                pointRadius: z === zone ? 3.5 : 1.5,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { title: { display: true, text: "Nem Değişimi Δ (% puan)" } } },
        },
    });

    // 5. Yağış Öncesi/Sonrası
    destroyChart("chart-p4-rain-event");
    charts["chart-p4-rain-event"] = new Chart(document.getElementById("chart-p4-rain-event"), {
        type: "line",
        data: {
            labels: offsets.map((o) => `${o > 0 ? "+" : ""}${o} dk`),
            datasets: [1, 2, 4, 5].map((z) => ({
                label: `Bölge ${z}`,
                data: d.rain_response.filter((r) => r.zone === z).map((r) => r.mean_sm_delta),
                borderColor: ZONE_COLORS[z],
                borderWidth: z === zone ? 3.2 : 1.4,
                pointRadius: z === zone ? 3.5 : 1.5,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { title: { display: true, text: "Nem Değişimi Δ (% puan)" } } },
        },
    });

    // 6. Gecikmeli Korelasyon (Seçili bölge için 4 değişken)
    destroyChart("chart-p4-lag");
    const zLag = d.lag_correlations.filter((r) => r.zone === zone);
    const lagHours = [...new Set(zLag.map((r) => r.lag_hours))];
    const lagMeta = [
        { varName: "weather_rain", label: "Yağış (t - τ)", color: "#2b7bba" },
        { varName: "irrigation_duration_minutes", label: "Sulama Süresi (t - τ)", color: "#1b9e77" },
        { varName: "weather_temp", label: "Hava Sıcaklığı (t - τ)", color: "#d95f02" },
        { varName: "weather_humidity", label: "Bağıl Nem (t - τ)", color: "#7570b3" },
    ];
    charts["chart-p4-lag"] = new Chart(document.getElementById("chart-p4-lag"), {
        type: "line",
        data: {
            labels: lagHours.map((h) => `${h} sa`),
            datasets: lagMeta.map((m) => ({
                label: m.label,
                data: zLag.filter((r) => r.variable === m.varName).map((r) => r.spearman_rho),
                borderColor: m.color,
                borderWidth: 2.2,
                pointRadius: 3,
            })),
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { min: -0.8, max: 0.8, title: { display: true, text: "Spearman Korelasyonu (ρ)" } } },
        },
    });
}

/* ---------------- Olay Dinleyicileri ---------------- */
document.addEventListener("DOMContentLoaded", () => {
    const desktopToggle = document.getElementById("desktop-sidebar-toggle");
    if (sessionStorage.getItem("sidebarCollapsed") === "true") {
        document.body.classList.add("sidebar-collapsed");
    }
    syncSidebarToggleLabel();
    if (desktopToggle) {
        desktopToggle.addEventListener("click", () => {
            const collapsed = document.body.classList.toggle("sidebar-collapsed");
            sessionStorage.setItem("sidebarCollapsed", collapsed ? "true" : "false");
            syncSidebarToggleLabel();
        });
    }

    document.getElementById("sidebar-toggle").addEventListener("click", () => {
        document.getElementById("sidebar").classList.toggle("open");
    });

    document.querySelectorAll(".nav-item").forEach((btn) => {
        btn.addEventListener("click", () => showSection(btn.dataset.section, "overview"));
    });

    document.querySelectorAll(".subnav-item, .phase-tab").forEach((btn) => {
        btn.addEventListener("click", () => showSection("eda", btn.dataset.phase));
    });

    document.querySelectorAll("[data-launch-phase]").forEach((card) => {
        card.addEventListener("click", () => showSection("eda", card.dataset.launchPhase));
    });

    document.getElementById("btn-go-eda")?.addEventListener("click", () => showSection("eda", "overview"));
    document.getElementById("btn-go-quality")?.addEventListener("click", () => showSection("eda", "overview", "ov-quality-section"));

    document.getElementById("p1-zone-filter").addEventListener("change", (e) => renderPhase1Table(Number(e.target.value)));
    document.getElementById("p2-zone-select").addEventListener("change", loadPhase2);
    document.getElementById("p2-feature-select").addEventListener("change", loadPhase2);
    document.getElementById("p3-zone-select").addEventListener("change", loadPhase3);
    document.getElementById("p3-method-select").addEventListener("change", loadPhase3);
    document.getElementById("p4-zone-select").addEventListener("change", loadPhase4);

    const initSec = document.body.dataset.initialSection || "home";
    const initPhase = document.body.dataset.initialPhase || "overview";
    showSection(initSec, initPhase);
});
