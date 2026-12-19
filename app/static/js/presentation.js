/* Akıllı Sulama Sistemi – 16:9 Akademik Sunum Kontrolcüsü (14 Slayt) */
const presentationState = {
    initialized: false,
    currentSlide: 0,
    totalSlides: 14,
    charts: {},
    mlDataLoaded: false,
    histDataLoaded: false,
};

const SLIDE_TITLES = [
    "1. Kapak",
    "2. Problem Tanımı",
    "3. Projenin Amacı",
    "4. Veri Seti",
    "5. Veri Ön İşleme",
    "6. Keşifsel Veri Analizi",
    "7. Makine Öğrenmesi",
    "8. Model Karşılaştırması",
    "9. ET₀ Hesaplaması",
    "10. ETc Hesaplaması",
    "11. Akıllı Sulama Sistemi",
    "12. Geçmiş Veri Analizi",
    "13. Canlı Sistem Gösterimi",
    "14. Sonuç ve Gelecek Çalışmalar",
];

function initPresentationSection() {
    if (!presentationState.initialized) {
        bindPresentationControls();
        renderOverviewGrid();
        presentationState.initialized = true;
    }
    goToSlide(presentationState.currentSlide);
}

function bindPresentationControls() {
    const prevBtn = document.getElementById("pres-prev-btn");
    const nextBtn = document.getElementById("pres-next-btn");
    const coverStartBtn = document.getElementById("pres-cover-start");
    const fsBtn = document.getElementById("pres-fullscreen-btn");
    const ovBtn = document.getElementById("pres-overview-btn");
    const ovCloseBtn = document.getElementById("pres-overview-close");
    const ovModal = document.getElementById("pres-overview-modal");

    if (prevBtn) prevBtn.addEventListener("click", () => goToSlide(presentationState.currentSlide - 1));
    if (nextBtn) nextBtn.addEventListener("click", () => goToSlide(presentationState.currentSlide + 1));
    if (coverStartBtn) coverStartBtn.addEventListener("click", () => goToSlide(1));
    if (fsBtn) fsBtn.addEventListener("click", togglePresentationFullscreen);
    if (ovBtn && ovModal) ovBtn.addEventListener("click", () => ovModal.classList.remove("hidden"));
    if (ovCloseBtn && ovModal) ovCloseBtn.addEventListener("click", () => ovModal.classList.add("hidden"));

    document.addEventListener("keydown", (e) => {
        if (!document.body.classList.contains("presentation-active")) return;
        const tag = (e.target && e.target.tagName) || "";
        if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

        if (e.key === "ArrowRight" || e.key === "PageDown" || e.key === " ") {
            e.preventDefault();
            goToSlide(presentationState.currentSlide + 1);
        } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
            e.preventDefault();
            goToSlide(presentationState.currentSlide - 1);
        } else if (e.key === "Escape" && ovModal && !ovModal.classList.contains("hidden")) {
            ovModal.classList.add("hidden");
        } else if (e.key === "f" || e.key === "F") {
            togglePresentationFullscreen();
        }
    });
}

function goToSlide(idx) {
    const slides = document.querySelectorAll("#section-presentation .pres-slide");
    if (!slides.length) return;
    const clamped = Math.max(0, Math.min(slides.length - 1, idx));
    presentationState.currentSlide = clamped;

    slides.forEach((s, i) => s.classList.toggle("active", i === clamped));

    const counter = document.getElementById("pres-slide-counter");
    const titleEl = document.getElementById("pres-slide-title-bar");
    const fillEl = document.getElementById("pres-progress-fill");
    const prevBtn = document.getElementById("pres-prev-btn");
    const nextBtn = document.getElementById("pres-next-btn");

    if (counter) counter.textContent = `Slayt ${clamped + 1} / ${slides.length}`;
    if (titleEl) titleEl.textContent = SLIDE_TITLES[clamped] || "";
    if (fillEl) fillEl.style.width = `${(((clamped + 1) / slides.length) * 100).toFixed(1)}%`;
    if (prevBtn) prevBtn.disabled = clamped === 0;
    if (nextBtn) nextBtn.disabled = clamped === slides.length - 1;

    document.querySelectorAll(".pres-overview-item").forEach((item, i) => {
        item.classList.toggle("active", i === clamped);
    });

    if (clamped === 7 && !presentationState.mlDataLoaded) {
        loadSlide8ModelComparisonChart();
    }
    if (clamped === 11 && !presentationState.histDataLoaded) {
        loadSlide12HistoricalChart();
    }
}

function renderOverviewGrid() {
    const grid = document.getElementById("pres-overview-grid");
    const modal = document.getElementById("pres-overview-modal");
    if (!grid) return;

    grid.innerHTML = SLIDE_TITLES.map(
        (title, i) =>
            `<button type="button" class="pres-overview-item" data-slide-idx="${i}">${title}</button>`
    ).join("");

    grid.querySelectorAll(".pres-overview-item").forEach((btn) => {
        btn.addEventListener("click", () => {
            goToSlide(Number(btn.dataset.slideIdx));
            if (modal) modal.classList.add("hidden");
        });
    });
}

function togglePresentationFullscreen() {
    const stage = document.getElementById("pres-stage");
    if (!stage) return;
    if (!document.fullscreenElement) {
        stage.requestFullscreen?.().catch(() => {});
    } else {
        document.exitFullscreen?.().catch(() => {});
    }
}

function exitPresentationToLiveDemo(targetSection = "ml", targetPhase = "predict") {
    if (document.fullscreenElement) {
        document.exitFullscreen?.().catch(() => {});
    }
    showSection(targetSection, targetPhase);
}

async function loadSlide8ModelComparisonChart() {
    if (typeof Chart === "undefined") return;
    const canvas = document.getElementById("chart-pres-slide8-models");
    if (!canvas) return;

    try {
        const res = await fetch("/api/ml/comparison");
        if (!res.ok) return;
        const d = await res.json();
        const c = d.common_combined_with_ec || {};
        const labels = ["CatBoost", "XGBoost", "Random Forest", "Decision Tree", "SVR", "LSTM", "Linear Regression"];
        const maes = [c.val_mae_cb, c.val_mae_xgb, c.val_mae_rf, c.val_mae_dt, c.val_mae_svr, c.val_mae_lstm, c.val_mae_lr];
        const r2s = [c.val_r2_cb, c.val_r2_xgb, c.val_r2_rf, c.val_r2_dt, c.val_r2_svr, c.val_r2_lstm, c.val_r2_lr];

        if (presentationState.charts.slide8) presentationState.charts.slide8.destroy();
        presentationState.charts.slide8 = new Chart(canvas, {
            type: "bar",
            data: {
                labels,
                datasets: [
                    {
                        label: "Doğrulama MAE (%) — Düşük Daha İyi",
                        data: maes,
                        backgroundColor: ["#16a34a", "#2563eb", "#0ea5e9", "#8b5cf6", "#f59e0b", "#ec4899", "#64748b"],
                        yAxisID: "y",
                    },
                    {
                        label: "Doğrulama R² — Yüksek Daha İyi",
                        data: r2s,
                        type: "line",
                        borderColor: "#0f2234",
                        backgroundColor: "#0f2234",
                        borderWidth: 3,
                        pointRadius: 5,
                        yAxisID: "y1",
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { font: { size: 15, weight: "bold" } } } },
                scales: {
                    x: { ticks: { font: { size: 14, weight: "bold" } } },
                    y: { beginAtZero: true, title: { display: true, text: "MAE (%)", font: { size: 14 } } },
                    y1: { position: "right", min: 0.85, max: 1.0, grid: { drawOnChartArea: false }, title: { display: true, text: "R²", font: { size: 14 } } },
                },
            },
        });
        presentationState.mlDataLoaded = true;
    } catch (_err) {
        // Silent fallback if backend unavailable
    }
}

async function loadSlide12HistoricalChart() {
    if (typeof Chart === "undefined") return;
    const canvas = document.getElementById("chart-pres-slide12-hist");
    if (!canvas) return;

    try {
        const res = await fetch("/api/historical/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                zone: "zone_1",
                start_date: "2025-07-24",
                end_date: "2025-07-28",
                crop: "tomato",
                growth_stage: "mid",
                include_ml: false,
            }),
        });
        if (!res.ok) return;
        const d = await res.json();
        const daily = d.daily || [];

        if (presentationState.charts.slide12) presentationState.charts.slide12.destroy();
        presentationState.charts.slide12 = new Chart(canvas, {
            type: "bar",
            data: {
                labels: daily.map((r) => `${r.date} (${r.data_status === "unavailable" ? "Yetersiz" : "Geçerli"})`),
                datasets: [
                    { label: "ET0 (mm/gün)", data: daily.map((r) => r.et0_mm_day), backgroundColor: "#2563eb" },
                    { label: "ETc — Domates mid (mm/gün)", data: daily.map((r) => r.etc_mm_day), backgroundColor: "#16a34a" },
                    { label: "Yağış (mm/gün)", data: daily.map((r) => r.rainfall_mm_day), backgroundColor: "#0ea5e9" },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { font: { size: 15, weight: "bold" } } } },
                scales: {
                    x: { ticks: { font: { size: 13, weight: "bold" } } },
                    y: { beginAtZero: true, title: { display: true, text: "mm / gün", font: { size: 14 } } },
                },
            },
        });
        presentationState.histDataLoaded = true;
    } catch (_err) {
        // Silent fallback
    }
}
