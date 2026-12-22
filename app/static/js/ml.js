/* Akıllı Sulama Sistemi – Sınıf Sunumu İçin Makine Öğrenmesi Arayüzü */
const ML_PAGE_TITLES = {
    overview: "Makine Öğrenmesi Genel Bakış",
    "linear-regression": "Linear Regression (Faz 6.1)",
    "decision-tree": "Decision Tree (Faz 6.2)",
    "random-forest": "Random Forest (Faz 6.3)",
    svr: "SVR (Faz 6.4)",
    xgboost: "XGBoost (Faz 6.5)",
    catboost: "CatBoost (Faz 6.6)",
    lstm: "LSTM (Faz 7)",
    comparison: "Yedi Algoritmanın Karşılaştırılması",
    predict: "Akıllı Sulama Simülatörü",
};

const mlState = {
    overviewLoaded: false,
    dashboardData: null,
    dtDashboardData: null,
    rfDashboardData: null,
    svrDashboardData: null,
    xgbDashboardData: null,
    cbDashboardData: null,
    lstmDashboardData: null,
    comparisonData: null,
    schema: null,
    simBaseline: null,
    lastScenarioRegime: null,
};

function showMlPage(page = "overview") {
    // Anlık Toprak Durumu modeli (soil_state.js) kendi sayfalarını yönetir; mevcut 24 saatlik model sayfaları değişmez.
    if (typeof isSoilStatePage === "function" && isSoilStatePage(page)) {
        showSoilStatePage(page);
        return;
    }
    const valid = ["overview", "linear-regression", "decision-tree", "random-forest", "svr", "xgboost", "catboost", "lstm", "comparison", "predict"];
    const target = valid.includes(page) ? page : "overview";

    document.querySelectorAll(".ml-panel").forEach((el) => el.classList.add("hidden"));
    const panel = document.getElementById(`ml-panel-${target}`);
    if (panel) panel.classList.remove("hidden");

    const titleEl = document.getElementById("ml-main-title");
    if (titleEl) titleEl.textContent = ML_PAGE_TITLES[target];
    document.querySelectorAll(".ml-tab, .ml-subnav-item").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.mlPage === target);
    });
    if (typeof ssSyncModelSwitcher === "function") ssSyncModelSwitcher("forecast", target);

    if (target === "overview") loadMlOverview();
    else if (target === "linear-regression") loadLrDashboard();
    else if (target === "decision-tree") loadDtDashboard();
    else if (target === "random-forest") loadRfDashboard();
    else if (target === "svr") loadSvrDashboard();
    else if (target === "xgboost") loadXgbDashboard();
    else if (target === "catboost") loadCatBoostDashboard();
    else if (target === "lstm") loadLstmDashboard();
    else if (target === "comparison") loadComparisonDashboard();
    else if (target === "predict") loadManualPredictionSchema();
}

/* ---------------- Yardımcı Fonksiyonlar ---------------- */
function onlyEcIncluded(experiments) {
    return (experiments || []).filter((e) => e.ec_mode === "with_ec");
}

function filterByDataset(experiments, dsFilterId) {
    const dsVal = document.getElementById(dsFilterId)?.value || "all";
    return onlyEcIncluded(experiments).filter((e) => dsVal === "all" || e.dataset === dsVal);
}

function syncExperimentDropdown(expSelId, filteredRows, selectedExperiment) {
    const expSel = document.getElementById(expSelId);
    if (!expSel) return;
    expSel.innerHTML = "";
    filteredRows.forEach((e) => {
        const opt = document.createElement("option");
        opt.value = e.experiment;
        opt.textContent = `${e.dataset_label} (MAE=${e.val_mae.toFixed(2)}%, R²=${e.val_r2.toFixed(2)})`;
        expSel.appendChild(opt);
    });
    if (filteredRows.some((e) => e.experiment === selectedExperiment)) {
        expSel.value = selectedExperiment;
    } else if (filteredRows.length > 0) {
        expSel.value = filteredRows[0].experiment;
    }
}

function renderOverviewKpis(containerId, experiments) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const ecRows = onlyEcIncluded(experiments);
    const comb = ecRows.find((e) => e.dataset === "combined_all_zones");
    const r2Class = comb && comb.val_r2 >= 0 ? "kpi-green" : "kpi-red";
    el.innerHTML = `
        <div class="kpi-card kpi-blue"><div class="kpi-value">${comb ? comb.val_mae.toFixed(4) + "%" : "-"}</div><div class="kpi-label">Birleşik Model Doğrulama MAE</div><div class="kpi-sub">Doğrulama Performansı</div></div>
        <div class="kpi-card kpi-purple"><div class="kpi-value">${comb ? comb.val_rmse.toFixed(4) + "%" : "-"}</div><div class="kpi-label">Birleşik Model Doğrulama RMSE</div><div class="kpi-sub">Doğrulama Performansı</div></div>
        <div class="kpi-card ${r2Class}"><div class="kpi-value">${comb ? comb.val_r2.toFixed(4) : "-"}</div><div class="kpi-label">Birleşik Model Doğrulama R²</div><div class="kpi-sub">Doğrulama Performansı</div></div>
        <div class="kpi-card kpi-orange"><div class="kpi-value">${ecRows.length}</div><div class="kpi-label">Deney Sayısı</div><div class="kpi-sub">Bölge 1, 2, 4, 5 + Birleşik Model</div></div>
    `;
}

function renderZoneCards(containerId, experiments) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const ecRows = onlyEcIncluded(experiments);
    el.innerHTML = ecRows
        .map((r) => {
            const isPos = r.val_r2 >= 0;
            const isComb = r.dataset === "combined_all_zones";
            const badgeHtml = isComb ? '<span class="zone-badge-subtle">Birleşik Doğrulama</span>' : "";
            return `
            <div class="zone-card ${isComb ? "zone-card-combined" : ""}">
                <div class="zone-card-header">
                    <div class="zone-card-title">${r.dataset_label}</div>
                    ${badgeHtml}
                </div>
                <div class="zone-metrics-row">
                    <div class="zone-metric-item">
                        <div class="zone-metric-val">${r.val_mae.toFixed(2)}%</div>
                        <div class="zone-metric-lbl">MAE</div>
                    </div>
                    <div class="zone-metric-item">
                        <div class="zone-metric-val">${r.val_rmse.toFixed(2)}%</div>
                        <div class="zone-metric-lbl">RMSE</div>
                    </div>
                    <div class="zone-metric-item">
                        <div class="zone-metric-val ${isPos ? "pos" : "neg"}">${r.val_r2.toFixed(2)}</div>
                        <div class="zone-metric-lbl">R²</div>
                    </div>
                </div>
            </div>`;
        })
        .join("");
}

function renderSelectedKpis(containerId, filteredRows, selectedSummary) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const s = selectedSummary;
    const r2Class = s && s.val_r2 >= 0 ? "kpi-green" : "kpi-red";
    el.innerHTML = `
        <div class="kpi-card kpi-orange"><div class="kpi-value">${filteredRows.length}</div><div class="kpi-label">Gösterilen Deney</div><div class="kpi-sub">${s ? s.dataset_label : "—"}</div></div>
        <div class="kpi-card kpi-blue"><div class="kpi-value">${s ? s.val_mae.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Seçili Deney Doğrulama MAE</div><div class="kpi-sub">${s ? s.dataset_label : ""}</div></div>
        <div class="kpi-card kpi-purple"><div class="kpi-value">${s ? s.val_rmse.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Seçili Deney Doğrulama RMSE</div><div class="kpi-sub">Eğitim: ${s ? s.train_rows.toLocaleString("tr-TR") : "-"} • Doğrulama: ${s ? s.val_rows.toLocaleString("tr-TR") : "-"}</div></div>
        <div class="kpi-card ${r2Class}"><div class="kpi-value">${s ? s.val_r2.toFixed(4) : "-"}</div><div class="kpi-label">Seçili Deney Doğrulama R²</div><div class="kpi-sub">Doğrulama sonucu</div></div>
    `;
}

function renderComparisonBarCharts(rows, maeId, rmseId, r2Id, primaryColor) {
    const labels = rows.map((r) => r.dataset_label.replace(" — ", "\n"));

    [
        { id: maeId, key: "val_mae", yLabel: "Doğrulama MAE (%)", colors: rows.map(() => primaryColor) },
        { id: rmseId, key: "val_rmse", yLabel: "Doğrulama RMSE (%)", colors: rows.map(() => "#7e22ce") },
        { id: r2Id, key: "val_r2", yLabel: "Doğrulama R² Skoru", colors: rows.map((r) => (r.val_r2 >= 0 ? "#15803d" : "#dc2626")) },
    ].forEach((cfg) => {
        destroyChart(cfg.id);
        charts[cfg.id] = new Chart(document.getElementById(cfg.id), {
            type: "bar",
            data: {
                labels,
                datasets: [{ label: cfg.yLabel, data: rows.map((r) => r[cfg.key]), backgroundColor: cfg.colors, borderRadius: 6 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        bodyFont: { size: 14 },
                        titleFont: { size: 14 },
                        callbacks: {
                            label: (ctx) => `${cfg.yLabel}: ${Number(ctx.raw).toFixed(4)}`,
                        },
                    },
                },
                scales: {
                    x: { ticks: { maxRotation: 20, minRotation: 0, font: { size: 12.5, weight: "bold" } } },
                    y: {
                        title: { display: true, text: cfg.yLabel, font: { size: 14, weight: "bold" } },
                        ticks: { font: { size: 12.5 } },
                    },
                },
            },
        });
    });
}

function renderScatterAndTimeseries(scatterId, tsId, d, modelLabel, predColor, scatterColor) {
    destroyChart(scatterId);
    const pts = d.scatter.y_true.map((yt, i) => ({ x: yt, y: d.scatter.y_pred[i] }));
    const minV = Math.min(...d.scatter.y_true, ...d.scatter.y_pred);
    const maxV = Math.max(...d.scatter.y_true, ...d.scatter.y_pred);
    charts[scatterId] = new Chart(document.getElementById(scatterId), {
        type: "scatter",
        data: {
            datasets: [
                { label: "Doğrulama Tahminleri", data: pts, backgroundColor: scatterColor, pointRadius: 3 },
                { label: "İdeal Tahmin Çizgisi (y = ŷ)", data: [{ x: minV, y: minV }, { x: maxV, y: maxV }], type: "line", borderColor: "#dc2626", borderDash: [6, 6], pointRadius: 0, borderWidth: 2 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { font: { size: 13, weight: "bold" } } } },
            scales: {
                x: { title: { display: true, text: "Gerçek Toprak Nemi (%)", font: { size: 14, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                y: { title: { display: true, text: "Tahmin Edilen Toprak Nemi (%)", font: { size: 14, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
            },
        },
    });

    destroyChart(tsId);
    charts[tsId] = new Chart(document.getElementById(tsId), {
        type: "line",
        data: {
            labels: d.timeseries.ts,
            datasets: [
                { label: "Gerçek Toprak Nemi (%)", data: d.timeseries.y_true, borderColor: "#1d4ed8", backgroundColor: "rgba(29, 78, 216, 0.08)", borderWidth: 2.2, pointRadius: 0 },
                { label: `Model Tahmini (${modelLabel})`, data: d.timeseries.y_pred, borderColor: predColor, borderWidth: 2.0, pointRadius: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { font: { size: 13.5, weight: "bold" } } } },
            scales: {
                x: { ticks: { maxTicksLimit: 10, font: { size: 12 } }, title: { display: true, text: "Tarih ve Saat", font: { size: 14, weight: "bold" } } },
                y: { ticks: { font: { size: 12.5 } }, title: { display: true, text: "Toprak Nemi (%)", font: { size: 14, weight: "bold" } } },
            },
        },
    });
}

/* ---------------- 1. ML Genel Bakış ---------------- */
async function loadMlOverview() {
    if (mlState.overviewLoaded) return;
    try {
        const [ovRes, cmpRes] = await Promise.all([
            fetch("/api/ml/overview"),
            fetch("/api/ml/comparison"),
        ]);
        if (!ovRes.ok) throw new Error(`HTTP ${ovRes.status}`);
        const d = await ovRes.json();

        const pillsEl = document.getElementById("ml-ov-hero-pills");
        if (pillsEl) {
            pillsEl.innerHTML = `
                <span class="mlov-hero-pill">🤖 7 Regresyon Algoritması</span>
                <span class="mlov-hero-pill">📍 ${d.active_zones.length} Aktif Bölge (Bölge ${d.excluded_zone.zone} hariç)</span>
                <span class="mlov-hero-pill">📊 ${d.split_info.combined_train_rows.toLocaleString("tr-TR")} Eğitim / ${d.split_info.combined_val_rows.toLocaleString("tr-TR")} Doğrulama</span>
                <span class="mlov-hero-pill">⏱️ 24 Saat Ufku (±10 dk)</span>
            `;
        }

        const targetNoteEl = document.getElementById("ml-ov-target-note");
        if (targetNoteEl) {
            targetNoteEl.innerHTML =
                `<strong>Hedef Değişken: <code>${d.prediction_target.primary}</code> (${d.prediction_target.horizon})</strong> — ` +
                `Gerçek zaman damgaları üzerinden <code>±10 dakika</code> eşleştirme toleransı ile belirlenir. ` +
                `<strong>Test Seti Durumu:</strong> ${d.split_info.test_set_status} (${d.split_info.strategy}).`;
        }

        if (cmpRes.ok && typeof Chart !== "undefined") {
            const cmp = await cmpRes.json();
            const c = cmp.common_combined_with_ec || {};
            const canvas = document.getElementById("chart-ml-ov-preview");
            if (canvas) {
                destroyMlChart("chart-ml-ov-preview");
                mlCharts["chart-ml-ov-preview"] = new Chart(canvas, {
                    type: "bar",
                    data: {
                        labels: ["CatBoost", "XGBoost", "Random Forest", "Decision Tree", "SVR", "LSTM", "Linear Regression"],
                        datasets: [
                            {
                                label: "Doğrulama MAE (%)",
                                data: [c.val_mae_cb, c.val_mae_xgb, c.val_mae_rf, c.val_mae_dt, c.val_mae_svr, c.val_mae_lstm, c.val_mae_lr],
                                backgroundColor: ["#8b5cf6", "#3b82f6", "#22c55e", "#10b981", "#06b6d4", "#ec4899", "#64748b"],
                                borderRadius: 6,
                            },
                            {
                                label: "Doğrulama RMSE (%)",
                                data: [c.val_rmse_cb, c.val_rmse_xgb, c.val_rmse_rf, c.val_rmse_dt, c.val_rmse_svr, c.val_rmse_lstm, c.val_rmse_lr],
                                backgroundColor: "rgba(15, 34, 52, 0.25)",
                                borderColor: "#0f2234",
                                borderWidth: 1.5,
                                borderRadius: 6,
                            },
                        ],
                    },
                    options: {
                        indexAxis: "y",
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: { position: "top" },
                            tooltip: {
                                callbacks: {
                                    afterBody: (items) => {
                                        const idx = items[0]?.dataIndex;
                                        const r2s = [c.val_r2_cb, c.val_r2_xgb, c.val_r2_rf, c.val_r2_dt, c.val_r2_svr, c.val_r2_lstm, c.val_r2_lr];
                                        return idx !== undefined ? [`Doğrulama R²: ${r2s[idx]}`] : [];
                                    },
                                },
                            },
                        },
                        scales: {
                            x: { beginAtZero: true, title: { display: true, text: "Hata Oranı (%) — Düşük Daha İyi" } },
                            y: { grid: { display: false } },
                        },
                    },
                });
            }
        }

        mlState.overviewLoaded = true;
    } catch (err) {
        const targetNoteEl = document.getElementById("ml-ov-target-note");
        if (targetNoteEl) {
            targetNoteEl.innerHTML = `<div class="callout callout-warn">ML genel bakış verileri yüklenemedi (${err.message}).</div>`;
        }
    }
}

/* ---------------- 2. Doğrusal Regresyon Paneli ---------------- */
async function loadLrDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-lr-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/linear-regression?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz deney verisi");
        mlState.dashboardData = d;

        renderOverviewKpis("ml-lr-overview-kpis", d.experiments);
        renderZoneCards("ml-lr-zone-cards", d.experiments);
        applyLrFilterAndRender(false);
    } catch (err) {
        tbody.innerHTML = `<tr><td colspan="6"><div class="callout callout-warn">Linear Regression sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applyLrFilterAndRender(allowReload = true) {
    const d = mlState.dashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "ml-filter-dataset");
    syncExperimentDropdown("ml-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadLrDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-lr-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="6" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_rows.toLocaleString("tr-TR")}</td>
            <td>${r.val_rows.toLocaleString("tr-TR")}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-lr-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-ml-mae", "chart-ml-rmse", "chart-ml-r2", "#1d4ed8");
    renderLrDetailCharts(d);
}

function renderLrDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("ml-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("ml-coef-title").textContent = `Model Katsayıları — ${label}`;
    document.getElementById("ml-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;

    renderScatterAndTimeseries("chart-ml-scatter", "chart-ml-timeseries", d, "Linear Regression", "#dc2626", "rgba(29, 78, 216, 0.45)");

    destroyChart("chart-ml-coef");
    const topC = d.coefficients.slice(0, 12).reverse();
    charts["chart-ml-coef"] = new Chart(document.getElementById("chart-ml-coef"), {
        type: "bar",
        data: {
            labels: topC.map((c) => c.display_label || c.feature_name),
            datasets: [{
                label: "Model Katsayısı",
                data: topC.map((c) => c.coefficient),
                backgroundColor: topC.map((c) => (c.coefficient >= 0 ? "#1d4ed8" : "#dc2626")),
                borderRadius: 4,
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Standartlaştırılmış Katsayı", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12 } } },
                y: { ticks: { font: { size: 12.5, weight: "bold" } } },
            },
        },
    });
}

/* ---------------- 3. Karar Ağacı Paneli ---------------- */
async function loadDtDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-dt-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/decision-tree?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz Decision Tree verisi");
        mlState.dtDashboardData = d;

        renderOverviewKpis("ml-dt-overview-kpis", d.experiments);
        renderZoneCards("ml-dt-zone-cards", d.experiments);
        applyDtFilterAndRender(false);
    } catch (err) {
        if (tbody) tbody.innerHTML = `<tr><td colspan="6"><div class="callout callout-warn">Decision Tree sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applyDtFilterAndRender(allowReload = true) {
    const d = mlState.dtDashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "dt-filter-dataset");
    syncExperimentDropdown("dt-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadDtDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-dt-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="6" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_rows.toLocaleString("tr-TR")} / ${r.val_rows.toLocaleString("tr-TR")}</td>
            <td><code>depth=${r.best_max_depth}, split=${r.best_min_samples_split}, leaf=${r.best_min_samples_leaf}</code></td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-dt-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-dt-mae", "chart-dt-rmse", "chart-dt-r2", "#15803d");
    renderDtDetailCharts(d);
}

function renderDtDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("dt-imp-title").textContent = `Özellik Önem Düzeyleri — ${label}`;
    document.getElementById("dt-tuning-title").textContent = `Hiperparametre Optimizasyonu — ${label}`;
    document.getElementById("dt-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("dt-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;

    destroyChart("chart-dt-importance");
    const topImp = d.feature_importance.slice(0, 10).reverse();
    charts["chart-dt-importance"] = new Chart(document.getElementById("chart-dt-importance"), {
        type: "bar",
        data: {
            labels: topImp.map((f) => f.display_label || f.feature_name),
            datasets: [{ label: "Önem (%)", data: topImp.map((f) => f.importance_pct), backgroundColor: "#15803d", borderRadius: 4 }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Bölme Katkısı (%)", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12 } } },
                y: { ticks: { font: { size: 12.5, weight: "bold" } } },
            },
        },
    });

    destroyChart("chart-dt-tuning");
    charts["chart-dt-tuning"] = new Chart(document.getElementById("chart-dt-tuning"), {
        type: "line",
        data: {
            labels: d.tuning_by_depth.depths,
            datasets: [
                { label: "Ortalama Eğitim RMSE", data: d.tuning_by_depth.train_rmse, borderColor: "#1d4ed8", borderWidth: 2.2, tension: 0.2, pointRadius: 5 },
                { label: "Ortalama Doğrulama RMSE", data: d.tuning_by_depth.val_rmse, borderColor: "#dc2626", borderWidth: 2.2, tension: 0.2, pointRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { font: { size: 13, weight: "bold" } } } },
            scales: {
                x: { title: { display: true, text: "Maksimum Ağaç Derinliği (max_depth)", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                y: { title: { display: true, text: "RMSE (% Toprak Nemi)", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
            },
        },
    });

    renderScatterAndTimeseries("chart-dt-scatter", "chart-dt-timeseries", d, "Decision Tree", "#d97706", "rgba(21, 128, 61, 0.45)");
}

/* ---------------- 4. Rastgele Orman Paneli ---------------- */
async function loadRfDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-rf-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/random-forest?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz Random Forest verisi");
        mlState.rfDashboardData = d;

        renderOverviewKpis("ml-rf-overview-kpis", d.experiments);
        renderZoneCards("ml-rf-zone-cards", d.experiments);
        applyRfFilterAndRender(false);
    } catch (err) {
        if (tbody) tbody.innerHTML = `<tr><td colspan="6"><div class="callout callout-warn">Random Forest sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applyRfFilterAndRender(allowReload = true) {
    const d = mlState.rfDashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "rf-filter-dataset");
    syncExperimentDropdown("rf-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadRfDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-rf-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="6" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_rows.toLocaleString("tr-TR")} / ${r.val_rows.toLocaleString("tr-TR")}</td>
            <td><code>n=${r.best_n_estimators}, depth=${r.best_max_depth}, split=${r.best_min_samples_split}, leaf=${r.best_min_samples_leaf}, feat=${r.best_max_features}</code></td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-rf-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-rf-mae", "chart-rf-rmse", "chart-rf-r2", "#7e22ce");
    renderRfDetailCharts(d);
}

function renderRfDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("rf-imp-title").textContent = `Özellik Önem Düzeyleri — ${label}`;
    document.getElementById("rf-tuning-title").textContent = `Hiperparametre Optimizasyonu — ${label}`;
    document.getElementById("rf-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("rf-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;

    destroyChart("chart-rf-importance");
    const topImp = d.feature_importance.slice(0, 10).reverse();
    charts["chart-rf-importance"] = new Chart(document.getElementById("chart-rf-importance"), {
        type: "bar",
        data: {
            labels: topImp.map((f) => f.display_label || f.feature_name),
            datasets: [{ label: "Önem (%)", data: topImp.map((f) => f.importance_pct), backgroundColor: "#7e22ce", borderRadius: 4 }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Bölme Katkısı (%)", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12 } } },
                y: { ticks: { font: { size: 12.5, weight: "bold" } } },
            },
        },
    });

    destroyChart("chart-rf-tuning");
    charts["chart-rf-tuning"] = new Chart(document.getElementById("chart-rf-tuning"), {
        type: "line",
        data: {
            labels: d.tuning_by_depth.depths,
            datasets: [
                { label: "Ortalama Eğitim RMSE", data: d.tuning_by_depth.train_rmse, borderColor: "#1d4ed8", borderWidth: 2.2, tension: 0.2, pointRadius: 5 },
                { label: "Ortalama Doğrulama RMSE", data: d.tuning_by_depth.val_rmse, borderColor: "#dc2626", borderWidth: 2.2, tension: 0.2, pointRadius: 5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { labels: { font: { size: 13, weight: "bold" } } } },
            scales: {
                x: { title: { display: true, text: "Maksimum Ağaç Derinliği (max_depth)", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                y: { title: { display: true, text: "RMSE (% Toprak Nemi)", font: { size: 13.5, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
            },
        },
    });

    renderScatterAndTimeseries("chart-rf-scatter", "chart-rf-timeseries", d, "Random Forest", "#d97706", "rgba(126, 34, 206, 0.45)");
}

/* ---------------- 5. SVR Paneli (Faz 6.4) ---------------- */
async function loadSvrDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-svr-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/svr?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz SVR verisi");
        mlState.svrDashboardData = d;

        renderOverviewKpis("ml-svr-overview-kpis", d.experiments);
        renderZoneCards("ml-svr-zone-cards", d.experiments);
        applySvrFilterAndRender(false);
    } catch (err) {
        if (tbody) tbody.innerHTML = `<tr><td colspan="7"><div class="callout callout-warn">SVR sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applySvrFilterAndRender(allowReload = true) {
    const d = mlState.svrDashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "svr-filter-dataset");
    syncExperimentDropdown("svr-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadSvrDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-svr-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="7" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_rows.toLocaleString("tr-TR")} / ${r.val_rows.toLocaleString("tr-TR")}</td>
            <td><code>kernel=${r.best_kernel}, C=${r.best_C}, ε=${r.best_epsilon}, γ=${r.best_gamma}</code></td>
            <td>${r.n_support_vectors.toLocaleString("tr-TR")} (%${r.support_vector_ratio_pct.toFixed(1)})</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-svr-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-svr-mae", "chart-svr-rmse", "chart-svr-r2", "#0f766e");
    renderSvrDetailCharts(d);
}

function renderSvrDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("svr-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("svr-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("svr-res-scatter-title").textContent = `Tahminlere Karşı Artıklar — ${label}`;
    document.getElementById("svr-res-hist-title").textContent = `Artık Dağılımı Histogramı — ${label}`;

    renderScatterAndTimeseries("chart-svr-scatter", "chart-svr-timeseries", d, "SVR", "#ea580c", "rgba(15, 118, 110, 0.45)");

    const r = d.residuals;
    if (r) {
        document.getElementById("svr-res-summary-text").textContent =
            `Artık Ortalaması: ${r.mean.toFixed(4)}% • Medyan: ${r.median.toFixed(4)}% • Std. Sapma: ${r.std.toFixed(4)}%`;

        destroyChart("chart-svr-residual-scatter");
        const pts = r.y_pred.map((v, i) => ({ x: v, y: r.residual[i] }));
        charts["chart-svr-residual-scatter"] = new Chart(document.getElementById("chart-svr-residual-scatter"), {
            type: "scatter",
            data: {
                datasets: [{ label: "Artık (Gerçek - Tahmin)", data: pts, backgroundColor: "rgba(15, 118, 110, 0.4)", pointRadius: 2.5 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "SVR Tahmini (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Artık (%)", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });

        destroyChart("chart-svr-residual-hist");
        charts["chart-svr-residual-hist"] = new Chart(document.getElementById("chart-svr-residual-hist"), {
            type: "bar",
            data: {
                labels: r.hist_labels,
                datasets: [{ label: "Gözlem Sayısı", data: r.hist_counts, backgroundColor: "#0f766e", borderRadius: 3 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "Artık Aralığı (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Gözlem Sayısı", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });
    }

    const featCard = document.getElementById("svr-feature-card");
    destroyChart("chart-svr-features");
    if (d.feature_analysis && d.feature_analysis.available && d.feature_analysis.items.length > 0) {
        featCard.classList.remove("hidden");
        document.getElementById("svr-feat-title").textContent = `Özellik Ağırlıkları (Doğrusal SVR) — ${label}`;
        const items = d.feature_analysis.items.slice(0, 12).reverse();
        charts["chart-svr-features"] = new Chart(document.getElementById("chart-svr-features"), {
            type: "bar",
            data: {
                labels: items.map((f) => f.display_label || f.feature_name),
                datasets: [{
                    label: "Katsayı",
                    data: items.map((f) => f.coefficient),
                    backgroundColor: items.map((f) => (f.coefficient >= 0 ? "#0f766e" : "#dc2626")),
                    borderRadius: 4,
                }],
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "Ölçeklendirilmiş SVR Katsayısı", font: { size: 13.5, weight: "bold" } } },
                    y: { ticks: { font: { size: 12, weight: "bold" } } },
                },
            },
        });
    } else {
        featCard.classList.add("hidden");
    }
}

/* ---------------- 6. XGBoost Paneli (Faz 6.5) ---------------- */
async function loadXgbDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-xgb-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/xgboost?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz XGBoost verisi");
        mlState.xgbDashboardData = d;

        renderOverviewKpis("ml-xgb-overview-kpis", d.experiments);
        renderZoneCards("ml-xgb-zone-cards", d.experiments);
        applyXgbFilterAndRender(false);
    } catch (err) {
        if (tbody) tbody.innerHTML = `<tr><td colspan="7"><div class="callout callout-warn">XGBoost sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applyXgbFilterAndRender(allowReload = true) {
    const d = mlState.xgbDashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "xgb-filter-dataset");
    syncExperimentDropdown("xgb-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadXgbDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-xgb-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="7" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_rows.toLocaleString("tr-TR")} / ${r.val_rows.toLocaleString("tr-TR")}</td>
            <td><code>n=${r.best_n_estimators}, depth=${r.best_max_depth}, lr=${r.best_learning_rate}, sub=${r.best_subsample}, col=${r.best_colsample_bytree}, λ=${r.best_reg_lambda}</code></td>
            <td>${r.best_fit_seconds.toFixed(3)} / ${r.best_predict_seconds.toFixed(4)}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-xgb-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-xgb-mae", "chart-xgb-rmse", "chart-xgb-r2", "#b45309");
    renderXgbDetailCharts(d);
}

function renderXgbDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("xgb-imp-title").textContent = `Model Tabanlı Özellik Önem Düzeyleri — ${label}`;
    document.getElementById("xgb-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("xgb-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("xgb-res-scatter-title").textContent = `Tahminlere Karşı Artıklar — ${label}`;
    document.getElementById("xgb-res-hist-title").textContent = `Artık Dağılımı Histogramı — ${label}`;

    destroyChart("chart-xgb-importance");
    const topImp = (d.feature_importance || []).slice(0, 10).reverse();
    charts["chart-xgb-importance"] = new Chart(document.getElementById("chart-xgb-importance"), {
        type: "bar",
        data: {
            labels: topImp.map((f) => f.display_label || f.feature_name),
            datasets: [{ label: "Önem (%)", data: topImp.map((f) => f.importance_pct), backgroundColor: "#b45309", borderRadius: 4 }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Model İçi Önem Katkısı (%)", font: { size: 13.5, weight: "bold" } } },
                y: { ticks: { font: { size: 12, weight: "bold" } } },
            },
        },
    });

    renderScatterAndTimeseries("chart-xgb-scatter", "chart-xgb-timeseries", d, "XGBoost", "#1d4ed8", "rgba(180, 83, 9, 0.45)");

    const r = d.residuals;
    if (r) {
        document.getElementById("xgb-res-summary-text").textContent =
            `Artık Ortalaması: ${r.mean.toFixed(4)}% • Medyan: ${r.median.toFixed(4)}% • Std. Sapma: ${r.std.toFixed(4)}%`;

        destroyChart("chart-xgb-residual-scatter");
        const pts = r.y_pred.map((v, i) => ({ x: v, y: r.residual[i] }));
        charts["chart-xgb-residual-scatter"] = new Chart(document.getElementById("chart-xgb-residual-scatter"), {
            type: "scatter",
            data: {
                datasets: [{ label: "Artık (Gerçek - Tahmin)", data: pts, backgroundColor: "rgba(180, 83, 9, 0.4)", pointRadius: 2.5 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "XGBoost Tahmini (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Artık (%)", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });

        destroyChart("chart-xgb-residual-hist");
        charts["chart-xgb-residual-hist"] = new Chart(document.getElementById("chart-xgb-residual-hist"), {
            type: "bar",
            data: {
                labels: r.hist_labels,
                datasets: [{ label: "Gözlem Sayısı", data: r.hist_counts, backgroundColor: "#b45309", borderRadius: 3 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "Artık Aralığı (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Gözlem Sayısı", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });
    }
}

/* ---------------- 7. CatBoost Paneli (Faz 6.6) ---------------- */
async function loadCatBoostDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-cb-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/catboost?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz CatBoost verisi");
        mlState.cbDashboardData = d;

        renderOverviewKpis("ml-cb-overview-kpis", d.experiments);
        renderZoneCards("ml-cb-zone-cards", d.experiments);
        applyCbFilterAndRender(false);
    } catch (err) {
        if (tbody) tbody.innerHTML = `<tr><td colspan="7"><div class="callout callout-warn">CatBoost sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applyCbFilterAndRender(allowReload = true) {
    const d = mlState.cbDashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "cb-filter-dataset");
    syncExperimentDropdown("cb-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadCatBoostDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-cb-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="7" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_rows.toLocaleString("tr-TR")} / ${r.val_rows.toLocaleString("tr-TR")}</td>
            <td><code>iter=${r.best_iterations}, depth=${r.best_depth}, lr=${r.best_learning_rate}, l2=${r.best_l2_leaf_reg}, loss=${r.best_loss_function}</code></td>
            <td>${r.best_fit_seconds.toFixed(3)} / ${r.best_predict_seconds.toFixed(4)}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-cb-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-cb-mae", "chart-cb-rmse", "chart-cb-r2", "#be123c");
    renderCbDetailCharts(d);
}

function renderCbDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("cb-imp-title").textContent = `Model Tabanlı Özellik Önem Düzeyleri — ${label}`;
    document.getElementById("cb-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("cb-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("cb-res-scatter-title").textContent = `Tahminlere Karşı Artıklar — ${label}`;
    document.getElementById("cb-res-hist-title").textContent = `Artık Dağılımı Histogramı — ${label}`;

    destroyChart("chart-cb-importance");
    const topImp = (d.feature_importance || []).slice(0, 10).reverse();
    charts["chart-cb-importance"] = new Chart(document.getElementById("chart-cb-importance"), {
        type: "bar",
        data: {
            labels: topImp.map((f) => f.display_label || f.feature_name),
            datasets: [{ label: "Önem (%)", data: topImp.map((f) => f.importance_pct), backgroundColor: "#be123c", borderRadius: 4 }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                x: { title: { display: true, text: "Model İçi Önem Katkısı (%)", font: { size: 13.5, weight: "bold" } } },
                y: { ticks: { font: { size: 12, weight: "bold" } } },
            },
        },
    });

    renderScatterAndTimeseries("chart-cb-scatter", "chart-cb-timeseries", d, "CatBoost", "#0369a1", "rgba(190, 18, 60, 0.45)");

    const r = d.residuals;
    if (r) {
        document.getElementById("cb-res-summary-text").textContent =
            `Artık Ortalaması: ${r.mean.toFixed(4)}% • Medyan: ${r.median.toFixed(4)}% • Std. Sapma: ${r.std.toFixed(4)}%`;

        destroyChart("chart-cb-residual-scatter");
        const pts = r.y_pred.map((v, i) => ({ x: v, y: r.residual[i] }));
        charts["chart-cb-residual-scatter"] = new Chart(document.getElementById("chart-cb-residual-scatter"), {
            type: "scatter",
            data: {
                datasets: [{ label: "Artık (Gerçek - Tahmin)", data: pts, backgroundColor: "rgba(190, 18, 60, 0.4)", pointRadius: 2.5 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "CatBoost Tahmini (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Artık (%)", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });

        destroyChart("chart-cb-residual-hist");
        charts["chart-cb-residual-hist"] = new Chart(document.getElementById("chart-cb-residual-hist"), {
            type: "bar",
            data: {
                labels: r.hist_labels,
                datasets: [{ label: "Gözlem Sayısı", data: r.hist_counts, backgroundColor: "#be123c", borderRadius: 3 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "Artık Aralığı (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Gözlem Sayısı", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });
    }
}

/* ---------------- 8. LSTM Paneli (Faz 7) ---------------- */
async function loadLstmDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-lstm-table tbody");
    const targetExp = selectedExperiment || "combined_all_zones_with_ec";
    try {
        const res = await fetch(`/api/ml/lstm?experiment=${encodeURIComponent(targetExp)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz LSTM verisi");
        mlState.lstmDashboardData = d;

        renderOverviewKpis("ml-lstm-overview-kpis", d.experiments);
        renderZoneCards("ml-lstm-zone-cards", d.experiments);
        applyLstmFilterAndRender(false);
    } catch (err) {
        if (tbody) tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-warn">LSTM sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function applyLstmFilterAndRender(allowReload = true) {
    const d = mlState.lstmDashboardData;
    if (!d) return;
    const rows = filterByDataset(d.experiments, "lstm-filter-dataset");
    syncExperimentDropdown("lstm-select-experiment", rows, d.selected_experiment);

    if (allowReload && rows.length > 0 && !rows.some((r) => r.experiment === d.selected_experiment)) {
        const nextExp = rows.find((r) => r.dataset === "combined_all_zones")?.experiment || rows[0].experiment;
        loadLstmDashboard(nextExp);
        return;
    }

    const tbody = document.querySelector("#ml-lstm-table tbody");
    tbody.innerHTML = rows.length === 0
        ? '<tr><td colspan="9" class="muted">Seçilen filtreye uyan deney bulunamadı.</td></tr>'
        : rows.map((r) => `
        <tr>
            <td><strong>${r.dataset_label}</strong></td>
            <td>${r.train_sequences.toLocaleString("tr-TR")} / ${r.val_sequences.toLocaleString("tr-TR")}</td>
            <td>${r.train_rejected_gaps.toLocaleString("tr-TR")} / ${r.val_rejected_gaps.toLocaleString("tr-TR")}</td>
            <td><code>lb=${r.best_lookback}, h=${r.best_hidden_size}, lr=${r.best_learning_rate}, drop=${r.best_dropout}</code></td>
            <td>${r.best_epoch} / ${r.epochs_completed}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_mse.toFixed(4)}</td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
        </tr>`).join("");

    renderSelectedKpis("ml-lstm-kpis", rows, d.selected_summary);
    renderComparisonBarCharts(rows, "chart-lstm-mae", "chart-lstm-rmse", "chart-lstm-r2", "#4338ca");
    renderLstmDetailCharts(d);
}

function renderLstmDetailCharts(d) {
    const label = d.selected_summary?.dataset_label || d.selected_experiment;
    document.getElementById("lstm-loss-title").textContent = `Eğitim ve Doğrulama Kayıp Eğrisi — ${label}`;
    document.getElementById("lstm-scatter-title").textContent = `Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("lstm-ts-title").textContent = `Zamana Göre Gerçek ve Tahmin Edilen Toprak Nemi — ${label}`;
    document.getElementById("lstm-res-scatter-title").textContent = `Tahminlere Karşı Artıklar — ${label}`;
    document.getElementById("lstm-res-hist-title").textContent = `Artık Dağılımı Histogramı — ${label}`;

    destroyChart("chart-lstm-loss");
    if (d.training_history) {
        charts["chart-lstm-loss"] = new Chart(document.getElementById("chart-lstm-loss"), {
            type: "line",
            data: {
                labels: d.training_history.epochs,
                datasets: [
                    { label: "Eğitim Kaybı (Ölçekli L1)", data: d.training_history.train_loss, borderColor: "#1d4ed8", borderWidth: 2.2, tension: 0.15, pointRadius: 3 },
                    { label: "Doğrulama Kaybı (Ölçekli L1)", data: d.training_history.val_loss, borderColor: "#dc2626", borderWidth: 2.2, tension: 0.15, pointRadius: 3 },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { font: { size: 13, weight: "bold" } } } },
                scales: {
                    x: { title: { display: true, text: "Epoch", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Kayıp (Ölçekli L1)", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });
    }

    renderScatterAndTimeseries("chart-lstm-scatter", "chart-lstm-timeseries", d, "LSTM", "#ea580c", "rgba(67, 56, 202, 0.45)");

    const r = d.residuals;
    if (r) {
        document.getElementById("lstm-res-summary-text").textContent =
            `Artık Ortalaması: ${r.mean.toFixed(4)}% • Medyan: ${r.median.toFixed(4)}% • Std. Sapma: ${r.std.toFixed(4)}%`;

        destroyChart("chart-lstm-residual-scatter");
        const pts = r.y_pred.map((v, i) => ({ x: v, y: r.residual[i] }));
        charts["chart-lstm-residual-scatter"] = new Chart(document.getElementById("chart-lstm-residual-scatter"), {
            type: "scatter",
            data: {
                datasets: [{ label: "Artık (Gerçek - Tahmin)", data: pts, backgroundColor: "rgba(67, 56, 202, 0.4)", pointRadius: 2.5 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "LSTM Tahmini (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Artık (%)", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });

        destroyChart("chart-lstm-residual-hist");
        charts["chart-lstm-residual-hist"] = new Chart(document.getElementById("chart-lstm-residual-hist"), {
            type: "bar",
            data: {
                labels: r.hist_labels,
                datasets: [{ label: "Gözlem Sayısı", data: r.hist_counts, backgroundColor: "#4338ca", borderRadius: 3 }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { title: { display: true, text: "Artık Aralığı (%)", font: { size: 13.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Gözlem Sayısı", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });
    }
}

/* ---------------- 9. Yedi Algoritmanın Karşılaştırılması (Ortak Örnekler & Özgün) ---------------- */
async function loadComparisonDashboard() {
    if (mlState.comparisonData) return;
    try {
        const res = await fetch("/api/ml/comparison");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        mlState.comparisonData = d;

        const commRows = onlyEcIncluded(d.common_experiments || []);
        const origRows = onlyEcIncluded(d.experiments || []);
        const c = d.common_combined_with_ec || d.combined_with_ec;
        const persist = (row, metric) => (row && row[`val_${metric}_persistence`] !== undefined ? [row[`val_${metric}_persistence`]] : []);
        const persistLabel = persist(c, "mae").length ? ["Persistence"] : [];
        const fmtPersist = (v) => (v === undefined ? "–" : v.toFixed(4));
        const persistR2Pill = (v) => (v === undefined ? "–" : `<span class="r2-pill ${v >= 0 ? "pos" : "neg"}">${v.toFixed(4)}</span>`);

        document.getElementById("ml-comp-kpis").innerHTML = `
            <div class="kpi-card kpi-blue"><div class="kpi-value">${c ? c.val_r2_lr.toFixed(4) : "-"}</div><div class="kpi-label">Linear Regression</div><div class="kpi-sub">MAE: ${c ? c.val_mae_lr.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_lr.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-green"><div class="kpi-value">${c ? c.val_r2_dt.toFixed(4) : "-"}</div><div class="kpi-label">Decision Tree</div><div class="kpi-sub">MAE: ${c ? c.val_mae_dt.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_dt.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value">${c ? c.val_r2_rf.toFixed(4) : "-"}</div><div class="kpi-label">Random Forest</div><div class="kpi-sub">MAE: ${c ? c.val_mae_rf.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_rf.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card"><div class="kpi-value">${c ? c.val_r2_svr.toFixed(4) : "-"}</div><div class="kpi-label">SVR</div><div class="kpi-sub">MAE: ${c ? c.val_mae_svr.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_svr.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-orange"><div class="kpi-value">${c ? c.val_r2_xgb.toFixed(4) : "-"}</div><div class="kpi-label">XGBoost (En Yüksek R²)</div><div class="kpi-sub">MAE: ${c ? c.val_mae_xgb.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_xgb.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-red"><div class="kpi-value">${c ? c.val_r2_cb.toFixed(4) : "-"}</div><div class="kpi-label">CatBoost (En Düşük MAE)</div><div class="kpi-sub">MAE: ${c ? c.val_mae_cb.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_cb.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card"><div class="kpi-value">${c ? c.val_r2_lstm.toFixed(4) : "-"}</div><div class="kpi-label">LSTM (Derin Öğrenme)</div><div class="kpi-sub">MAE: ${c ? c.val_mae_lstm.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_lstm.toFixed(4) + "%" : "-"}</div></div>
            ${persist(c, "r2").length ? `<div class="kpi-card"><div class="kpi-value">${c.val_r2_persistence.toFixed(4)}</div><div class="kpi-label">Persistence (Taban Çizgisi)</div><div class="kpi-sub">MAE: ${c.val_mae_persistence.toFixed(4)}% • RMSE: ${c.val_rmse_persistence.toFixed(4)}%</div></div>` : ""}
        `;

        if (c) {
            destroyChart("chart-comp-combined-mae");
            charts["chart-comp-combined-mae"] = new Chart(document.getElementById("chart-comp-combined-mae"), {
                type: "bar",
                data: {
                    labels: ["LR", "DT", "RF", "SVR", "XGBoost", "CatBoost", "LSTM"].concat(persistLabel),
                    datasets: [
                        { label: "Doğrulama MAE (%)", data: [c.val_mae_lr, c.val_mae_dt, c.val_mae_rf, c.val_mae_svr, c.val_mae_xgb, c.val_mae_cb, c.val_mae_lstm].concat(persist(c, "mae")), backgroundColor: "#1d4ed8", borderRadius: 6 },
                        { label: "Doğrulama RMSE (%)", data: [c.val_rmse_lr, c.val_rmse_dt, c.val_rmse_rf, c.val_rmse_svr, c.val_rmse_xgb, c.val_rmse_cb, c.val_rmse_lstm].concat(persist(c, "rmse")), backgroundColor: "#4338ca", borderRadius: 6 },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { font: { size: 13.5, weight: "bold" } } } },
                    scales: {
                        x: { ticks: { font: { size: 12, weight: "bold" } } },
                        y: { title: { display: true, text: "Hata (% Toprak Nemi)", font: { size: 14, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                    },
                },
            });

            destroyChart("chart-comp-combined-rmse");
            charts["chart-comp-combined-rmse"] = new Chart(document.getElementById("chart-comp-combined-rmse"), {
                type: "bar",
                data: {
                    labels: ["LR", "DT", "RF", "SVR", "XGBoost", "CatBoost", "LSTM"].concat(persistLabel),
                    datasets: [
                        { label: "Doğrulama R²", data: [c.val_r2_lr, c.val_r2_dt, c.val_r2_rf, c.val_r2_svr, c.val_r2_xgb, c.val_r2_cb, c.val_r2_lstm].concat(persist(c, "r2")), backgroundColor: ["#1d4ed8", "#15803d", "#7e22ce", "#0f766e", "#b45309", "#be123c", "#4338ca", "#94a3b8"], borderRadius: 6 },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { ticks: { font: { size: 12, weight: "bold" } } },
                        y: { min: 0.85, max: 0.98, title: { display: true, text: "Doğrulama R² Skoru", font: { size: 14, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                    },
                },
            });
        }

        destroyChart("chart-comp-all-rmse");
        charts["chart-comp-all-rmse"] = new Chart(document.getElementById("chart-comp-all-rmse"), {
            type: "bar",
            data: {
                labels: commRows.map((r) => r.dataset_label.replace(" — ", "\n")),
                datasets: [
                    { label: "Linear Regression (6.1)", data: commRows.map((r) => r.val_rmse_lr), backgroundColor: "#1d4ed8", borderRadius: 4 },
                    { label: "Decision Tree (6.2)", data: commRows.map((r) => r.val_rmse_dt), backgroundColor: "#15803d", borderRadius: 4 },
                    { label: "Random Forest (6.3)", data: commRows.map((r) => r.val_rmse_rf), backgroundColor: "#7e22ce", borderRadius: 4 },
                    { label: "SVR (6.4)", data: commRows.map((r) => r.val_rmse_svr), backgroundColor: "#0f766e", borderRadius: 4 },
                    { label: "XGBoost (6.5)", data: commRows.map((r) => r.val_rmse_xgb), backgroundColor: "#b45309", borderRadius: 4 },
                    { label: "CatBoost (6.6)", data: commRows.map((r) => r.val_rmse_cb), backgroundColor: "#be123c", borderRadius: 4 },
                    { label: "LSTM (7)", data: commRows.map((r) => r.val_rmse_lstm), backgroundColor: "#4338ca", borderRadius: 4 },
                    ...(commRows.length && commRows.every((r) => r.val_rmse_persistence !== undefined)
                        ? [{ label: "Persistence (taban çizgisi)", data: commRows.map((r) => r.val_rmse_persistence), backgroundColor: "#94a3b8", borderRadius: 4 }]
                        : []),
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { labels: { font: { size: 12.5, weight: "bold" } } } },
                scales: {
                    x: { ticks: { maxRotation: 15, minRotation: 0, font: { size: 12.5, weight: "bold" } } },
                    y: { title: { display: true, text: "Doğrulama RMSE (%)", font: { size: 14, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                },
            },
        });

        document.querySelector("#ml-comp-table tbody").innerHTML = commRows
            .map(
                (r) => `
            <tr>
                <td><strong>${r.dataset_label}</strong></td>
                <td>${r.common_val_rows.toLocaleString("tr-TR")} / ${r.excluded_val_rows.toLocaleString("tr-TR")}</td>
                <td>${r.val_mae_lr.toFixed(4)}</td>
                <td>${r.val_mae_dt.toFixed(4)}</td>
                <td>${r.val_mae_rf.toFixed(4)}</td>
                <td>${r.val_mae_svr.toFixed(4)}</td>
                <td>${r.val_mae_xgb.toFixed(4)}</td>
                <td>${r.val_mae_cb.toFixed(4)}</td>
                <td><strong>${r.val_mae_lstm.toFixed(4)}</strong></td>
                <td>${fmtPersist(r.val_mae_persistence)}</td>
                <td>${r.val_rmse_lr.toFixed(4)}</td>
                <td>${r.val_rmse_dt.toFixed(4)}</td>
                <td>${r.val_rmse_rf.toFixed(4)}</td>
                <td>${r.val_rmse_svr.toFixed(4)}</td>
                <td>${r.val_rmse_xgb.toFixed(4)}</td>
                <td>${r.val_rmse_cb.toFixed(4)}</td>
                <td><strong>${r.val_rmse_lstm.toFixed(4)}</strong></td>
                <td>${fmtPersist(r.val_rmse_persistence)}</td>
                <td><span class="r2-pill ${r.val_r2_lr >= 0 ? "pos" : "neg"}">${r.val_r2_lr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_dt >= 0 ? "pos" : "neg"}">${r.val_r2_dt.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_rf >= 0 ? "pos" : "neg"}">${r.val_r2_rf.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_svr >= 0 ? "pos" : "neg"}">${r.val_r2_svr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_xgb >= 0 ? "pos" : "neg"}">${r.val_r2_xgb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_cb >= 0 ? "pos" : "neg"}">${r.val_r2_cb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_lstm >= 0 ? "pos" : "neg"}">${r.val_r2_lstm.toFixed(4)}</span></td>
                <td>${persistR2Pill(r.val_r2_persistence)}</td>
            </tr>`
            )
            .join("");

        document.querySelector("#ml-comp-orig-table tbody").innerHTML = origRows
            .map(
                (r) => `
            <tr>
                <td><strong>${r.dataset_label}</strong></td>
                <td>${r.val_rows.toLocaleString("tr-TR")} / ${r.val_rows_lstm.toLocaleString("tr-TR")}</td>
                <td>${r.val_mae_lr.toFixed(4)}</td>
                <td>${r.val_mae_dt.toFixed(4)}</td>
                <td>${r.val_mae_rf.toFixed(4)}</td>
                <td>${r.val_mae_svr.toFixed(4)}</td>
                <td>${r.val_mae_xgb.toFixed(4)}</td>
                <td>${r.val_mae_cb.toFixed(4)}</td>
                <td><strong>${r.val_mae_lstm.toFixed(4)}</strong></td>
                <td>${fmtPersist(r.val_mae_persistence)}</td>
                <td><span class="r2-pill ${r.val_r2_lr >= 0 ? "pos" : "neg"}">${r.val_r2_lr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_dt >= 0 ? "pos" : "neg"}">${r.val_r2_dt.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_rf >= 0 ? "pos" : "neg"}">${r.val_r2_rf.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_svr >= 0 ? "pos" : "neg"}">${r.val_r2_svr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_xgb >= 0 ? "pos" : "neg"}">${r.val_r2_xgb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_cb >= 0 ? "pos" : "neg"}">${r.val_r2_cb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_lstm >= 0 ? "pos" : "neg"}">${r.val_r2_lstm.toFixed(4)}</span></td>
                <td>${persistR2Pill(r.val_r2_persistence)}</td>
            </tr>`
            )
            .join("");

        await loadEvaluationSection();
    } catch (err) {
        document.querySelector("#ml-comp-table tbody").innerHTML =
            `<tr><td colspan="26"><div class="callout callout-warn">Karşılaştırma verileri yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

/* ---------------- 9b. Doğrulama / Test Sonuçları ve Persistence (Bölüm C) ---------------- */
const EVAL_ALGO_ORDER = ["linear_regression", "decision_tree", "random_forest", "svr", "xgboost", "catboost", "lstm"];
const EVAL_ALGO_SHORT = { linear_regression: "LR", decision_tree: "DT", random_forest: "RF", svr: "SVR", xgboost: "XGBoost", catboost: "CatBoost", lstm: "LSTM" };
const EVAL_DATASET_ORDER = ["zone_1", "zone_2", "zone_4", "zone_5", "combined_all_zones"];

async function loadEvaluationSection() {
    const kpiEl = document.getElementById("ml-eval-kpis");
    const tbody = document.querySelector("#ml-eval-table tbody");
    if (!kpiEl || !tbody) return;
    try {
        const res = await fetch("/api/ml/evaluation");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!d.available) {
            kpiEl.innerHTML = "";
            tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-info">${d.message}</div></td></tr>`;
            return;
        }

        const rows = onlyEcIncluded(d.models).sort(
            (a, b) =>
                EVAL_DATASET_ORDER.indexOf(a.dataset) - EVAL_DATASET_ORDER.indexOf(b.dataset) ||
                EVAL_ALGO_ORDER.indexOf(a.algorithm) - EVAL_ALGO_ORDER.indexOf(b.algorithm)
        );
        const combined = rows.filter((r) => r.dataset === "combined_all_zones");
        const persistRef = (split) => d.persistence.find((p) => p.dataset === "combined_all_zones" && p.split === split && p.sample === "full");
        const pVal = persistRef("val");
        const pTest = persistRef("test");

        if (combined.length && pVal && pTest) {
            const best = combined.reduce((a, b) => (b.val_mae < a.val_mae ? b : a));
            const beatsVal = combined.filter((r) => r.beats_persistence_val).length;
            const beatsTest = combined.filter((r) => r.beats_persistence_test).length;
            kpiEl.innerHTML = `
                <div class="kpi-card"><div class="kpi-value">${pVal.mae.toFixed(4)}</div><div class="kpi-label">Persistence — Doğrulama MAE (Birleşik)</div><div class="kpi-sub">Test MAE: ${pTest.mae.toFixed(4)}% • Test R²: ${pTest.r2.toFixed(4)}</div></div>
                <div class="kpi-card kpi-red"><div class="kpi-value">${best.val_mae.toFixed(4)}</div><div class="kpi-label">En Düşük Doğrulama MAE: ${best.algorithm_label}</div><div class="kpi-sub">Test MAE: ${best.test_mae.toFixed(4)}% • Test R²: ${best.test_r2.toFixed(4)}</div></div>
                <div class="kpi-card kpi-green"><div class="kpi-value">${beatsTest} / ${combined.length}</div><div class="kpi-label">Test MAE'de Persistence'ı Geçen Model</div><div class="kpi-sub">Doğrulamada: ${beatsVal} / ${combined.length} (Birleşik Model)</div></div>
            `;

            destroyChart("chart-eval-val-test");
            charts["chart-eval-val-test"] = new Chart(document.getElementById("chart-eval-val-test"), {
                type: "bar",
                data: {
                    labels: combined.map((r) => EVAL_ALGO_SHORT[r.algorithm]).concat(["Persistence"]),
                    datasets: [
                        { label: "Doğrulama MAE (%)", data: combined.map((r) => r.val_mae).concat([pVal.mae]), backgroundColor: "#1d4ed8", borderRadius: 6 },
                        { label: "Test MAE (%)", data: combined.map((r) => r.test_mae).concat([pTest.mae]), backgroundColor: "#be123c", borderRadius: 6 },
                    ],
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { labels: { font: { size: 13.5, weight: "bold" } } } },
                    scales: {
                        x: { ticks: { font: { size: 12, weight: "bold" } } },
                        y: { title: { display: true, text: "MAE (% Toprak Nemi)", font: { size: 14, weight: "bold" } }, ticks: { font: { size: 12.5 } } },
                    },
                },
            });
            const periodNote =
                pTest.mae < pVal.mae
                    ? ` Persistence hatası doğrulamadan teste düştüğü için (24 saatlik ortalama nem değişimi testte daha küçük) doğrulama ve test MAE değerleri doğrudan kıyaslanmamalı; her kümede modeli Persistence ile karşılaştırmak daha anlamlıdır.`
                    : "";
            document.getElementById("ml-eval-explain").textContent =
                `Birleşik Modelde Persistence'ın doğrulama MAE'si ${pVal.mae.toFixed(4)}%, test MAE'si ${pTest.mae.toFixed(4)}%'dir. ` +
                `Persistence'ı geçen model sayısı: doğrulamada ${beatsVal}/${combined.length}, testte ${beatsTest}/${combined.length}.` +
                periodNote;
        }

        tbody.innerHTML = rows
            .map((r) => {
                const ratio = r.persistence_test_mae > 0 ? r.test_mae / r.persistence_test_mae : null;
                return `
            <tr>
                <td><strong>${r.dataset_label}</strong></td>
                <td>${r.algorithm_label}</td>
                <td>${r.val_mae.toFixed(4)}</td>
                <td><strong>${r.test_mae.toFixed(4)}</strong></td>
                <td>${r.persistence_val_mae.toFixed(4)}</td>
                <td>${r.persistence_test_mae.toFixed(4)}</td>
                <td><span class="r2-pill ${r.val_r2 >= 0 ? "pos" : "neg"}">${r.val_r2.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.test_r2 >= 0 ? "pos" : "neg"}">${r.test_r2.toFixed(4)}</span></td>
                <td>${ratio === null ? "–" : `<span class="r2-pill ${ratio < 1 ? "pos" : "neg"}">${ratio.toFixed(2)}×</span>`}</td>
            </tr>`;
            })
            .join("");
    } catch (err) {
        tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-warn">Test değerlendirmesi yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

/* ---------------- 6. Manuel Tahmin ---------------- */
async function loadManualPredictionSchema() {
    if (!mlState.schema) {
        const res = await fetch("/api/ml/linear-regression/schema");
        mlState.schema = await res.json();
        renderPredictionFields(mlState.schema);
    }
    syncPredictionFormVisibility();
}

function createFieldHtml(spec, isRequired) {
    const reqMark = isRequired ? '<span class="req">*</span>' : "";
    const reqAttr = isRequired ? "required" : "";
    return `
        <div class="pred-field" data-field-name="${spec.name}">
            <label for="input-${spec.name}">${spec.label} (${spec.unit}) ${reqMark}</label>
            <input
                type="number"
                id="input-${spec.name}"
                name="${spec.name}"
                min="${spec.min}"
                max="${spec.max}"
                step="${spec.step}"
                placeholder="Aralık: ${spec.min} – ${spec.max} ${spec.unit}"
                title="${spec.tooltip}"
                ${reqAttr}
            >
            <small class="field-hint">${spec.tooltip}</small>
        </div>
    `;
}

function renderPredictionFields(schema) {
    const algoSel = document.getElementById("pred-algorithm");
    if (algoSel && Array.isArray(schema.supported_algorithms)) {
        algoSel.innerHTML = schema.supported_algorithms
            .map((a) => `<option value="${a.id}">${a.label}</option>`)
            .join("");
    }
    const lstmNotice = document.getElementById("sim-lstm-notice");
    if (lstmNotice && Array.isArray(schema.unsupported_algorithms) && schema.unsupported_algorithms.length > 0) {
        const u = schema.unsupported_algorithms[0];
        lstmNotice.innerHTML = `<strong>${u.label} Hakkında:</strong> ${u.reason}`;
    }

    const byGroup = { soil: [], weather: [], irrigation: [] };
    schema.instantaneous_fields.forEach((f) => {
        if (byGroup[f.group]) byGroup[f.group].push(f);
    });

    document.getElementById("pred-group-soil").innerHTML = byGroup.soil
        .map((f) => createFieldHtml(f, f.required === true || f.required === "with_ec_only"))
        .join("");
    document.getElementById("pred-group-weather").innerHTML = byGroup.weather
        .map((f) => createFieldHtml(f, true))
        .join("");
    document.getElementById("pred-group-irrigation").innerHTML = byGroup.irrigation
        .map((f) => createFieldHtml(f, true))
        .join("");
    document.getElementById("pred-group-history").innerHTML = schema.historical_fields
        .map((f) => createFieldHtml(f, false))
        .join("");
}

function applyPresetScenario(presetId) {
    const schema = mlState.schema;
    if (!schema || !schema.presets || !schema.presets[presetId]) return;
    const p = schema.presets[presetId];
    const tsInput = document.getElementById("pred-timestamp");
    if (tsInput && p.timestamp) tsInput.value = p.timestamp;
    Object.entries(p.inputs || {}).forEach(([k, v]) => {
        const el = document.getElementById(`input-${k}`);
        if (el) el.value = v;
    });
    document.getElementById("sim-random-info")?.classList.add("hidden");
    const descEl = document.getElementById("sim-preset-desc");
    if (descEl) descEl.textContent = `${p.label}: ${p.description}`;
}

async function generateAndApplyRandomScenario() {
    const infoBox = document.getElementById("sim-random-info");
    const descEl = document.getElementById("sim-preset-desc");
    if (descEl) descEl.textContent = "";

    try {
        const q = mlState.lastScenarioRegime ? `?exclude_regime=${encodeURIComponent(mlState.lastScenarioRegime)}` : "";
        const res = await fetch(`/api/ml/simulator/random-scenario${q}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        mlState.lastScenarioRegime = d.regime;

        const tsInput = document.getElementById("pred-timestamp");
        if (tsInput && d.timestamp) tsInput.value = d.timestamp;

        const dsSel = document.getElementById("pred-dataset");
        const zoneSel = document.getElementById("pred-zone-id");
        if (dsSel && dsSel.value === "combined_all_zones") {
            if (zoneSel) zoneSel.value = String(d.zone_id);
        } else if (dsSel) {
            dsSel.value = `zone_${d.zone_id}`;
        }
        syncPredictionFormVisibility();

        Object.entries(d.inputs || {}).forEach(([k, v]) => {
            const el = document.getElementById(`input-${k}`);
            if (el) el.value = v;
        });

        if (infoBox) {
            infoBox.innerHTML = `
                <div><strong>Senaryo #${d.scenario_number} — ${d.title}</strong> (${d.dataset_label})</div>
                <div style="margin-top:4px;">${d.description}</div>
                <div style="margin-top:4px; font-size:12px; opacity:0.85;"><em>${d.simulated_label}</em></div>
            `;
            infoBox.classList.remove("hidden");
        }
    } catch (err) {
        if (infoBox) {
            infoBox.textContent = `Rastgele senaryo oluşturulamadı (${err.message}).`;
            infoBox.classList.remove("hidden");
        }
    }
}

function updateDecisionBanner(predValue) {
    const low = Number(document.getElementById("sim-thresh-low")?.value ?? 30);
    const high = Number(document.getElementById("sim-thresh-high")?.value ?? 70);
    const banner = document.getElementById("sim-decision-banner");
    if (!banner || typeof predValue !== "number") return;

    banner.classList.remove("low", "normal", "high");
    if (low >= high) {
        banner.textContent = "Alt eşik üst eşikten küçük olmalıdır (gösterim ayarı).";
        return;
    }
    if (predValue < low) {
        banner.classList.add("low");
        banner.textContent = `Tahmini nem seviyesi düşük görünüyor (${predValue.toFixed(2)}% < ${low.toFixed(0)}% referans alt eşiği).`;
    } else if (predValue > high) {
        banner.classList.add("high");
        banner.textContent = `Tahmini nem seviyesi yüksek görünüyor (${predValue.toFixed(2)}% > ${high.toFixed(0)}% referans üst eşiği).`;
    } else {
        banner.classList.add("normal");
        banner.textContent = `Tahmini nem seviyesi referans aralığında (${low.toFixed(0)}% – ${high.toFixed(0)}% gösterim aralığı).`;
    }
}

function syncPredictionFormVisibility() {
    const dataset = document.getElementById("pred-dataset").value;
    const histMode = document.getElementById("pred-history-mode").value;

    document.getElementById("pred-zone-id-group").classList.toggle("hidden", dataset !== "combined_all_zones");
    document.getElementById("pred-history-card").classList.toggle("hidden", histMode !== "full_history");
}

function collectSimulatorPayload() {
    const algorithm = document.getElementById("pred-algorithm")?.value || "catboost";
    const dataset = document.getElementById("pred-dataset").value;
    const ecMode = "with_ec";
    const historyMode = document.getElementById("pred-history-mode").value;
    const timestamp = document.getElementById("pred-timestamp").value;
    const zoneId = dataset === "combined_all_zones" ? Number(document.getElementById("pred-zone-id").value) : null;

    if (!timestamp) {
        return { error: "Lütfen geçerli bir Tarih ve Saat seçiniz." };
    }

    const inputs = {};
    const form = document.getElementById("manual-predict-form");
    for (const el of form.querySelectorAll('input[type="number"]')) {
        if (el.closest(".hidden")) continue;
        const raw = el.value.trim();
        if (raw === "") {
            if (el.required) {
                return { error: `Zorunlu alan eksik: ${el.name}.` };
            }
            inputs[el.name] = null;
        } else {
            inputs[el.name] = Number(raw);
        }
    }
    return { payload: { algorithm, dataset, ec_mode: ecMode, history_mode: historyMode, timestamp, zone_id: zoneId, inputs } };
}

async function handleManualPredictSubmit(e) {
    e.preventDefault();
    const errBox = document.getElementById("pred-error-box");
    const resCard = document.getElementById("pred-result-card");
    const whatifCard = document.getElementById("sim-whatif-card");
    errBox.classList.add("hidden");
    resCard.classList.add("hidden");
    if (whatifCard) whatifCard.classList.add("hidden");

    const collected = collectSimulatorPayload();
    if (collected.error) {
        errBox.textContent = collected.error;
        errBox.classList.remove("hidden");
        return;
    }

    try {
        const res = await fetch("/api/ml/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(collected.payload),
        });
        const data = await res.json();
        if (!res.ok) {
            errBox.textContent = data.detail || "Tahmin isteği başarısız oldu.";
            errBox.classList.remove("hidden");
            return;
        }

        const dispPred = data.out_of_physical_range ? data.predicted_soil_moisture_bounded : data.predicted_soil_moisture_raw;
        const delta = data.predicted_change_bounded;
        const sign = delta >= 0 ? "+" : "";

        document.getElementById("res-sm-value").textContent =
            `24s Tahmini Toprak Nemi: ${data.predicted_soil_moisture_raw.toFixed(2)}% (${sign}${delta.toFixed(2)} puan)`;
        document.getElementById("res-explanation").textContent = data.explanation;

        const fillEl = document.getElementById("sim-gauge-fill");
        const markerEl = document.getElementById("sim-gauge-current-marker");
        const centerLbl = document.getElementById("sim-gauge-center-label");
        if (fillEl) fillEl.style.width = `${Math.min(100, Math.max(0, dispPred)).toFixed(1)}%`;
        if (markerEl) markerEl.style.left = `${Math.min(100, Math.max(0, data.current_soil_moisture)).toFixed(1)}%`;
        if (centerLbl) centerLbl.textContent = `Mevcut: ${data.current_soil_moisture.toFixed(1)}% (Kırmızı Çizgi) → 24s Tahmin: ${dispPred.toFixed(1)}%`;

        const warnBox = document.getElementById("res-range-warning");
        if (data.warnings && data.warnings.length > 0) {
            warnBox.innerHTML = data.warnings.map((w) => `<div>${w}</div>`).join("");
            warnBox.classList.remove("hidden");
        } else {
            warnBox.classList.add("hidden");
        }

        document.getElementById("res-meta-grid").innerHTML = `
            <div class="kpi-card kpi-blue"><div class="kpi-value">${data.current_soil_moisture.toFixed(2)}%</div><div class="kpi-label">Mevcut Toprak Nemi</div><div class="kpi-sub">${data.prediction_timestamp}</div></div>
            <div class="kpi-card kpi-green"><div class="kpi-value">${dispPred.toFixed(2)}%</div><div class="kpi-label">24 Saat Sonrası Tahmin</div><div class="kpi-sub">${data.target_timestamp_24h}</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value">${sign}${delta.toFixed(2)}%</div><div class="kpi-label">Tahmini Değişim</div><div class="kpi-sub">Yüzde puan farkı</div></div>
            <div class="kpi-card kpi-orange"><div class="kpi-value" style="font-size:18px;">Bölge ${data.zone_id}</div><div class="kpi-label">${data.algorithm_label.split(" (")[0]}</div><div class="kpi-sub">Çıkarım süresi: ${data.inference_ms.toFixed(2)} ms</div></div>
        `;

        updateDecisionBanner(dispPred);

        const transEl = document.getElementById("sim-transparency-grid");
        if (transEl) {
            transEl.innerHTML = `
                <div class="sim-transparency-item"><strong>Kullanılan Algoritma</strong>${data.algorithm_label}</div>
                <div class="sim-transparency-item"><strong>Seçili Bölge / Veri Seti</strong>Bölge ${data.zone_id} (${data.dataset_label})</div>
                <div class="sim-transparency-item"><strong>Girilen / Doldurulan Özellikler</strong>${data.provided_instantaneous_count} anlık + ${data.provided_historical_count} geçmiş girildi; ${data.imputed_historical_count} geçmiş özellik eğitim kuralıyla işlendi</div>
                <div class="sim-transparency-item"><strong>Ön İşleme Hattı</strong>${data.uses_saved_pipeline ? "Kayıtlı sklearn Pipeline kullanılıyor" : "Kayıtlı yerel CatBoost işleme kullanılıyor"} — ${data.preprocessing_note}</div>
            `;
        }

        mlState.simBaseline = { payload: collected.payload, result: data };
        if (whatifCard) {
            document.getElementById("whatif-sm").value = collected.payload.inputs.soil_moisture;
            document.getElementById("whatif-temp").value = collected.payload.inputs.weather_temp;
            document.getElementById("whatif-rain").value = collected.payload.inputs.weather_rain;
            document.getElementById("whatif-irr").value = collected.payload.inputs.irrigation_duration_minutes;
            document.getElementById("whatif-results-wrap").classList.add("hidden");
            document.getElementById("whatif-error-box").classList.add("hidden");
            whatifCard.classList.remove("hidden");
        }

        resCard.classList.remove("hidden");
    } catch (_err) {
        errBox.textContent = "Tahmin isteği sırasında ağ hatası oluştu.";
        errBox.classList.remove("hidden");
    }
}

async function runWhatIfSimulation() {
    if (!mlState.simBaseline) return;
    const errBox = document.getElementById("whatif-error-box");
    const wrap = document.getElementById("whatif-results-wrap");
    errBox.classList.add("hidden");
    wrap.classList.add("hidden");

    const basePayload = mlState.simBaseline.payload;
    const baseRes = mlState.simBaseline.result;
    const modInputs = { ...basePayload.inputs };
    modInputs.soil_moisture = Number(document.getElementById("whatif-sm").value);
    modInputs.weather_temp = Number(document.getElementById("whatif-temp").value);
    modInputs.weather_rain = Number(document.getElementById("whatif-rain").value);
    modInputs.irrigation_duration_minutes = Number(document.getElementById("whatif-irr").value);

    try {
        const res = await fetch("/api/ml/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...basePayload, inputs: modInputs }),
        });
        const modRes = await res.json();
        if (!res.ok) {
            errBox.textContent = modRes.detail || "What-if simülasyonu başarısız oldu.";
            errBox.classList.remove("hidden");
            return;
        }

        const baseVal = baseRes.out_of_physical_range ? baseRes.predicted_soil_moisture_bounded : baseRes.predicted_soil_moisture_raw;
        const modVal = modRes.out_of_physical_range ? modRes.predicted_soil_moisture_bounded : modRes.predicted_soil_moisture_raw;
        const diff = modVal - baseVal;
        const sign = diff >= 0 ? "+" : "";

        document.getElementById("whatif-kpis").innerHTML = `
            <div class="kpi-card kpi-blue"><div class="kpi-value">${baseVal.toFixed(2)}%</div><div class="kpi-label">Baz Senaryo Tahmini</div><div class="kpi-sub">Çıkarım: ${baseRes.inference_ms.toFixed(2)} ms</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value">${modVal.toFixed(2)}%</div><div class="kpi-label">Değiştirilmiş Senaryo</div><div class="kpi-sub">Çıkarım: ${modRes.inference_ms.toFixed(2)} ms</div></div>
            <div class="kpi-card ${diff >= 0 ? "kpi-green" : "kpi-red"}"><div class="kpi-value">${sign}${diff.toFixed(2)}%</div><div class="kpi-label">Fark (Yüzde Puan)</div><div class="kpi-sub">Model tabanlı what-if farkı</div></div>
        `;

        destroyChart("chart-sim-whatif");
        charts["chart-sim-whatif"] = new Chart(document.getElementById("chart-sim-whatif"), {
            type: "bar",
            data: {
                labels: ["Baz Senaryo (24s Tahmin)", "Değiştirilmiş Senaryo (24s Tahmin)"],
                datasets: [{
                    label: "Tahmini Toprak Nemi (%)",
                    data: [baseVal, modVal],
                    backgroundColor: ["#1d4ed8", "#15803d"],
                    borderRadius: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y: { min: 0, max: 100, title: { display: true, text: "Toprak Nemi (%)", font: { size: 13.5, weight: "bold" } } },
                },
            },
        });
        wrap.classList.remove("hidden");
    } catch (_err) {
        errBox.textContent = "What-if simülasyonu sırasında ağ hatası oluştu.";
        errBox.classList.remove("hidden");
    }
}

document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".ml-subnav-item, .ml-tab").forEach((btn) => {
        btn.addEventListener("click", () => showSection("ml", btn.dataset.mlPage));
    });

    document.getElementById("ml-filter-dataset")?.addEventListener("change", () => applyLrFilterAndRender(true));
    document.getElementById("ml-select-experiment")?.addEventListener("change", (e) => loadLrDashboard(e.target.value));

    document.getElementById("dt-filter-dataset")?.addEventListener("change", () => applyDtFilterAndRender(true));
    document.getElementById("dt-select-experiment")?.addEventListener("change", (e) => loadDtDashboard(e.target.value));

    document.getElementById("rf-filter-dataset")?.addEventListener("change", () => applyRfFilterAndRender(true));
    document.getElementById("rf-select-experiment")?.addEventListener("change", (e) => loadRfDashboard(e.target.value));

    document.getElementById("svr-filter-dataset")?.addEventListener("change", () => applySvrFilterAndRender(true));
    document.getElementById("svr-select-experiment")?.addEventListener("change", (e) => loadSvrDashboard(e.target.value));

    document.getElementById("xgb-filter-dataset")?.addEventListener("change", () => applyXgbFilterAndRender(true));
    document.getElementById("xgb-select-experiment")?.addEventListener("change", (e) => loadXgbDashboard(e.target.value));

    document.getElementById("cb-filter-dataset")?.addEventListener("change", () => applyCbFilterAndRender(true));
    document.getElementById("cb-select-experiment")?.addEventListener("change", (e) => loadCatBoostDashboard(e.target.value));

    document.getElementById("lstm-filter-dataset")?.addEventListener("change", () => applyLstmFilterAndRender(true));
    document.getElementById("lstm-select-experiment")?.addEventListener("change", (e) => loadLstmDashboard(e.target.value));

    document.getElementById("pred-dataset")?.addEventListener("change", syncPredictionFormVisibility);
    document.getElementById("pred-history-mode")?.addEventListener("change", syncPredictionFormVisibility);

    document.getElementById("manual-predict-form")?.addEventListener("submit", handleManualPredictSubmit);
    document.getElementById("btn-random-scenario")?.addEventListener("click", generateAndApplyRandomScenario);
    document.querySelectorAll(".sim-preset-btn").forEach((btn) => {
        btn.addEventListener("click", () => applyPresetScenario(btn.dataset.preset));
    });
    document.getElementById("sim-thresh-low")?.addEventListener("input", () => {
        if (mlState.simBaseline) {
            const r = mlState.simBaseline.result;
            updateDecisionBanner(r.out_of_physical_range ? r.predicted_soil_moisture_bounded : r.predicted_soil_moisture_raw);
        }
    });
    document.getElementById("sim-thresh-high")?.addEventListener("input", () => {
        if (mlState.simBaseline) {
            const r = mlState.simBaseline.result;
            updateDecisionBanner(r.out_of_physical_range ? r.predicted_soil_moisture_bounded : r.predicted_soil_moisture_raw);
        }
    });
    document.getElementById("btn-whatif-run")?.addEventListener("click", runWhatIfSimulation);
    document.getElementById("btn-predict-clear")?.addEventListener("click", () => {
        document.getElementById("manual-predict-form").reset();
        document.getElementById("pred-error-box").classList.add("hidden");
        document.getElementById("pred-result-card").classList.add("hidden");
        document.getElementById("sim-whatif-card")?.classList.add("hidden");
        mlState.simBaseline = null;
        syncPredictionFormVisibility();
    });
});
