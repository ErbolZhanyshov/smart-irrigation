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
    predict: "Manuel Tahmin – 24 Saatlik Toprak Nemi",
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
};

function showMlPage(page = "overview") {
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
    const objEl = document.getElementById("ml-ov-objective");
    try {
        const res = await fetch("/api/ml/overview");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();

        objEl.innerHTML = `
        <div class="info-row"><strong>Proje Amacı</strong><span>${d.project_objective}</span></div>
        <div class="info-row"><strong>Tahmin Hedefi</strong><span>24 Saat Sonraki Gerçek Toprak Nemi (<code>${d.prediction_target.primary}</code>, ${d.prediction_target.horizon})</span></div>
        <div class="info-row"><strong>Regresyon Nedir?</strong><span>${d.regression_explanation}</span></div>
        <div class="info-row"><strong>Linear Regression (OLS)</strong><span>${d.linear_regression_explanation}</span></div>
        <div class="info-row"><strong>Decision Tree</strong><span>${d.decision_tree_explanation || ""}</span></div>
        <div class="info-row"><strong>Random Forest</strong><span>${d.random_forest_explanation || ""}</span></div>
        <div class="info-row"><strong>SVR</strong><span>${d.svr_explanation || ""}</span></div>
        <div class="info-row"><strong>XGBoost</strong><span>${d.xgboost_explanation || ""}</span></div>
        <div class="info-row"><strong>CatBoost</strong><span>${d.catboost_explanation || ""}</span></div>
        <div class="info-row"><strong>LSTM</strong><span>${d.lstm_explanation || ""}</span></div>
    `;

        document.getElementById("ml-ov-workflow").innerHTML = d.workflow
            .map(
                (w) => `
        <div class="ml-workflow-step">
            <span class="step-num">Adım ${w.step}</span>
            <h4>${w.name}</h4>
            <p class="muted" style="font-size:13px; margin-top:4px;">${w.description}</p>
        </div>`
            )
            .join("");

        document.getElementById("ml-ov-test-notice").innerHTML =
            `<strong>Test Seti Durumu:</strong> ${d.split_info.test_set_status} (${d.split_info.strategy})`;

        document.getElementById("ml-ov-kpis").innerHTML = `
        <div class="kpi-card kpi-orange"><div class="kpi-value">5</div><div class="kpi-label">Deney Sayısı (Her Model)</div><div class="kpi-sub">4 aktif bölge + 1 birleşik model</div></div>
        <div class="kpi-card kpi-blue"><div class="kpi-value">${d.split_info.combined_train_rows.toLocaleString("tr-TR")}</div><div class="kpi-label">Birleşik Eğitim Satırı</div><div class="kpi-sub">Kronolojik %70</div></div>
        <div class="kpi-card kpi-green"><div class="kpi-value">${d.split_info.combined_val_rows.toLocaleString("tr-TR")}</div><div class="kpi-label">Birleşik Doğrulama Satırı</div><div class="kpi-sub">24 saat ambargo sonrası</div></div>
    `;

        document.getElementById("ml-ov-zones").innerHTML =
            d.active_zones
                .map((z) => `<div class="info-row"><strong>Bölge ${z.zone}</strong><span>${z.crop}</span></div>`)
                .join("") +
            `<div class="info-row"><strong>Bölge ${d.excluded_zone.zone} (Hariç)</strong><span>${d.excluded_zone.reason}</span></div>`;

        document.getElementById("ml-ov-metrics").innerHTML = d.metrics_guide
            .map((m) => `<div class="info-row"><strong>${m.metric} (${m.full_name})</strong><span>${m.description}</span></div>`)
            .join("");

        mlState.overviewLoaded = true;
    } catch (err) {
        objEl.innerHTML = `<div class="callout callout-warn">ML genel bakış verileri yüklenemedi (${err.message}).</div>`;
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

        document.getElementById("ml-comp-kpis").innerHTML = `
            <div class="kpi-card kpi-blue"><div class="kpi-value">${c ? c.val_r2_lr.toFixed(4) : "-"}</div><div class="kpi-label">Linear Regression</div><div class="kpi-sub">MAE: ${c ? c.val_mae_lr.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_lr.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-green"><div class="kpi-value">${c ? c.val_r2_dt.toFixed(4) : "-"}</div><div class="kpi-label">Decision Tree</div><div class="kpi-sub">MAE: ${c ? c.val_mae_dt.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_dt.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value">${c ? c.val_r2_rf.toFixed(4) : "-"}</div><div class="kpi-label">Random Forest</div><div class="kpi-sub">MAE: ${c ? c.val_mae_rf.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_rf.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card"><div class="kpi-value">${c ? c.val_r2_svr.toFixed(4) : "-"}</div><div class="kpi-label">SVR</div><div class="kpi-sub">MAE: ${c ? c.val_mae_svr.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_svr.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-orange"><div class="kpi-value">${c ? c.val_r2_xgb.toFixed(4) : "-"}</div><div class="kpi-label">XGBoost (En Yüksek R²)</div><div class="kpi-sub">MAE: ${c ? c.val_mae_xgb.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_xgb.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card kpi-red"><div class="kpi-value">${c ? c.val_r2_cb.toFixed(4) : "-"}</div><div class="kpi-label">CatBoost (En Düşük MAE)</div><div class="kpi-sub">MAE: ${c ? c.val_mae_cb.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_cb.toFixed(4) + "%" : "-"}</div></div>
            <div class="kpi-card"><div class="kpi-value">${c ? c.val_r2_lstm.toFixed(4) : "-"}</div><div class="kpi-label">LSTM (Derin Öğrenme)</div><div class="kpi-sub">MAE: ${c ? c.val_mae_lstm.toFixed(4) + "%" : "-"} • RMSE: ${c ? c.val_rmse_lstm.toFixed(4) + "%" : "-"}</div></div>
        `;

        if (c) {
            destroyChart("chart-comp-combined-mae");
            charts["chart-comp-combined-mae"] = new Chart(document.getElementById("chart-comp-combined-mae"), {
                type: "bar",
                data: {
                    labels: ["LR", "DT", "RF", "SVR", "XGBoost", "CatBoost", "LSTM"],
                    datasets: [
                        { label: "Doğrulama MAE (%)", data: [c.val_mae_lr, c.val_mae_dt, c.val_mae_rf, c.val_mae_svr, c.val_mae_xgb, c.val_mae_cb, c.val_mae_lstm], backgroundColor: "#1d4ed8", borderRadius: 6 },
                        { label: "Doğrulama RMSE (%)", data: [c.val_rmse_lr, c.val_rmse_dt, c.val_rmse_rf, c.val_rmse_svr, c.val_rmse_xgb, c.val_rmse_cb, c.val_rmse_lstm], backgroundColor: "#4338ca", borderRadius: 6 },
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
                    labels: ["LR", "DT", "RF", "SVR", "XGBoost", "CatBoost", "LSTM"],
                    datasets: [
                        { label: "Doğrulama R²", data: [c.val_r2_lr, c.val_r2_dt, c.val_r2_rf, c.val_r2_svr, c.val_r2_xgb, c.val_r2_cb, c.val_r2_lstm], backgroundColor: ["#1d4ed8", "#15803d", "#7e22ce", "#0f766e", "#b45309", "#be123c", "#4338ca"], borderRadius: 6 },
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
                <td>${r.val_rmse_lr.toFixed(4)}</td>
                <td>${r.val_rmse_dt.toFixed(4)}</td>
                <td>${r.val_rmse_rf.toFixed(4)}</td>
                <td>${r.val_rmse_svr.toFixed(4)}</td>
                <td>${r.val_rmse_xgb.toFixed(4)}</td>
                <td>${r.val_rmse_cb.toFixed(4)}</td>
                <td><strong>${r.val_rmse_lstm.toFixed(4)}</strong></td>
                <td><span class="r2-pill ${r.val_r2_lr >= 0 ? "pos" : "neg"}">${r.val_r2_lr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_dt >= 0 ? "pos" : "neg"}">${r.val_r2_dt.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_rf >= 0 ? "pos" : "neg"}">${r.val_r2_rf.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_svr >= 0 ? "pos" : "neg"}">${r.val_r2_svr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_xgb >= 0 ? "pos" : "neg"}">${r.val_r2_xgb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_cb >= 0 ? "pos" : "neg"}">${r.val_r2_cb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_lstm >= 0 ? "pos" : "neg"}">${r.val_r2_lstm.toFixed(4)}</span></td>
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
                <td><span class="r2-pill ${r.val_r2_lr >= 0 ? "pos" : "neg"}">${r.val_r2_lr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_dt >= 0 ? "pos" : "neg"}">${r.val_r2_dt.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_rf >= 0 ? "pos" : "neg"}">${r.val_r2_rf.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_svr >= 0 ? "pos" : "neg"}">${r.val_r2_svr.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_xgb >= 0 ? "pos" : "neg"}">${r.val_r2_xgb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_cb >= 0 ? "pos" : "neg"}">${r.val_r2_cb.toFixed(4)}</span></td>
                <td><span class="r2-pill ${r.val_r2_lstm >= 0 ? "pos" : "neg"}">${r.val_r2_lstm.toFixed(4)}</span></td>
            </tr>`
            )
            .join("");
    } catch (err) {
        document.querySelector("#ml-comp-table tbody").innerHTML =
            `<tr><td colspan="23"><div class="callout callout-warn">Karşılaştırma verileri yüklenemedi (${err.message}).</div></td></tr>`;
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

function syncPredictionFormVisibility() {
    const dataset = document.getElementById("pred-dataset").value;
    const histMode = document.getElementById("pred-history-mode").value;

    document.getElementById("pred-zone-id-group").classList.toggle("hidden", dataset !== "combined_all_zones");
    document.getElementById("pred-history-card").classList.toggle("hidden", histMode !== "full_history");
}

async function handleManualPredictSubmit(e) {
    e.preventDefault();
    const errBox = document.getElementById("pred-error-box");
    const resCard = document.getElementById("pred-result-card");
    errBox.classList.add("hidden");
    resCard.classList.add("hidden");

    const dataset = document.getElementById("pred-dataset").value;
    const ecMode = "with_ec";
    const historyMode = document.getElementById("pred-history-mode").value;
    const timestamp = document.getElementById("pred-timestamp").value;
    const zoneId = dataset === "combined_all_zones" ? Number(document.getElementById("pred-zone-id").value) : null;

    if (!timestamp) {
        errBox.textContent = "Lütfen geçerli bir Tarih ve Saat seçiniz.";
        errBox.classList.remove("hidden");
        return;
    }

    const inputs = {};
    const form = document.getElementById("manual-predict-form");
    for (const el of form.querySelectorAll('input[type="number"]')) {
        if (el.closest(".hidden")) continue;
        const raw = el.value.trim();
        if (raw === "") {
            if (el.required) {
                errBox.textContent = `Zorunlu alan eksik: ${el.name}.`;
                errBox.classList.remove("hidden");
                return;
            }
            inputs[el.name] = null;
        } else {
            inputs[el.name] = Number(raw);
        }
    }

    try {
        const res = await fetch("/api/ml/linear-regression/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                dataset,
                ec_mode: ecMode,
                history_mode: historyMode,
                timestamp,
                zone_id: zoneId,
                inputs,
            }),
        });
        const data = await res.json();
        if (!res.ok) {
            errBox.textContent = data.detail || "Tahmin isteği başarısız oldu.";
            errBox.classList.remove("hidden");
            return;
        }

        document.getElementById("res-sm-value").textContent =
            `Tahmin Edilen Toprak Nemi: ${data.predicted_soil_moisture_raw.toFixed(2)}%`;
        document.getElementById("res-explanation").textContent = data.explanation;

        const warnBox = document.getElementById("res-range-warning");
        if (data.warnings && data.warnings.length > 0) {
            const extra = data.out_of_physical_range
                ? ` (Fiziksel %0–100 sınırlandırılmış değer: ${data.predicted_soil_moisture_bounded.toFixed(2)}%)`
                : "";
            warnBox.innerHTML = data.warnings.map((w) => `<div>${w}${extra}</div>`).join("");
            warnBox.classList.remove("hidden");
        } else {
            warnBox.classList.add("hidden");
        }

        document.getElementById("res-meta-grid").innerHTML = `
            <div class="kpi-card kpi-green"><div class="kpi-value">Bölge ${data.zone_id}</div><div class="kpi-label">Seçili Bölge</div><div class="kpi-sub">${data.dataset_label}</div></div>
            <div class="kpi-card kpi-blue"><div class="kpi-value" style="font-size:20px;">${data.prediction_timestamp}</div><div class="kpi-label">Tahmin Zamanı</div><div class="kpi-sub">Girdi zamanı (t)</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value" style="font-size:20px;">${data.target_timestamp_24h}</div><div class="kpi-label">Hedef Zaman</div><div class="kpi-sub">24 saat sonrası (t + 24h)</div></div>
            <div class="kpi-card kpi-orange"><div class="kpi-value" style="font-size:20px;">${data.provided_historical_count} / ${data.provided_historical_count + data.imputed_historical_count}</div><div class="kpi-label">Girilen Geçmiş Özellik</div><div class="kpi-sub">${data.imputed_historical_count > 0 ? `${data.imputed_historical_count} özellik eğitim medyanı ile dolduruldu` : "Tüm geçmiş özellikler girildi"}</div></div>
        `;
        resCard.classList.remove("hidden");
    } catch (_err) {
        errBox.textContent = "Tahmin isteği sırasında ağ hatası oluştu.";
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
    document.getElementById("btn-predict-clear")?.addEventListener("click", () => {
        document.getElementById("manual-predict-form").reset();
        document.getElementById("pred-error-box").classList.add("hidden");
        document.getElementById("pred-result-card").classList.add("hidden");
        syncPredictionFormVisibility();
    });
});
