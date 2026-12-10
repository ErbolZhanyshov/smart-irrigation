/* Akıllı Sulama Sistemi – Faz 6.1 Doğrusal Regresyon & Faz 6.2 Karar Ağacı İstemcisi */
const ML_PAGE_TITLES = {
    overview: "Makine Öğrenmesi Genel Bakış",
    "linear-regression": "Doğrusal Regresyon Sonuç Paneli (Faz 6.1)",
    "decision-tree": "Karar Ağacı Regresyonu Sonuç Paneli (Faz 6.2)",
    "random-forest": "Rastgele Orman Regresyonu Sonuç Paneli (Faz 6.3)",
    predict: "Manuel Tahmin – 24 Saatlik Toprak Nemi",
};

const mlState = {
    overviewLoaded: false,
    dashboardData: null,
    dtDashboardData: null,
    rfDashboardData: null,
    schema: null,
};

function showMlPage(page = "overview") {
    const valid = ["overview", "linear-regression", "decision-tree", "random-forest", "predict"];
    const target = valid.includes(page) ? page : "overview";

    document.querySelectorAll(".ml-panel").forEach((el) => el.classList.add("hidden"));
    const panel = document.getElementById(`ml-panel-${target}`);
    if (panel) panel.classList.remove("hidden");

    document.getElementById("ml-main-title").textContent = ML_PAGE_TITLES[target];
    document.querySelectorAll(".ml-tab, .ml-subnav-item").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.mlPage === target);
    });

    if (target === "overview") loadMlOverview();
    else if (target === "linear-regression") loadLrDashboard();
    else if (target === "decision-tree") loadDtDashboard();
    else if (target === "random-forest") loadRfDashboard();
    else if (target === "predict") loadManualPredictionSchema();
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
        <div class="info-row"><strong>Birincil Hedef</strong><span><code>${d.prediction_target.primary}</code> (${d.prediction_target.horizon})</span></div>
        <div class="info-row"><strong>İkincil Hedef (İleriye Dönük)</strong><span><code>${d.prediction_target.secondary_future}</code></span></div>
        <div class="info-row"><strong>Regresyon Nedir?</strong><span>${d.regression_explanation}</span></div>
        <div class="info-row"><strong>Doğrusal Regresyon (OLS)</strong><span>${d.linear_regression_explanation}</span></div>
        <div class="info-row"><strong>Karar Ağacı Regresyonu</strong><span>${d.decision_tree_explanation || ""}</span></div>
        <div class="info-row"><strong>Rastgele Orman Regresyonu</strong><span>${d.random_forest_explanation || ""}</span></div>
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
        <div class="kpi-card"><div class="kpi-value">${d.experiments_count}</div><div class="kpi-label">Kayıtlı Deney (Her Model)</div><div class="kpi-sub">5 veri seti × 2 EC modu</div></div>
        <div class="kpi-card"><div class="kpi-value">${d.split_info.combined_train_rows.toLocaleString("tr-TR")}</div><div class="kpi-label">Birleşik Eğitim Satırı</div><div class="kpi-sub">Kronolojik %70</div></div>
        <div class="kpi-card"><div class="kpi-value">${d.split_info.combined_val_rows.toLocaleString("tr-TR")}</div><div class="kpi-label">Birleşik Doğrulama Satırı</div><div class="kpi-sub">24 saat ambargo sonrası</div></div>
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
    const url = selectedExperiment
        ? `/api/ml/linear-regression?experiment=${encodeURIComponent(selectedExperiment)}`
        : "/api/ml/linear-regression";
    try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz deney verisi");
        mlState.dashboardData = d;

        const expSel = document.getElementById("ml-select-experiment");
        if (expSel.options.length === 0) {
            d.experiments.forEach((e) => {
                const opt = document.createElement("option");
                opt.value = e.experiment;
                opt.textContent = `${e.experiment} (Val MAE=${e.val_mae.toFixed(2)}, R²=${e.val_r2.toFixed(2)})`;
                expSel.appendChild(opt);
            });
        }
        expSel.value = d.selected_experiment;

        renderLrFilteredView();
        renderLrDetailCharts(d);
    } catch (err) {
        tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-warn">Doğrusal Regresyon sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
    }
}

function getFilteredExperiments() {
    const dsFilter = document.getElementById("ml-filter-dataset").value;
    const ecFilter = document.getElementById("ml-filter-ec").value;
    return (mlState.dashboardData?.experiments || []).filter((e) => {
        if (dsFilter !== "all" && e.dataset !== dsFilter) return false;
        if (ecFilter !== "all" && e.ec_mode !== ecFilter) return false;
        return true;
    });
}

function renderLrFilteredView() {
    const rows = getFilteredExperiments();
    const tbody = document.querySelector("#ml-lr-table tbody");
    if (rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" class="muted">Seçilen filtrelere uyan deney bulunamadı.</td></tr>';
    } else {
        tbody.innerHTML = rows
            .map(
                (r) => `
        <tr>
            <td><code>${r.experiment}</code></td>
            <td>${r.train_rows.toLocaleString("tr-TR")}</td>
            <td>${r.val_rows.toLocaleString("tr-TR")}</td>
            <td>${r.val_ec_missing_pct === null ? "—" : r.val_ec_missing_pct.toFixed(1) + "%"}</td>
            <td>${r.train_mae.toFixed(4)}</td>
            <td>${r.train_r2.toFixed(4)}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td>${r.val_r2.toFixed(4)}</td>
        </tr>`
            )
            .join("");
    }

    const sel = mlState.dashboardData?.selected_summary;
    const combWithEc = mlState.dashboardData?.experiments.find((e) => e.experiment === "combined_all_zones_with_ec");
    document.getElementById("ml-lr-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-value">${rows.length}</div><div class="kpi-label">Filtrelenen Deney</div><div class="kpi-sub">Toplam 10 deneyden</div></div>
        <div class="kpi-card"><div class="kpi-value">${combWithEc ? combWithEc.val_r2.toFixed(4) : "-"}</div><div class="kpi-label">Birleşik (EC Dahil) Val R²</div><div class="kpi-sub">Val MAE: ${combWithEc ? combWithEc.val_mae.toFixed(2) + "%" : "-"}</div></div>
        <div class="kpi-card"><div class="kpi-value">${sel ? sel.val_mae.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Seçili Deney Val MAE</div><div class="kpi-sub">${sel ? sel.experiment : ""}</div></div>
        <div class="kpi-card"><div class="kpi-value">${sel ? sel.val_rmse.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Seçili Deney Val RMSE</div><div class="kpi-sub">Val R²: ${sel ? sel.val_r2.toFixed(4) : "-"}</div></div>
    `;

    const labels = rows.map((r) => r.experiment);
    const barColors = rows.map((r) => (r.ec_mode === "with_ec" ? "#1f77b4" : "#ff7f0e"));

    [
        { id: "chart-ml-mae", key: "val_mae", yLabel: "Doğrulama MAE (%)" },
        { id: "chart-ml-rmse", key: "val_rmse", yLabel: "Doğrulama RMSE (%)" },
        { id: "chart-ml-r2", key: "val_r2", yLabel: "Doğrulama R² Skoru" },
    ].forEach((cfg) => {
        destroyChart(cfg.id);
        charts[cfg.id] = new Chart(document.getElementById(cfg.id), {
            type: "bar",
            data: {
                labels,
                datasets: [{ label: cfg.yLabel, data: rows.map((r) => r[cfg.key]), backgroundColor: barColors }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { ticks: { maxRotation: 30, minRotation: 20, font: { size: 10 } } },
                    y: { title: { display: true, text: cfg.yLabel } },
                },
            },
        });
    });
}

function renderLrDetailCharts(d) {
    const exp = d.selected_experiment;
    document.getElementById("ml-scatter-title").textContent = `Gerçek vs. Tahmin Toprak Nemi – ${exp}`;
    document.getElementById("ml-coef-title").textContent = `En Yüksek 15 Standartlaştırılmış Katsayı – ${exp}`;
    document.getElementById("ml-ts-title").textContent = `Gerçek vs. Tahmin Zaman Serisi – ${exp}`;

    destroyChart("chart-ml-scatter");
    const pts = d.scatter.y_true.map((yt, i) => ({ x: yt, y: d.scatter.y_pred[i] }));
    const minV = Math.min(...d.scatter.y_true, ...d.scatter.y_pred);
    const maxV = Math.max(...d.scatter.y_true, ...d.scatter.y_pred);
    charts["chart-ml-scatter"] = new Chart(document.getElementById("chart-ml-scatter"), {
        type: "scatter",
        data: {
            datasets: [
                { label: "Doğrulama Tahminleri", data: pts, backgroundColor: "rgba(43, 123, 186, 0.45)", pointRadius: 2.5 },
                { label: "1:1 İdeal Çizgi (y = x)", data: [{ x: minV, y: minV }, { x: maxV, y: maxV }], type: "line", borderColor: "#d62728", borderDash: [5, 5], pointRadius: 0, borderWidth: 1.5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "Gerçek Toprak Nemi (%)" } },
                y: { title: { display: true, text: "Tahmin Edilen Toprak Nemi (%)" } },
            },
        },
    });

    destroyChart("chart-ml-coef");
    const topC = d.coefficients.slice(0, 15).reverse();
    charts["chart-ml-coef"] = new Chart(document.getElementById("chart-ml-coef"), {
        type: "bar",
        data: {
            labels: topC.map((c) => c.feature_name),
            datasets: [{
                label: "Standartlaştırılmış Katsayı",
                data: topC.map((c) => c.coefficient),
                backgroundColor: topC.map((c) => (c.coefficient >= 0 ? "#2b7bba" : "#d62728")),
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { title: { display: true, text: "OLS Katsayısı" } } },
        },
    });

    destroyChart("chart-ml-timeseries");
    charts["chart-ml-timeseries"] = new Chart(document.getElementById("chart-ml-timeseries"), {
        type: "line",
        data: {
            labels: d.timeseries.ts,
            datasets: [
                { label: "Gerçek (target_sm_24h_point)", data: d.timeseries.y_true, borderColor: "#1f77b4", borderWidth: 1.6, pointRadius: 0 },
                { label: "Tahmin (Doğrusal Regresyon)", data: d.timeseries.y_pred, borderColor: "#d62728", borderWidth: 1.4, pointRadius: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Zaman Damgası" } },
                y: { title: { display: true, text: "Toprak Nemi (%)" } },
            },
        },
    });
}

/* ---------------- 3. Karar Ağacı Regresyonu Paneli (Faz 6.2) ---------------- */
async function loadDtDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-dt-table tbody");
    const url = selectedExperiment
        ? `/api/ml/decision-tree?experiment=${encodeURIComponent(selectedExperiment)}`
        : "/api/ml/decision-tree";
    try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz Karar Ağacı verisi");
        mlState.dtDashboardData = d;

        const expSel = document.getElementById("dt-select-experiment");
        if (expSel && expSel.options.length === 0) {
            d.experiments.forEach((e) => {
                const opt = document.createElement("option");
                opt.value = e.experiment;
                opt.textContent = `${e.experiment} (Val MAE=${e.val_mae.toFixed(2)}, R²=${e.val_r2.toFixed(2)})`;
                expSel.appendChild(opt);
            });
        }
        if (expSel) expSel.value = d.selected_experiment;

        renderDtFilteredView();
        renderDtDetailCharts(d);
    } catch (err) {
        if (tbody) {
            tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-warn">Karar Ağacı sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
        }
    }
}

function getFilteredDtExperiments() {
    const dsFilter = document.getElementById("dt-filter-dataset")?.value || "all";
    const ecFilter = document.getElementById("dt-filter-ec")?.value || "all";
    return (mlState.dtDashboardData?.experiments || []).filter((e) => {
        if (dsFilter !== "all" && e.dataset !== dsFilter) return false;
        if (ecFilter !== "all" && e.ec_mode !== ecFilter) return false;
        return true;
    });
}

function renderDtFilteredView() {
    const rows = getFilteredDtExperiments();
    const tbody = document.querySelector("#ml-dt-table tbody");
    if (rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" class="muted">Seçilen filtrelere uyan deney bulunamadı.</td></tr>';
    } else {
        tbody.innerHTML = rows
            .map(
                (r) => `
        <tr>
            <td><code>${r.experiment}</code></td>
            <td>${r.dataset}</td>
            <td>${r.ec_mode === "with_ec" ? "EC Dahil" : "EC Hariç"}</td>
            <td><code>depth=${r.best_max_depth}, split=${r.best_min_samples_split}, leaf=${r.best_min_samples_leaf}</code></td>
            <td>${r.train_mae.toFixed(4)}</td>
            <td>${r.train_r2.toFixed(4)}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td>${r.val_r2.toFixed(4)}</td>
        </tr>`
            )
            .join("");
    }

    const sel = mlState.dtDashboardData?.selected_summary;
    const combWithEc = mlState.dtDashboardData?.experiments.find((e) => e.experiment === "combined_all_zones_with_ec");
    document.getElementById("ml-dt-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-value">${rows.length}</div><div class="kpi-label">Filtrelenen Deney</div><div class="kpi-sub">Toplam 10 deneyden</div></div>
        <div class="kpi-card"><div class="kpi-value">${combWithEc ? combWithEc.val_r2.toFixed(4) : "-"}</div><div class="kpi-label">Birleşik (EC Dahil) Val R²</div><div class="kpi-sub">Val MAE: ${combWithEc ? combWithEc.val_mae.toFixed(4) + "%" : "-"}</div></div>
        <div class="kpi-card"><div class="kpi-value">${combWithEc ? combWithEc.val_rmse.toFixed(4) + "%" : "-"}</div><div class="kpi-label">Birleşik (EC Dahil) Val RMSE</div><div class="kpi-sub">En iyi depth: ${combWithEc ? combWithEc.best_max_depth : "-"}</div></div>
        <div class="kpi-card"><div class="kpi-value">${sel ? sel.val_mae.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Seçili Deney Val MAE</div><div class="kpi-sub">${sel ? sel.experiment : ""}</div></div>
    `;

    const labels = rows.map((r) => r.experiment);
    const barColors = rows.map((r) => (r.ec_mode === "with_ec" ? "#2ca02c" : "#ff7f0e"));

    [
        { id: "chart-dt-mae", key: "val_mae", yLabel: "Doğrulama MAE (%)" },
        { id: "chart-dt-rmse", key: "val_rmse", yLabel: "Doğrulama RMSE (%)" },
        { id: "chart-dt-r2", key: "val_r2", yLabel: "Doğrulama R² Skoru" },
    ].forEach((cfg) => {
        destroyChart(cfg.id);
        charts[cfg.id] = new Chart(document.getElementById(cfg.id), {
            type: "bar",
            data: {
                labels,
                datasets: [{ label: cfg.yLabel, data: rows.map((r) => r[cfg.key]), backgroundColor: barColors }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { ticks: { maxRotation: 30, minRotation: 20, font: { size: 10 } } },
                    y: { title: { display: true, text: cfg.yLabel } },
                },
            },
        });
    });

    // LR vs DT Comparison Chart & Table
    const compRows = (mlState.dtDashboardData?.lr_vs_dt_comparison || []).filter((c) => {
        const dsFilter = document.getElementById("dt-filter-dataset")?.value || "all";
        const ecFilter = document.getElementById("dt-filter-ec")?.value || "all";
        if (dsFilter !== "all" && c.dataset !== dsFilter) return false;
        if (ecFilter !== "all" && c.ec_mode !== ecFilter) return false;
        return true;
    });

    destroyChart("chart-dt-lr-comp");
    charts["chart-dt-lr-comp"] = new Chart(document.getElementById("chart-dt-lr-comp"), {
        type: "bar",
        data: {
            labels: compRows.map((c) => c.experiment),
            datasets: [
                { label: "Doğrusal Regresyon (Val RMSE)", data: compRows.map((c) => c.val_rmse_lr), backgroundColor: "#1f77b4" },
                { label: "Karar Ağacı (Val RMSE)", data: compRows.map((c) => c.val_rmse_dt), backgroundColor: "#2ca02c" },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxRotation: 30, minRotation: 20, font: { size: 10 } } },
                y: { title: { display: true, text: "Doğrulama RMSE (%)" } },
            },
        },
    });

    const compTbody = document.querySelector("#ml-dt-lr-table tbody");
    if (compTbody) {
        compTbody.innerHTML = compRows
            .map(
                (c) => `
        <tr>
            <td><code>${c.experiment}</code></td>
            <td>${c.val_mae_lr.toFixed(4)}</td>
            <td><strong>${c.val_mae_dt.toFixed(4)}</strong></td>
            <td>${c.mae_delta_dt_minus_lr >= 0 ? "+" : ""}${c.mae_delta_dt_minus_lr.toFixed(4)}</td>
            <td>${c.val_rmse_lr.toFixed(4)}</td>
            <td><strong>${c.val_rmse_dt.toFixed(4)}</strong></td>
            <td>${c.rmse_delta_dt_minus_lr >= 0 ? "+" : ""}${c.rmse_delta_dt_minus_lr.toFixed(4)}</td>
            <td>${c.val_r2_lr.toFixed(4)}</td>
            <td><strong>${c.val_r2_dt.toFixed(4)}</strong></td>
        </tr>`
            )
            .join("");
    }
}

function renderDtDetailCharts(d) {
    const exp = d.selected_experiment;
    document.getElementById("dt-imp-title").textContent = `En Önemli 12 Özellik – ${exp}`;
    document.getElementById("dt-tuning-title").textContent = `Hiperparametre Optimizasyonu (max_depth vs. RMSE) – ${exp}`;
    document.getElementById("dt-scatter-title").textContent = `Gerçek vs. Tahmin Toprak Nemi – ${exp}`;
    document.getElementById("dt-ts-title").textContent = `Gerçek vs. Tahmin Zaman Serisi – ${exp}`;

    // Feature Importance
    destroyChart("chart-dt-importance");
    const topImp = d.feature_importance.slice(0, 12).reverse();
    charts["chart-dt-importance"] = new Chart(document.getElementById("chart-dt-importance"), {
        type: "bar",
        data: {
            labels: topImp.map((f) => f.feature_name),
            datasets: [{
                label: "Özellik Önemi (%)",
                data: topImp.map((f) => f.importance_pct),
                backgroundColor: "#2ca02c",
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { title: { display: true, text: "Bölme Katkısı (%)" } } },
        },
    });

    // Hyperparameter Tuning Curve
    destroyChart("chart-dt-tuning");
    charts["chart-dt-tuning"] = new Chart(document.getElementById("chart-dt-tuning"), {
        type: "line",
        data: {
            labels: d.tuning_by_depth.depths,
            datasets: [
                { label: "Ortalama Eğitim RMSE", data: d.tuning_by_depth.train_rmse, borderColor: "#1f77b4", tension: 0.2, pointRadius: 4 },
                { label: "Ortalama Doğrulama RMSE", data: d.tuning_by_depth.val_rmse, borderColor: "#d62728", tension: 0.2, pointRadius: 4 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "max_depth" } },
                y: { title: { display: true, text: "RMSE (% Toprak Nemi)" } },
            },
        },
    });

    // Scatter
    destroyChart("chart-dt-scatter");
    const pts = d.scatter.y_true.map((yt, i) => ({ x: yt, y: d.scatter.y_pred[i] }));
    const minV = Math.min(...d.scatter.y_true, ...d.scatter.y_pred);
    const maxV = Math.max(...d.scatter.y_true, ...d.scatter.y_pred);
    charts["chart-dt-scatter"] = new Chart(document.getElementById("chart-dt-scatter"), {
        type: "scatter",
        data: {
            datasets: [
                { label: "Doğrulama Tahminleri", data: pts, backgroundColor: "rgba(44, 160, 44, 0.45)", pointRadius: 2.5 },
                { label: "1:1 İdeal Çizgi (y = x)", data: [{ x: minV, y: minV }, { x: maxV, y: maxV }], type: "line", borderColor: "#d62728", borderDash: [5, 5], pointRadius: 0, borderWidth: 1.5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "Gerçek Toprak Nemi (%)" } },
                y: { title: { display: true, text: "Tahmin Edilen Toprak Nemi (%)" } },
            },
        },
    });

    // Time Series
    destroyChart("chart-dt-timeseries");
    charts["chart-dt-timeseries"] = new Chart(document.getElementById("chart-dt-timeseries"), {
        type: "line",
        data: {
            labels: d.timeseries.ts,
            datasets: [
                { label: "Gerçek (target_sm_24h_point)", data: d.timeseries.y_true, borderColor: "#1f77b4", borderWidth: 1.6, pointRadius: 0 },
                { label: "Tahmin (Karar Ağacı)", data: d.timeseries.y_pred, borderColor: "#2ca02c", borderWidth: 1.4, pointRadius: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Zaman Damgası" } },
                y: { title: { display: true, text: "Toprak Nemi (%)" } },
            },
        },
    });
}

/* ---------------- 4. Rastgele Orman Regresyonu Paneli (Faz 6.3) ---------------- */
async function loadRfDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-rf-table tbody");
    const url = selectedExperiment
        ? `/api/ml/random-forest?experiment=${encodeURIComponent(selectedExperiment)}`
        : "/api/ml/random-forest";
    try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Geçersiz Rastgele Orman verisi");
        mlState.rfDashboardData = d;

        const expSel = document.getElementById("rf-select-experiment");
        if (expSel && expSel.options.length === 0) {
            d.experiments.forEach((e) => {
                const opt = document.createElement("option");
                opt.value = e.experiment;
                opt.textContent = `${e.experiment} (Val MAE=${e.val_mae.toFixed(2)}, R²=${e.val_r2.toFixed(2)})`;
                expSel.appendChild(opt);
            });
        }
        if (expSel) expSel.value = d.selected_experiment;

        renderRfFilteredView();
        renderRfDetailCharts(d);
    } catch (err) {
        if (tbody) {
            tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-warn">Rastgele Orman sonuçları yüklenemedi (${err.message}).</div></td></tr>`;
        }
    }
}

function getFilteredRfExperiments() {
    const dsFilter = document.getElementById("rf-filter-dataset")?.value || "all";
    const ecFilter = document.getElementById("rf-filter-ec")?.value || "all";
    return (mlState.rfDashboardData?.experiments || []).filter((e) => {
        if (dsFilter !== "all" && e.dataset !== dsFilter) return false;
        if (ecFilter !== "all" && e.ec_mode !== ecFilter) return false;
        return true;
    });
}

function renderRfFilteredView() {
    const rows = getFilteredRfExperiments();
    const tbody = document.querySelector("#ml-rf-table tbody");
    if (rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="9" class="muted">Seçilen filtrelere uyan deney bulunamadı.</td></tr>';
    } else {
        tbody.innerHTML = rows
            .map(
                (r) => `
        <tr>
            <td><code>${r.experiment}</code></td>
            <td>${r.dataset}</td>
            <td>${r.ec_mode === "with_ec" ? "EC Dahil" : "EC Hariç"}</td>
            <td><code>n=${r.best_n_estimators}, depth=${r.best_max_depth}, split=${r.best_min_samples_split}, leaf=${r.best_min_samples_leaf}, feat=${r.best_max_features}</code></td>
            <td>${r.train_mae.toFixed(4)}</td>
            <td>${r.train_r2.toFixed(4)}</td>
            <td><strong>${r.val_mae.toFixed(4)}</strong></td>
            <td>${r.val_rmse.toFixed(4)}</td>
            <td>${r.val_r2.toFixed(4)}</td>
        </tr>`
            )
            .join("");
    }

    const sel = mlState.rfDashboardData?.selected_summary;
    const combWithEc = mlState.rfDashboardData?.experiments.find((e) => e.experiment === "combined_all_zones_with_ec");
    document.getElementById("ml-rf-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-value">${rows.length}</div><div class="kpi-label">Filtrelenen Deney</div><div class="kpi-sub">Toplam 10 deneyden</div></div>
        <div class="kpi-card"><div class="kpi-value">${combWithEc ? combWithEc.val_r2.toFixed(4) : "-"}</div><div class="kpi-label">Birleşik (EC Dahil) Val R²</div><div class="kpi-sub">Val MAE: ${combWithEc ? combWithEc.val_mae.toFixed(4) + "%" : "-"}</div></div>
        <div class="kpi-card"><div class="kpi-value">${combWithEc ? combWithEc.val_rmse.toFixed(4) + "%" : "-"}</div><div class="kpi-label">Birleşik (EC Dahil) Val RMSE</div><div class="kpi-sub">n_estimators: ${combWithEc ? combWithEc.best_n_estimators : "-"}</div></div>
        <div class="kpi-card"><div class="kpi-value">${sel ? sel.val_mae.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Seçili Deney Val MAE</div><div class="kpi-sub">${sel ? sel.experiment : ""}</div></div>
    `;

    const labels = rows.map((r) => r.experiment);
    const barColors = rows.map((r) => (r.ec_mode === "with_ec" ? "#9467bd" : "#ff7f0e"));

    [
        { id: "chart-rf-mae", key: "val_mae", yLabel: "Doğrulama MAE (%)" },
        { id: "chart-rf-rmse", key: "val_rmse", yLabel: "Doğrulama RMSE (%)" },
        { id: "chart-rf-r2", key: "val_r2", yLabel: "Doğrulama R² Skoru" },
    ].forEach((cfg) => {
        destroyChart(cfg.id);
        charts[cfg.id] = new Chart(document.getElementById(cfg.id), {
            type: "bar",
            data: {
                labels,
                datasets: [{ label: cfg.yLabel, data: rows.map((r) => r[cfg.key]), backgroundColor: barColors }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    x: { ticks: { maxRotation: 30, minRotation: 20, font: { size: 10 } } },
                    y: { title: { display: true, text: cfg.yLabel } },
                },
            },
        });
    });

    // Three-Algorithm Comparison Chart & Table
    const compRows = (mlState.rfDashboardData?.three_models_comparison || []).filter((c) => {
        const dsFilter = document.getElementById("rf-filter-dataset")?.value || "all";
        const ecFilter = document.getElementById("rf-filter-ec")?.value || "all";
        if (dsFilter !== "all" && c.dataset !== dsFilter) return false;
        if (ecFilter !== "all" && c.ec_mode !== ecFilter) return false;
        return true;
    });

    destroyChart("chart-rf-3models");
    charts["chart-rf-3models"] = new Chart(document.getElementById("chart-rf-3models"), {
        type: "bar",
        data: {
            labels: compRows.map((c) => c.experiment),
            datasets: [
                { label: "Doğrusal Regresyon (6.1)", data: compRows.map((c) => c.val_rmse_lr), backgroundColor: "#1f77b4" },
                { label: "Karar Ağacı (6.2)", data: compRows.map((c) => c.val_rmse_dt), backgroundColor: "#2ca02c" },
                { label: "Rastgele Orman (6.3)", data: compRows.map((c) => c.val_rmse_rf), backgroundColor: "#9467bd" },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxRotation: 30, minRotation: 20, font: { size: 10 } } },
                y: { title: { display: true, text: "Doğrulama RMSE (%)" } },
            },
        },
    });

    const compTbody = document.querySelector("#ml-rf-3models-table tbody");
    if (compTbody) {
        compTbody.innerHTML = compRows
            .map(
                (c) => `
        <tr>
            <td><code>${c.experiment}</code></td>
            <td>${c.val_mae_lr.toFixed(4)}</td>
            <td>${c.val_mae_dt.toFixed(4)}</td>
            <td><strong>${c.val_mae_rf.toFixed(4)}</strong></td>
            <td>${c.val_rmse_lr.toFixed(4)}</td>
            <td>${c.val_rmse_dt.toFixed(4)}</td>
            <td><strong>${c.val_rmse_rf.toFixed(4)}</strong></td>
            <td>${c.val_r2_lr.toFixed(4)}</td>
            <td>${c.val_r2_dt.toFixed(4)}</td>
            <td><strong>${c.val_r2_rf.toFixed(4)}</strong></td>
        </tr>`
            )
            .join("");
    }
}

function renderRfDetailCharts(d) {
    const exp = d.selected_experiment;
    document.getElementById("rf-imp-title").textContent = `En Önemli 12 Özellik – ${exp}`;
    document.getElementById("rf-tuning-title").textContent = `Hiperparametre Optimizasyonu (max_depth vs. RMSE) – ${exp}`;
    document.getElementById("rf-scatter-title").textContent = `Gerçek vs. Tahmin Toprak Nemi – ${exp}`;
    document.getElementById("rf-ts-title").textContent = `Gerçek vs. Tahmin Zaman Serisi – ${exp}`;

    destroyChart("chart-rf-importance");
    const topImp = d.feature_importance.slice(0, 12).reverse();
    charts["chart-rf-importance"] = new Chart(document.getElementById("chart-rf-importance"), {
        type: "bar",
        data: {
            labels: topImp.map((f) => f.feature_name),
            datasets: [{
                label: "Özellik Önemi (%)",
                data: topImp.map((f) => f.importance_pct),
                backgroundColor: "#9467bd",
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { title: { display: true, text: "Bölme Katkısı (%)" } } },
        },
    });

    destroyChart("chart-rf-tuning");
    charts["chart-rf-tuning"] = new Chart(document.getElementById("chart-rf-tuning"), {
        type: "line",
        data: {
            labels: d.tuning_by_depth.depths,
            datasets: [
                { label: "Ortalama Eğitim RMSE", data: d.tuning_by_depth.train_rmse, borderColor: "#1f77b4", tension: 0.2, pointRadius: 4 },
                { label: "Ortalama Doğrulama RMSE", data: d.tuning_by_depth.val_rmse, borderColor: "#d62728", tension: 0.2, pointRadius: 4 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "max_depth" } },
                y: { title: { display: true, text: "RMSE (% Toprak Nemi)" } },
            },
        },
    });

    destroyChart("chart-rf-scatter");
    const pts = d.scatter.y_true.map((yt, i) => ({ x: yt, y: d.scatter.y_pred[i] }));
    const minV = Math.min(...d.scatter.y_true, ...d.scatter.y_pred);
    const maxV = Math.max(...d.scatter.y_true, ...d.scatter.y_pred);
    charts["chart-rf-scatter"] = new Chart(document.getElementById("chart-rf-scatter"), {
        type: "scatter",
        data: {
            datasets: [
                { label: "Doğrulama Tahminleri", data: pts, backgroundColor: "rgba(148, 103, 189, 0.45)", pointRadius: 2.5 },
                { label: "1:1 İdeal Çizgi (y = x)", data: [{ x: minV, y: minV }, { x: maxV, y: maxV }], type: "line", borderColor: "#d62728", borderDash: [5, 5], pointRadius: 0, borderWidth: 1.5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "Gerçek Toprak Nemi (%)" } },
                y: { title: { display: true, text: "Tahmin Edilen Toprak Nemi (%)" } },
            },
        },
    });

    destroyChart("chart-rf-timeseries");
    charts["chart-rf-timeseries"] = new Chart(document.getElementById("chart-rf-timeseries"), {
        type: "line",
        data: {
            labels: d.timeseries.ts,
            datasets: [
                { label: "Gerçek (target_sm_24h_point)", data: d.timeseries.y_true, borderColor: "#1f77b4", borderWidth: 1.6, pointRadius: 0 },
                { label: "Tahmin (Rastgele Orman)", data: d.timeseries.y_pred, borderColor: "#9467bd", borderWidth: 1.4, pointRadius: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Zaman Damgası" } },
                y: { title: { display: true, text: "Toprak Nemi (%)" } },
            },
        },
    });
}

/* ---------------- 5. Manuel Tahmin ---------------- */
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
    const ecMode = document.getElementById("pred-ec-mode").value;
    const histMode = document.getElementById("pred-history-mode").value;

    document.getElementById("pred-zone-id-group").classList.toggle("hidden", dataset !== "combined_all_zones");

    const ecWrap = document.querySelector('[data-field-name="ec"]');
    const ecInput = document.getElementById("input-ec");
    if (ecWrap && ecInput) {
        const showEc = ecMode === "with_ec";
        ecWrap.classList.toggle("hidden", !showEc);
        ecInput.required = showEc;
        if (!showEc) ecInput.value = "";
    }

    document.getElementById("pred-history-card").classList.toggle("hidden", histMode !== "full_history");
}

async function handleManualPredictSubmit(e) {
    e.preventDefault();
    const errBox = document.getElementById("pred-error-box");
    const resCard = document.getElementById("pred-result-card");
    errBox.classList.add("hidden");
    resCard.classList.add("hidden");

    const dataset = document.getElementById("pred-dataset").value;
    const ecMode = document.getElementById("pred-ec-mode").value;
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
            <div class="kpi-card"><div class="kpi-value">Bölge ${data.zone_id}</div><div class="kpi-label">Seçili Bölge</div><div class="kpi-sub">${data.dataset_label}</div></div>
            <div class="kpi-card"><div class="kpi-value">${data.ec_mode === "with_ec" ? "EC Dahil" : "EC Hariç"}</div><div class="kpi-label">Model ve EC Modu</div><div class="kpi-sub"><code>${data.experiment}</code></div></div>
            <div class="kpi-card"><div class="kpi-value" style="font-size:18px;">${data.prediction_timestamp}</div><div class="kpi-label">Tahmin Zamanı</div><div class="kpi-sub">Girdi zamanı (t)</div></div>
            <div class="kpi-card"><div class="kpi-value" style="font-size:18px;">${data.target_timestamp_24h}</div><div class="kpi-label">Hedef Zaman</div><div class="kpi-sub">24 saat sonrası (t + 24h)</div></div>
            <div class="kpi-card"><div class="kpi-value" style="font-size:18px;">${data.provided_historical_count} / ${data.provided_historical_count + data.imputed_historical_count}</div><div class="kpi-label">Girilen Geçmiş Özellik</div><div class="kpi-sub">${data.imputed_historical_count > 0 ? `${data.imputed_historical_count} özellik eğitim medyanı ile dolduruldu` : "Tüm geçmiş özellikler girildi"}</div></div>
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

    document.getElementById("ml-filter-dataset")?.addEventListener("change", renderLrFilteredView);
    document.getElementById("ml-filter-ec")?.addEventListener("change", renderLrFilteredView);
    document.getElementById("ml-select-experiment")?.addEventListener("change", (e) => {
        loadLrDashboard(e.target.value);
    });

    document.getElementById("dt-filter-dataset")?.addEventListener("change", renderDtFilteredView);
    document.getElementById("dt-filter-ec")?.addEventListener("change", renderDtFilteredView);
    document.getElementById("dt-select-experiment")?.addEventListener("change", (e) => {
        loadDtDashboard(e.target.value);
    });

    document.getElementById("rf-filter-dataset")?.addEventListener("change", renderRfFilteredView);
    document.getElementById("rf-filter-ec")?.addEventListener("change", renderRfFilteredView);
    document.getElementById("rf-select-experiment")?.addEventListener("change", (e) => {
        loadRfDashboard(e.target.value);
    });

    document.getElementById("pred-dataset")?.addEventListener("change", syncPredictionFormVisibility);
    document.getElementById("pred-ec-mode")?.addEventListener("change", syncPredictionFormVisibility);
    document.getElementById("pred-history-mode")?.addEventListener("change", syncPredictionFormVisibility);

    document.getElementById("manual-predict-form")?.addEventListener("submit", handleManualPredictSubmit);
    document.getElementById("btn-predict-clear")?.addEventListener("click", () => {
        document.getElementById("manual-predict-form").reset();
        document.getElementById("pred-error-box").classList.add("hidden");
        document.getElementById("pred-result-card").classList.add("hidden");
        syncPredictionFormVisibility();
    });
});
