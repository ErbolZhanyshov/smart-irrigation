/* Akıllı Sulama Sistemi – Phase 6.1 Linear Regression & Manual Prediction Client */
const ML_PAGE_TITLES = {
    overview: "Machine Learning Overview",
    "linear-regression": "Linear Regression Results Dashboard",
    predict: "Manual Prediction – 24h Soil Moisture",
};

const mlState = {
    overviewLoaded: false,
    dashboardData: null,
    schema: null,
};

function showMlPage(page = "overview") {
    const valid = ["overview", "linear-regression", "predict"];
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
    else if (target === "predict") loadManualPredictionSchema();
}

/* ---------------- 1. ML Overview ---------------- */
async function loadMlOverview() {
    if (mlState.overviewLoaded) return;
    const objEl = document.getElementById("ml-ov-objective");
    try {
        const res = await fetch("/api/ml/overview");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();

        objEl.innerHTML = `
        <div class="info-row"><strong>Project Objective</strong><span>${d.project_objective}</span></div>
        <div class="info-row"><strong>Primary Target</strong><span><code>${d.prediction_target.primary}</code> (${d.prediction_target.horizon})</span></div>
        <div class="info-row"><strong>Secondary Target (Future)</strong><span><code>${d.prediction_target.secondary_future}</code></span></div>
        <div class="info-row"><strong>What is Regression?</strong><span>${d.regression_explanation}</span></div>
        <div class="info-row"><strong>Linear Regression (OLS)</strong><span>${d.linear_regression_explanation}</span></div>
    `;

        document.getElementById("ml-ov-workflow").innerHTML = d.workflow
            .map(
                (w) => `
        <div class="ml-workflow-step">
            <span class="step-num">Step ${w.step}</span>
            <h4>${w.name}</h4>
            <p class="muted" style="font-size:13px; margin-top:4px;">${w.description}</p>
        </div>`
            )
            .join("");

        document.getElementById("ml-ov-test-notice").innerHTML =
            `<strong>Test Set Status:</strong> ${d.split_info.test_set_status} (${d.split_info.strategy})`;

        document.getElementById("ml-ov-kpis").innerHTML = `
        <div class="kpi-card"><div class="kpi-value">${d.experiments_count}</div><div class="kpi-label">Saved Experiments</div><div class="kpi-sub">5 datasets × 2 EC modes</div></div>
        <div class="kpi-card"><div class="kpi-value">${d.split_info.combined_train_rows.toLocaleString("en-US")}</div><div class="kpi-label">Combined Train Rows</div><div class="kpi-sub">Chronological 70%</div></div>
        <div class="kpi-card"><div class="kpi-value">${d.split_info.combined_val_rows.toLocaleString("en-US")}</div><div class="kpi-label">Combined Val Rows</div><div class="kpi-sub">After 24h embargo</div></div>
    `;

        document.getElementById("ml-ov-zones").innerHTML =
            d.active_zones
                .map((z) => `<div class="info-row"><strong>Zone ${z.zone}</strong><span>${z.crop}</span></div>`)
                .join("") +
            `<div class="info-row"><strong>Zone ${d.excluded_zone.zone} (Excluded)</strong><span>${d.excluded_zone.reason}</span></div>`;

        document.getElementById("ml-ov-metrics").innerHTML = d.metrics_guide
            .map((m) => `<div class="info-row"><strong>${m.metric} (${m.full_name})</strong><span>${m.description}</span></div>`)
            .join("");

        mlState.overviewLoaded = true;
    } catch (err) {
        objEl.innerHTML = `<div class="callout callout-warn">Unable to load ML overview data (${err.message}). Ensure the FastAPI server has been restarted with the latest Phase 6.1 routes.</div>`;
    }
}

/* ---------------- 2. Linear Regression Dashboard ---------------- */
async function loadLrDashboard(selectedExperiment = null) {
    const tbody = document.querySelector("#ml-lr-table tbody");
    const url = selectedExperiment
        ? `/api/ml/linear-regression?experiment=${encodeURIComponent(selectedExperiment)}`
        : "/api/ml/linear-regression";
    try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const d = await res.json();
        if (!Array.isArray(d.experiments)) throw new Error("Invalid experiment payload");
        mlState.dashboardData = d;

        // Populate experiment selector once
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
        tbody.innerHTML = `<tr><td colspan="9"><div class="callout callout-warn">Failed to load Linear Regression results (${err.message}). Ensure the FastAPI server is running the updated app.</div></td></tr>`;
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
        tbody.innerHTML = '<tr><td colspan="9" class="muted">No experiments match the selected filters.</td></tr>';
    } else {
        tbody.innerHTML = rows
            .map(
                (r) => `
        <tr>
            <td><code>${r.experiment}</code></td>
            <td>${r.train_rows.toLocaleString("en-US")}</td>
            <td>${r.val_rows.toLocaleString("en-US")}</td>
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
        <div class="kpi-card"><div class="kpi-value">${rows.length}</div><div class="kpi-label">Filtered Experiments</div><div class="kpi-sub">Out of 10 total</div></div>
        <div class="kpi-card"><div class="kpi-value">${combWithEc ? combWithEc.val_r2.toFixed(4) : "-"}</div><div class="kpi-label">Combined (With EC) Val R²</div><div class="kpi-sub">Val MAE: ${combWithEc ? combWithEc.val_mae.toFixed(2) + "%" : "-"}</div></div>
        <div class="kpi-card"><div class="kpi-value">${sel ? sel.val_mae.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Selected Plot Val MAE</div><div class="kpi-sub">${sel ? sel.experiment : ""}</div></div>
        <div class="kpi-card"><div class="kpi-value">${sel ? sel.val_rmse.toFixed(2) + "%" : "-"}</div><div class="kpi-label">Selected Plot Val RMSE</div><div class="kpi-sub">Val R²: ${sel ? sel.val_r2.toFixed(4) : "-"}</div></div>
    `;

    // Comparison Bar Charts: MAE, RMSE, R2
    const labels = rows.map((r) => r.experiment);
    const barColors = rows.map((r) => (r.ec_mode === "with_ec" ? "#1f77b4" : "#ff7f0e"));

    [
        { id: "chart-ml-mae", key: "val_mae", yLabel: "Validation MAE (%)" },
        { id: "chart-ml-rmse", key: "val_rmse", yLabel: "Validation RMSE (%)" },
        { id: "chart-ml-r2", key: "val_r2", yLabel: "Validation R² Score" },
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
    document.getElementById("ml-scatter-title").textContent = `Actual vs Predicted Soil Moisture – ${exp}`;
    document.getElementById("ml-coef-title").textContent = `Top 15 Standardized Coefficients – ${exp}`;
    document.getElementById("ml-ts-title").textContent = `Actual vs Predicted Time-Series – ${exp}`;

    // Scatter
    destroyChart("chart-ml-scatter");
    const pts = d.scatter.y_true.map((yt, i) => ({ x: yt, y: d.scatter.y_pred[i] }));
    const minV = Math.min(...d.scatter.y_true, ...d.scatter.y_pred);
    const maxV = Math.max(...d.scatter.y_true, ...d.scatter.y_pred);
    charts["chart-ml-scatter"] = new Chart(document.getElementById("chart-ml-scatter"), {
        type: "scatter",
        data: {
            datasets: [
                { label: "Validation Predictions", data: pts, backgroundColor: "rgba(43, 123, 186, 0.45)", pointRadius: 2.5 },
                { label: "1:1 Ideal (y = x)", data: [{ x: minV, y: minV }, { x: maxV, y: maxV }], type: "line", borderColor: "#d62728", borderDash: [5, 5], pointRadius: 0, borderWidth: 1.5 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: "Actual Soil Moisture (%)" } },
                y: { title: { display: true, text: "Predicted Soil Moisture (%)" } },
            },
        },
    });

    // Coefficients
    destroyChart("chart-ml-coef");
    const topC = d.coefficients.slice(0, 15).reverse();
    charts["chart-ml-coef"] = new Chart(document.getElementById("chart-ml-coef"), {
        type: "bar",
        data: {
            labels: topC.map((c) => c.feature_name),
            datasets: [{
                label: "Standardized Coefficient",
                data: topC.map((c) => c.coefficient),
                backgroundColor: topC.map((c) => (c.coefficient >= 0 ? "#2b7bba" : "#d62728")),
            }],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { title: { display: true, text: "OLS Coefficient" } } },
        },
    });

    // Time-Series
    destroyChart("chart-ml-timeseries");
    charts["chart-ml-timeseries"] = new Chart(document.getElementById("chart-ml-timeseries"), {
        type: "line",
        data: {
            labels: d.timeseries.ts,
            datasets: [
                { label: "Actual (target_sm_24h_point)", data: d.timeseries.y_true, borderColor: "#1f77b4", borderWidth: 1.6, pointRadius: 0 },
                { label: "Predicted (Linear Regression)", data: d.timeseries.y_pred, borderColor: "#d62728", borderWidth: 1.4, pointRadius: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { ticks: { maxTicksLimit: 10 }, title: { display: true, text: "Timestamp" } },
                y: { title: { display: true, text: "Soil Moisture (%)" } },
            },
        },
    });
}

/* ---------------- 3. Manual Prediction ---------------- */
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
                placeholder="Range: ${spec.min} to ${spec.max} ${spec.unit}"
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

    // Show target zone selector only for combined model
    document.getElementById("pred-zone-id-group").classList.toggle("hidden", dataset !== "combined_all_zones");

    // Show EC input only when ecMode === 'with_ec'
    const ecWrap = document.querySelector('[data-field-name="ec"]');
    const ecInput = document.getElementById("input-ec");
    if (ecWrap && ecInput) {
        const showEc = ecMode === "with_ec";
        ecWrap.classList.toggle("hidden", !showEc);
        ecInput.required = showEc;
        if (!showEc) ecInput.value = "";
    }

    // Show historical fields only when full_history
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
        errBox.textContent = "Please select a valid Current Date & Time.";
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
                errBox.textContent = `Missing required field: ${el.name}.`;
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
            errBox.textContent = data.detail || "Prediction request failed.";
            errBox.classList.remove("hidden");
            return;
        }

        document.getElementById("res-sm-value").textContent =
            `Predicted Soil Moisture: ${data.predicted_soil_moisture_raw.toFixed(2)}%`;
        document.getElementById("res-explanation").textContent = data.explanation;

        const warnBox = document.getElementById("res-range-warning");
        if (data.warnings && data.warnings.length > 0) {
            const extra = data.out_of_physical_range
                ? ` (Physical 0–100% bounded display: ${data.predicted_soil_moisture_bounded.toFixed(2)}%)`
                : "";
            warnBox.innerHTML = data.warnings.map((w) => `<div>${w}${extra}</div>`).join("");
            warnBox.classList.remove("hidden");
        } else {
            warnBox.classList.add("hidden");
        }

        document.getElementById("res-meta-grid").innerHTML = `
            <div class="kpi-card"><div class="kpi-value">Zone ${data.zone_id}</div><div class="kpi-label">Selected Zone</div><div class="kpi-sub">${data.dataset_label}</div></div>
            <div class="kpi-card"><div class="kpi-value">${data.ec_mode === "with_ec" ? "With EC" : "Without EC"}</div><div class="kpi-label">Model &amp; EC Mode</div><div class="kpi-sub"><code>${data.experiment}</code></div></div>
            <div class="kpi-card"><div class="kpi-value" style="font-size:18px;">${data.prediction_timestamp}</div><div class="kpi-label">Prediction Timestamp</div><div class="kpi-sub">Input time (t)</div></div>
            <div class="kpi-card"><div class="kpi-value" style="font-size:18px;">${data.target_timestamp_24h}</div><div class="kpi-label">Target Timestamp</div><div class="kpi-sub">24h horizon (t + 24h)</div></div>
            <div class="kpi-card"><div class="kpi-value" style="font-size:18px;">${data.provided_historical_count} / ${data.provided_historical_count + data.imputed_historical_count}</div><div class="kpi-label">Historical Features Provided</div><div class="kpi-sub">${data.imputed_historical_count > 0 ? `${data.imputed_historical_count} training-median imputed` : "All historical features provided"}</div></div>
        `;
        resCard.classList.remove("hidden");
    } catch (_err) {
        errBox.textContent = "Network error while requesting prediction.";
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
