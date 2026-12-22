/* Akıllı Sulama Sistemi – Anlık Toprak Durumu Tahmini (Faz 8): model sekmeleri, genel bakış, algoritma panelleri ve karşılaştırma.
   Simülatör, geçmiş analiz ve EDA Aşama 5 ayrı dosyalardadır (soil_state_simulator.js, soil_state_historical.js, soil_state_eda.js).
   eda.js'teki ortak `charts` / `destroyChart` / `showSection` kullanılır. */

const SS_ALGORITHMS = [
    { page: "linear-regression", key: "linear_regression", label: "Linear Regression" },
    { page: "decision-tree", key: "decision_tree", label: "Decision Tree" },
    { page: "random-forest", key: "random_forest", label: "Random Forest" },
    { page: "svr", key: "svr", label: "SVR" },
    { page: "xgboost", key: "xgboost", label: "XGBoost" },
    { page: "catboost", key: "catboost", label: "CatBoost" },
];
const SS_TARGETS = [
    { key: "soil_moisture", label: "Toprak Nemi (%)", short: "Toprak Nemi", unit: "%" },
    { key: "soil_temp_0_7cm", label: "Toprak Sıcaklığı 0-7 cm (°C)", short: "Sıcaklık 0-7 cm", unit: "°C" },
    { key: "soil_temp_7_18cm", label: "Toprak Sıcaklığı 7-18 cm (°C)", short: "Sıcaklık 7-18 cm", unit: "°C" },
    { key: "ec", label: "EC", short: "EC", unit: "" },
    { key: "ph", label: "pH", short: "pH", unit: "" },
];
const SS_EXPERIMENTS = [
    { key: "zone_1", label: "Bölge 1" },
    { key: "zone_2", label: "Bölge 2" },
    { key: "zone_4", label: "Bölge 4" },
    { key: "zone_5", label: "Bölge 5" },
    { key: "combined_all_zones", label: "Birleşik Model" },
];
const SS_SPLIT_LABELS = { train: "Eğitim", embargo: "Ambargo", val: "Doğrulama", test: "Test" };
const SS_COMMAND_STEPS = ["Veri hazırlama", "EDA (Aşama 5)", "Kıyaslama (tek model)", "Tam eğitim (devam ettirilebilir)", "Test değerlendirmesi (tek seferlik)"];
const SS_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"];
const SS_PAGES = ["ss-overview", ...SS_ALGORITHMS.map((a) => `ss-${a.page}`), "ss-comparison", "ss-predict"];

const ssState = {
    mlModel: "forecast",
    mlPage: "overview",
    overview: null,
    dashboards: {},
    details: {},
    detailSeq: {},
    comparison: null,
};

/* ---------------- Yardımcılar ---------------- */
function ssEsc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function ssNum(value, digits = 2) {
    if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) return "–";
    return Number(value).toLocaleString("tr-TR", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function ssSignedPercent(value, digits = 1) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "–";
    const n = Number(value);
    return `${n >= 0 ? "+" : "−"}${ssNum(Math.abs(n), digits)} %`;
}

function ssDate(iso) {
    return iso ? String(iso).slice(0, 10) : "–";
}

function ssAlgoLabel(key) {
    return (SS_ALGORITHMS.find((a) => a.key === key) || {}).label || key;
}

function ssTarget(key) {
    return SS_TARGETS.find((t) => t.key === key) || { key, label: key, short: key, unit: "" };
}

function ssExperimentLabel(key) {
    return (SS_EXPERIMENTS.find((e) => e.key === key) || {}).label || key;
}

async function ssFetchJson(url, options) {
    const response = await fetch(url, options);
    let body = null;
    try {
        body = await response.json();
    } catch (_err) {
        body = null;
    }
    if (!response.ok) {
        const detail = body && body.detail !== undefined ? body.detail : `HTTP ${response.status}`;
        const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
        error.status = response.status;
        throw error;
    }
    return body;
}

function ssMissingHtml(payload, steps = SS_COMMAND_STEPS) {
    const commands = payload.commands || [];
    const labelled = commands.length === steps.length;
    const list = commands
        .map((cmd, i) => `<li>${labelled ? `<span class="ss-cmd-step">${ssEsc(steps[i])}</span>` : ""}<code>${ssEsc(cmd)}</code></li>`)
        .join("");
    const message = String(payload.message || "").replace(/`/g, "");
    return `<div class="callout ss-missing"><strong>Bu bölümün çıktıları henüz üretilmedi.</strong> ${ssEsc(message)}${list ? `<ol class="ss-cmd-list">${list}</ol>` : ""}</div>`;
}

function ssErrorHtml(error) {
    return `<div class="callout ss-missing"><strong>İstek tamamlanamadı.</strong> ${ssEsc(error && error.message ? error.message : error)}</div>`;
}

/* Hücreler metin ya da {html, cls} olabilir; satırlar {cells, attrs}. */
function ssTableHtml(headers, rows) {
    const head = headers.map((h) => `<th>${h}</th>`).join("");
    const body = rows
        .map((row) => {
            const cells = row.cells
                .map((cell) => (cell !== null && typeof cell === "object" ? `<td class="${cell.cls || ""}">${cell.html}</td>` : `<td>${cell}</td>`))
                .join("");
            return `<tr ${row.attrs || ""}>${cells}</tr>`;
        })
        .join("");
    return `<table class="data-table"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function ssKpi(label, value, sub, tone = "") {
    return `<div class="kpi-card ${tone ? `kpi-${tone}` : ""}"><div class="kpi-value">${value}</div><div class="kpi-label">${ssEsc(label)}</div><div class="kpi-sub">${sub}</div></div>`;
}

function ssChips(items, cls) {
    return `<div class="ss-chip-row">${items.map((f) => `<span class="ss-chip ${cls}" title="${ssEsc(f.key)}">${ssEsc(f.label)}</span>`).join("")}</div>`;
}

function ssSplitBadge(split) {
    return `<span class="ss-badge ss-badge-${ssEsc(split)}">${ssEsc(SS_SPLIT_LABELS[split] || split)}</span>`;
}

function ssBeatsBadge(beats) {
    return beats
        ? `<span class="ss-badge ss-badge-good">Tabanı geçiyor</span>`
        : `<span class="ss-badge ss-badge-bad">Tabanı geçemiyor</span>`;
}

function ssChart(id, config) {
    const canvas = document.getElementById(id);
    if (!canvas || typeof Chart === "undefined") return null;
    if (typeof destroyChart === "function") destroyChart(id);
    const chart = new Chart(canvas, config);
    if (typeof charts === "object") charts[id] = chart;
    return chart;
}

/* ---------------- Model sekmeleri ve sayfa yönlendirme ---------------- */
function isSoilStatePage(page) {
    return typeof page === "string" && page.startsWith("ss-");
}

/* Model değiştirilirken aynı türdeki sayfa korunur (algoritma, karşılaştırma, simülatör). */
function ssCounterpartPage(page, toModel) {
    if (toModel === "soil-state") {
        const plain = isSoilStatePage(page) ? page.slice(3) : page;
        return SS_PAGES.includes(`ss-${plain}`) ? `ss-${plain}` : "ss-overview";
    }
    const plain = isSoilStatePage(page) ? page.slice(3) : page;
    return plain || "overview";
}

function ssSyncModelSwitcher(model, page) {
    ssState.mlModel = model;
    ssState.mlPage = page;
    const soil = model === "soil-state";
    document.querySelectorAll("[data-ml-model]").forEach((btn) => btn.classList.toggle("active", btn.dataset.mlModel === model));
    document.getElementById("ss-tabbar")?.classList.toggle("hidden", !soil);
    document.querySelector("#section-ml > .eda-header")?.classList.toggle("hidden", soil);
    document.querySelectorAll("#sidebar-ml-subnav .ml-subnav-item").forEach((btn) => {
        btn.classList.toggle("hidden", isSoilStatePage(btn.dataset.mlPage) !== soil);
    });
    document.querySelectorAll(".ml-tab, .ml-subnav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.mlPage === page));
}

function showSoilStatePage(page = "ss-overview") {
    const target = SS_PAGES.includes(page) ? page : "ss-overview";
    document.querySelectorAll(".ml-panel").forEach((el) => el.classList.add("hidden"));
    document.getElementById(`ml-panel-${target}`)?.classList.remove("hidden");
    ssSyncModelSwitcher("soil-state", target);

    if (target === "ss-overview") ssLoadOverview();
    else if (target === "ss-comparison") ssLoadComparison();
    else if (target === "ss-predict") {
        if (typeof ssInitSimulator === "function") ssInitSimulator();
    } else ssLoadAlgorithm(target.slice(3).replace(/-/g, "_"));
}

/* ---------------- Genel bakış ---------------- */
async function ssLoadOverview() {
    try {
        const d = await ssFetchJson("/api/soil-state/overview");
        ssState.overview = d;
        ssRenderOverview(d);
    } catch (error) {
        document.getElementById("ss-ov-status").innerHTML = ssErrorHtml(error);
    }
}

function ssRenderOverview(d) {
    const model = d.model || {};
    const coverage = d.coverage || { trained: 0, total: 150, tested: 0 };
    const inputs = model.inputs || [];
    const targets = (model.targets || SS_TARGETS).map((t) => ({ key: t.key, label: t.label }));

    document.getElementById("ss-ov-status").innerHTML = d.available
        ? `<div class="callout callout-success"><strong>${coverage.trained} / ${coverage.total}</strong> model eğitildi; ${coverage.tested} modelin tek seferlik test değerlendirmesi yapıldı.</div>`
        : ssMissingHtml(d);

    document.getElementById("ss-ov-kpis").innerHTML = [
        ssKpi("Eğitilen model", `${coverage.trained} / ${coverage.total}`, "algoritma × deney × hedef", coverage.trained ? "green" : "orange"),
        ssKpi("Test edilen model", `${coverage.tested} / ${coverage.total}`, "her model için tek seferlik", coverage.tested ? "blue" : "purple"),
        ssKpi("Aday girdi", `${inputs.filter((i) => i.kind !== "bölge").length}`, "4 anlık + geçmiş özellikleri", "blue"),
        ssKpi("Çıktı", `${targets.length}`, targets.map((t) => ssEsc(ssTarget(t.key).short)).join(", "), "purple"),
    ].join("");

    document.getElementById("ss-ov-desc").textContent = model.description || "";
    const byKind = (kind) => inputs.filter((i) => i.kind === kind);
    document.getElementById("ss-ov-inputs").innerHTML = [
        ["Anlık girdiler", byKind("anlık")],
        ["Geçmiş özellikleri (yalnızca bu dört değişkenden türetilir)", byKind("geçmiş")],
        ["Bölge (yalnızca birleşik deneyde)", byKind("bölge")],
    ]
        .filter(([, items]) => items.length)
        .map(([title, items]) => `<div class="ss-note"><strong>${ssEsc(title)}</strong></div>${ssChips(items, "ss-chip-selected")}`)
        .join("");
    document.getElementById("ss-ov-targets").innerHTML =
        ssChips(targets, "ss-chip-selected") +
        `<p class="ss-note">Özellik seçimi her algoritma, deney ve çıktı için ayrı yapılır; seçilen girdiler algoritma panellerinde gösterilir.</p>`;
    document.getElementById("ss-ov-protocol").innerHTML = (model.protocol || []).map((line) => `<li>${ssEsc(line)}</li>`).join("");

    const best = d.best || [];
    document.getElementById("ss-ov-best").innerHTML = best.length
        ? ssTableHtml(
              ["Hedef", "Deney", "En iyi algoritma", "Doğrulama MAE", "Taban MAE", "Tabana göre", "Özellik", "Test MAE"],
              best.map((r) => ({
                  cells: [
                      ssEsc(ssTarget(r.target).short),
                      ssEsc(ssExperimentLabel(r.experiment)),
                      ssEsc(r.algorithm_label),
                      ssNum(r.reduced_val_mae, 3),
                      ssNum(r.baseline_val_mae, 3),
                      `${ssBeatsBadge(r.reduced_val_mae < r.baseline_val_mae)} <small>${ssSignedPercent(r.improvement_vs_baseline_pct)}</small>`,
                      `${r.n_features_selected} / ${r.n_features_full}`,
                      ssNum(r.test_mae, 3),
                  ],
              }))
          )
        : `<p class="ss-note">Henüz eğitilmiş model yok.</p>`;

    const splits = d.splits || [];
    document.getElementById("ss-ov-splits").innerHTML = splits.length
        ? ssTableHtml(
              ["Deney", "Hedef", "Durum", "Eğitim", "Doğrulama", "Test", "Eğitim dönemi", "Doğrulama bitişi", "Test dönemi"],
              splits.map((s) => ({
                  cells: [
                      ssEsc(ssExperimentLabel(s.dataset)),
                      ssEsc(s.target_label),
                      s.status === "ok" ? "uygun" : `<span class="ss-badge ss-badge-bad">${ssEsc(s.status)}</span>`,
                      s.train_rows,
                      s.val_rows,
                      s.test_rows,
                      `${ssDate(s.train_start)} → ${ssDate(s.train_end)}`,
                      ssDate(s.val_end),
                      `${ssDate(s.test_start)} → ${ssDate(s.test_end)}`,
                  ],
              }))
          )
        : `<p class="ss-note">Veri henüz hazırlanmadı (python -m src.data.prepare_soil_state_data).</p>`;
}

/* ---------------- Algoritma panelleri ---------------- */
function ssPanel(key) {
    return document.getElementById(`ml-panel-ss-${String(key).replace(/_/g, "-")}`);
}

function ssRowOrder(a, b) {
    const experiments = SS_EXPERIMENTS.findIndex((e) => e.key === a.experiment) - SS_EXPERIMENTS.findIndex((e) => e.key === b.experiment);
    if (experiments !== 0) return experiments;
    return SS_TARGETS.findIndex((t) => t.key === a.target) - SS_TARGETS.findIndex((t) => t.key === b.target);
}

function ssRowsOf(key) {
    return ((ssState.dashboards[key] || {}).rows || []).slice().sort(ssRowOrder);
}

async function ssLoadAlgorithm(key) {
    const panel = ssPanel(key);
    if (!panel) return;
    try {
        const d = await ssFetchJson(`/api/soil-state/algorithms/${encodeURIComponent(key)}`);
        ssState.dashboards[key] = d;
        ssRenderAlgorithm(key, d);
    } catch (error) {
        panel.querySelector("[data-ss-status]").innerHTML = ssErrorHtml(error);
    }
}

function ssRenderAlgorithm(key, d) {
    const panel = ssPanel(key);
    const status = panel.querySelector("[data-ss-status]");
    const body = panel.querySelector("[data-ss-body]");
    const pill = panel.querySelector("[data-ss-coverage]");
    if (!d.available) {
        status.innerHTML = ssMissingHtml(d);
        body.classList.add("hidden");
        pill.textContent = "Eğitilmiş model yok";
        return;
    }
    status.innerHTML = "";
    body.classList.remove("hidden");
    pill.textContent = `${d.coverage.trained} / ${d.coverage.total} model • ${d.coverage.tested} test`;

    const rows = ssRowsOf(key);
    panel.querySelector("[data-ss-summary]").innerHTML = ssTableHtml(
        ["Deney", "Hedef", "Özellik (seçilen / tüm)", "Tam MAE", "Azaltılmış MAE", "Oran", "Taban MAE", "Tabana göre", "Test MAE"],
        rows.map((r) => ({
            attrs: `class="ss-row-clickable" data-exp="${ssEsc(r.experiment)}" data-target="${ssEsc(r.target)}"`,
            cells: [
                ssEsc(ssExperimentLabel(r.experiment)),
                ssEsc(ssTarget(r.target).short),
                `${r.n_features_selected} / ${r.n_features_full}`,
                ssNum(r.full_val_mae, 3),
                ssNum(r.reduced_val_mae, 3),
                ssNum(r.mae_ratio, 4),
                ssNum(r.baseline_val_mae, 3),
                `${ssBeatsBadge(r.reduced_val_mae < r.baseline_val_mae)} <small>${ssSignedPercent(r.improvement_vs_baseline_pct)}</small>`,
                ssNum(r.test_mae, 3),
            ],
        }))
    );
    ssFillExperimentSelect(panel, rows);
    ssLoadDetail(key);
}

function ssFillExperimentSelect(panel, rows) {
    const select = panel.querySelector("[data-ss-experiment]");
    const previous = select.value;
    const experiments = SS_EXPERIMENTS.filter((e) => rows.some((r) => r.experiment === e.key));
    select.innerHTML = experiments.map((e) => `<option value="${e.key}">${ssEsc(e.label)}</option>`).join("");
    select.value = experiments.some((e) => e.key === previous) ? previous : experiments[0].key;
    ssFillTargetSelect(panel, rows);
}

function ssFillTargetSelect(panel, rows) {
    const experiment = panel.querySelector("[data-ss-experiment]").value;
    const select = panel.querySelector("[data-ss-target]");
    const previous = select.value;
    const targets = SS_TARGETS.filter((t) => rows.some((r) => r.experiment === experiment && r.target === t.key));
    select.innerHTML = targets.map((t) => `<option value="${t.key}">${ssEsc(t.label)}</option>`).join("");
    select.value = targets.some((t) => t.key === previous) ? previous : targets[0].key;
}

function ssHighlightRow(panel) {
    const experiment = panel.querySelector("[data-ss-experiment]").value;
    const target = panel.querySelector("[data-ss-target]").value;
    panel.querySelectorAll("[data-ss-summary] tr").forEach((row) => {
        row.classList.toggle("ss-row-active", row.dataset.exp === experiment && row.dataset.target === target);
    });
}

async function ssLoadDetail(key) {
    const panel = ssPanel(key);
    const experiment = panel.querySelector("[data-ss-experiment]").value;
    const target = panel.querySelector("[data-ss-target]").value;
    if (!experiment || !target) return;
    const seq = (ssState.detailSeq[key] = (ssState.detailSeq[key] || 0) + 1);
    const status = panel.querySelector("[data-ss-detail-status]");
    status.innerHTML = `<p class="ss-note">Model ayrıntıları yükleniyor…</p>`;
    ssHighlightRow(panel);
    try {
        const d = await ssFetchJson(
            `/api/soil-state/detail?algorithm=${encodeURIComponent(key)}&experiment=${encodeURIComponent(experiment)}&target=${encodeURIComponent(target)}`
        );
        if (seq !== ssState.detailSeq[key]) return;
        status.innerHTML = "";
        ssState.details[key] = d;
        ssRenderDetail(key, d);
    } catch (error) {
        if (seq !== ssState.detailSeq[key]) return;
        status.innerHTML = ssErrorHtml(error);
        panel.querySelector("[data-ss-detail]").classList.add("hidden");
    }
}

function ssRenderDetail(key, d) {
    const panel = ssPanel(key);
    const holder = panel.querySelector("[data-ss-detail]");
    if (!d.available) {
        holder.classList.add("hidden");
        panel.querySelector("[data-ss-detail-status]").innerHTML = ssMissingHtml(d);
        return;
    }
    holder.classList.remove("hidden");
    const m = d.metrics;
    const unit = d.target.unit ? ` ${d.target.unit}` : "";
    const fullMae = m.full.val.mae;
    const reducedMae = m.reduced.val.mae;
    const baselineMae = m.baseline.val.mae;
    const beats = reducedMae < baselineMae;
    const gain = baselineMae > 0 ? (100 * (baselineMae - reducedMae)) / baselineMae : null;

    panel.querySelector("[data-ss-kpis]").innerHTML = [
        ssKpi("Doğrulama MAE (azaltılmış)", `${ssNum(reducedMae, 3)}${ssEsc(unit)}`, `tam küme ${ssNum(fullMae, 3)} • oran ${ssNum(m.val_mae_ratio_reduced_to_full, 4)}`, "green"),
        ssKpi("Taban MAE (bölge eğitim ort.)", ssNum(baselineMae, 3), beats ? `tabana göre ${ssSignedPercent(gain)}` : "model tabanı geçemiyor", beats ? "blue" : "red"),
        ssKpi("Doğrulama R²", ssNum(m.reduced.val.r2, 3), `RMSE ${ssNum(m.reduced.val.rmse, 3)}`, "purple"),
        ssKpi("Seçilen özellik", `${m.features.n_selected} / ${m.features.n_full}`, `${m.features.removed.length} özellik çıkarıldı`, "orange"),
        m.test
            ? ssKpi("Test MAE (tek seferlik)", ssNum(m.test.mae, 3), `taban ${ssNum(m.test.baseline_mae, 3)} • R² ${ssNum(m.test.r2, 3)}`, "blue")
            : ssKpi("Test", "—", "henüz değerlendirilmedi (evaluate_test)", "purple"),
    ].join("");

    const limit = m.tolerance_ratio * fullMae;
    panel.querySelector("[data-ss-features]").innerHTML =
        `<div class="ss-note"><strong>Seçilen özellikler (${d.selected_features.length})</strong> — doğrulama MAE ${ssNum(reducedMae, 4)}, sınır ${ssNum(limit, 4)} (${ssNum(m.tolerance_ratio, 2)} × tam küme)</div>` +
        ssChips(d.selected_features, "ss-chip-selected") +
        (d.removed_features.length
            ? `<div class="ss-note"><strong>Çıkarılan özellikler (${d.removed_features.length})</strong> — MAE'yi sınırın ötesine taşımadan çıkarılabildiler</div>${ssChips(d.removed_features, "ss-chip-removed")}`
            : `<div class="ss-note">Hiçbir özellik çıkarılamadı: ilk çıkarma sınırı aştı.</div>`);

    ssRenderImportanceChart(key, d);
    ssRenderEliminationChart(key, d);
    ssFillZoneSelect(panel, d);
    ssRenderSeriesChart(key);
    ssRenderScatterChart(key, d);

    panel.querySelector("[data-ss-hyper]").textContent = `Seçilen (azaltılmış) model hiperparametreleri: ${JSON.stringify(m.hyperparameters.reduced)}`;
    panel.querySelector("[data-ss-tuning]").innerHTML = ssTableHtml(
        ["#", "Hiperparametreler", "Doğrulama MAE", "Doğrulama RMSE", "Doğrulama R²", "Eğitim MAE", "Süre (sn)"],
        (d.tuning || []).map((r, i) => ({
            cells: [i + 1, `<code>${ssEsc(r.params)}</code>`, ssNum(r.val_mae, 3), ssNum(r.val_rmse, 3), ssNum(r.val_r2, 3), ssNum(r.train_mae, 3), ssNum(r.fit_seconds, 2)],
        }))
    );
}

function ssRenderImportanceChart(key, d) {
    const rows = d.importances;
    ssChart(`ss-imp-${key}`, {
        type: "bar",
        data: {
            labels: rows.map((r) => r.label),
            datasets: [
                {
                    label: "Doğrulama MAE artışı",
                    data: rows.map((r) => r.importance_mean),
                    backgroundColor: rows.map((r) => (r.selected ? "#1e6f4c" : "#b8c4bd")),
                },
            ],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { x: { title: { display: true, text: "Karıştırma sonrası doğrulama MAE artışı" } } },
        },
    });
}

function ssRenderEliminationChart(key, d) {
    const log = d.elimination || [];
    const full = d.metrics.full.val.mae;
    const limit = full * d.metrics.tolerance_ratio;
    const nFull = d.metrics.features.n_full;
    const xs = log.map((r) => r.n_features_after).concat([nFull]);
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    ssChart(`ss-elim-${key}`, {
        type: "scatter",
        data: {
            datasets: [
                {
                    label: "Çıkarma sonrası doğrulama MAE",
                    data: log.map((r) => ({ x: r.n_features_after, y: r.val_mae, row: r })),
                    showLine: true,
                    borderColor: "#1e6f4c",
                    pointRadius: 5,
                    pointBackgroundColor: log.map((r) => (r.accepted ? "#1e6f4c" : "#dc2626")),
                    tension: 0,
                },
                {
                    label: `Sınır (${ssNum(d.metrics.tolerance_ratio, 2)} × tam küme)`,
                    data: [{ x: xMin, y: limit }, { x: xMax, y: limit }],
                    showLine: true,
                    borderColor: "#d97706",
                    borderDash: [6, 4],
                    pointRadius: 0,
                },
                { label: "Tam küme", data: [{ x: nFull, y: full }], pointStyle: "rectRot", pointRadius: 8, backgroundColor: "#1d4ed8", borderColor: "#1d4ed8" },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { reverse: true, title: { display: true, text: "Kalan özellik sayısı" }, ticks: { stepSize: 1 } },
                y: { title: { display: true, text: "Doğrulama MAE" } },
            },
            plugins: {
                tooltip: {
                    callbacks: {
                        label: (ctx) => {
                            const row = ctx.raw && ctx.raw.row;
                            return row
                                ? `${row.label} çıkarıldı → MAE ${ssNum(row.val_mae, 3)} (${row.accepted ? "kabul edildi" : "reddedildi"})`
                                : `${ctx.dataset.label}: ${ssNum(ctx.parsed.y, 3)}`;
                        },
                    },
                },
            },
        },
    });
}

function ssFillZoneSelect(panel, d) {
    const select = panel.querySelector("[data-ss-zone]");
    const zones = Object.keys(d.series);
    const previous = select.value;
    select.innerHTML = zones.map((z) => `<option value="${z}">Bölge ${z}</option>`).join("");
    select.value = zones.includes(previous) ? previous : zones[0];
    panel.querySelector("[data-ss-zone-group]").classList.toggle("hidden", zones.length < 2);
}

function ssRenderSeriesChart(key) {
    const panel = ssPanel(key);
    const d = ssState.details[key];
    if (!d) return;
    const series = d.series[panel.querySelector("[data-ss-zone]").value];
    if (!series) return;
    const unit = d.target.unit ? ` (${d.target.unit})` : "";
    ssChart(`ss-series-${key}`, {
        type: "line",
        data: {
            labels: series.ts,
            datasets: [
                { label: "Gözlenen", data: series.actual, borderColor: "#0f2234", borderWidth: 1.4, pointRadius: 0, tension: 0 },
                { label: "Tahmin (azaltılmış model)", data: series.estimated, borderColor: "#e7298a", borderWidth: 1.4, pointRadius: 0, tension: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: "index", intersect: false },
            scales: {
                x: { ticks: { maxTicksLimit: 8, autoSkip: true } },
                y: { title: { display: true, text: `${d.target.short_label}${unit}` } },
            },
        },
    });
}

function ssRenderScatterChart(key, d) {
    const points = d.scatter.actual.map((actual, i) => ({ x: actual, y: d.scatter.estimated[i] }));
    const values = d.scatter.actual.concat(d.scatter.estimated).filter((v) => v !== null);
    const low = Math.min(...values);
    const high = Math.max(...values);
    ssChart(`ss-scatter-${key}`, {
        type: "scatter",
        data: {
            datasets: [
                { label: "Doğrulama satırları", data: points, backgroundColor: "rgba(30,111,76,0.45)", pointRadius: 2.5 },
                { label: "İdeal (y = x)", data: [{ x: low, y: low }, { x: high, y: high }], showLine: true, borderColor: "#dc2626", borderDash: [5, 4], pointRadius: 0 },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { x: { title: { display: true, text: "Gözlenen" } }, y: { title: { display: true, text: "Tahmin" } } },
        },
    });
}

/* ---------------- Karşılaştırma ---------------- */
async function ssLoadComparison() {
    try {
        const d = await ssFetchJson("/api/soil-state/comparison");
        ssState.comparison = d;
        ssRenderComparison(d);
    } catch (error) {
        document.getElementById("ss-cmp-status").innerHTML = ssErrorHtml(error);
    }
}

function ssRenderComparison(d) {
    const status = document.getElementById("ss-cmp-status");
    const body = document.getElementById("ss-cmp-body");
    if (!d.available) {
        status.innerHTML = ssMissingHtml(d);
        body.classList.add("hidden");
        return;
    }
    status.innerHTML = "";
    body.classList.remove("hidden");
    const coverage = d.coverage;
    const beating = d.rows.filter((r) => r.reduced_val_mae < r.baseline_val_mae).length;
    document.getElementById("ss-cmp-kpis").innerHTML = [
        ssKpi("Eğitilen model", `${coverage.trained} / ${coverage.total}`, "algoritma × deney × hedef", "green"),
        ssKpi("Tabanı geçen model", `${beating} / ${d.rows.length}`, "bölge eğitim ortalamasına göre (doğrulama MAE)", beating === d.rows.length ? "blue" : "orange"),
        ssKpi("Ortalama özellik azaltma", ssSignedPercent(-100 * (1 - d.rows.reduce((a, r) => a + r.n_features_selected, 0) / d.rows.reduce((a, r) => a + r.n_features_full, 0)), 0), "tam kümeye göre", "purple"),
        ssKpi("Test edilen model", `${coverage.tested} / ${coverage.total}`, "tek seferlik test", coverage.tested ? "blue" : "purple"),
    ].join("");

    const select = document.getElementById("ss-cmp-target");
    const previous = select.value;
    select.innerHTML = (d.targets || SS_TARGETS).map((t) => `<option value="${t.key}">${ssEsc(t.label)}</option>`).join("");
    select.value = (d.targets || SS_TARGETS).some((t) => t.key === previous) ? previous : (d.targets || SS_TARGETS)[0].key;
    ssRenderComparisonTarget();
    ssRenderReductionTable(d);
    ssRenderTestTable(d);
}

function ssRenderComparisonTarget() {
    const d = ssState.comparison;
    if (!d || !d.available) return;
    const target = document.getElementById("ss-cmp-target").value;
    const lookup = (algorithm, experiment) => d.rows.find((r) => r.algorithm === algorithm && r.experiment === experiment && r.target === target);
    const experiments = SS_EXPERIMENTS.filter((e) => d.rows.some((r) => r.experiment === e.key && r.target === target));
    const baseline = (experiment) => {
        const row = d.rows.find((r) => r.experiment === experiment && r.target === target);
        return row ? row.baseline_val_mae : null;
    };

    document.getElementById("ss-cmp-table").innerHTML = experiments.length
        ? ssTableHtml(
              ["Deney", ...SS_ALGORITHMS.map((a) => ssEsc(a.label)), "Taban MAE"],
              experiments.map((e) => {
                  const cells = SS_ALGORITHMS.map((a) => lookup(a.key, e.key));
                  const best = Math.min(...cells.filter(Boolean).map((c) => c.reduced_val_mae));
                  return {
                      cells: [
                          `<strong>${ssEsc(e.label)}</strong>`,
                          ...cells.map((c) =>
                              c
                                  ? {
                                        html: `${ssNum(c.reduced_val_mae, 3)} <small>(${c.n_features_selected}/${c.n_features_full})</small>`,
                                        cls: `${c.reduced_val_mae === best ? "ss-cell-best" : ""} ${c.reduced_val_mae >= c.baseline_val_mae ? "ss-cell-bad" : ""}`,
                                    }
                                  : "–"
                          ),
                          ssNum(baseline(e.key), 3),
                      ],
                  };
              })
          )
        : `<p class="ss-note">Bu çıktı için henüz eğitilmiş model yok.</p>`;

    ssChart("ss-cmp-chart", {
        type: "bar",
        data: {
            labels: experiments.map((e) => e.label),
            datasets: [
                ...SS_ALGORITHMS.map((a, i) => ({
                    label: a.label,
                    data: experiments.map((e) => {
                        const row = lookup(a.key, e.key);
                        return row ? row.reduced_val_mae : null;
                    }),
                    backgroundColor: SS_COLORS[i],
                })),
                {
                    type: "line",
                    label: "Taban (bölge eğitim ort.)",
                    data: experiments.map((e) => baseline(e.key)),
                    showLine: false,
                    pointStyle: "line",
                    pointRadius: 16,
                    borderWidth: 3,
                    borderColor: "#111827",
                    backgroundColor: "#111827",
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, title: { display: true, text: "Doğrulama MAE" } } },
        },
    });

    const summary = (d.feature_summary || []).find((f) => f.key === target);
    document.getElementById("ss-cmp-feat-note").textContent = summary
        ? `${summary.models} model üzerinden; modeller ortalama ${ssNum(summary.mean_selected, 1)} / ${ssNum(summary.mean_full, 1)} özellik kullanıyor.`
        : "Bu çıktı için henüz model yok.";
    document.getElementById("ss-cmp-features").innerHTML = summary
        ? ssTableHtml(
              ["Özellik", "Kullanım", "Model sayısı"],
              summary.features.map((f) => ({
                  cells: [
                      ssEsc(f.label),
                      `<div class="ss-bar"><span class="ss-bar-fill" style="width:${Math.round(f.share * 100)}%"></span></div>`,
                      `${f.count} / ${summary.models}`,
                  ],
              }))
          )
        : "";
}

function ssRenderReductionTable(d) {
    document.getElementById("ss-cmp-reduction").innerHTML = ssTableHtml(
        ["Hedef", "Model", "Ort. tam küme", "Ort. seçilen", "Azalma"],
        (d.feature_summary || []).map((f) => ({
            cells: [
                ssEsc(f.short_label),
                f.models,
                ssNum(f.mean_full, 1),
                ssNum(f.mean_selected, 1),
                ssSignedPercent(f.mean_full ? -100 * (1 - f.mean_selected / f.mean_full) : null, 0),
            ],
        }))
    );
}

function ssRenderTestTable(d) {
    const tested = (d.best || []).filter((r) => r.test_mae !== null && r.test_mae !== undefined);
    document.getElementById("ss-cmp-test").innerHTML = tested.length
        ? ssTableHtml(
              ["Hedef", "Deney", "Algoritma", "Doğrulama MAE", "Test MAE", "Taban (test)", "Tabana göre (test)", "Test R²"],
              tested.map((r) => ({
                  cells: [
                      ssEsc(ssTarget(r.target).short),
                      ssEsc(ssExperimentLabel(r.experiment)),
                      ssEsc(r.algorithm_label),
                      ssNum(r.reduced_val_mae, 3),
                      ssNum(r.test_mae, 3),
                      ssNum(r.baseline_test_mae, 3),
                      `${ssBeatsBadge(r.test_mae < r.baseline_test_mae)} <small>${ssSignedPercent(r.test_improvement_pct)}</small>`,
                      ssNum(r.test_r2, 3),
                  ],
              }))
          ) + `<p class="ss-note">Model seçimi ve özellik seçimi yalnızca doğrulama kümesine dayanır; test kümesi her nihai modelde bir kez kullanılmıştır.</p>`
        : `<p class="ss-note">Test değerlendirmesi henüz çalıştırılmadı: <code>python -m src.models.soil_state.evaluate_test</code> (tüm modeller eğitildikten sonra, tek seferlik).</p>`;
}

/* ---------------- Olay bağlama ---------------- */
document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-ml-model]").forEach((btn) => {
        btn.addEventListener("click", () => showSection("ml", ssCounterpartPage(ssState.mlPage, btn.dataset.mlModel)));
    });

    SS_ALGORITHMS.forEach((algo) => {
        const panel = ssPanel(algo.key);
        if (!panel) return;
        panel.querySelector("[data-ss-experiment]").addEventListener("change", () => {
            ssFillTargetSelect(panel, ssRowsOf(algo.key));
            ssLoadDetail(algo.key);
        });
        panel.querySelector("[data-ss-target]").addEventListener("change", () => ssLoadDetail(algo.key));
        panel.querySelector("[data-ss-zone]").addEventListener("change", () => ssRenderSeriesChart(algo.key));
        panel.querySelector("[data-ss-summary]").addEventListener("click", (event) => {
            const row = event.target.closest("tr[data-exp]");
            if (!row) return;
            panel.querySelector("[data-ss-experiment]").value = row.dataset.exp;
            ssFillTargetSelect(panel, ssRowsOf(algo.key));
            panel.querySelector("[data-ss-target]").value = row.dataset.target;
            ssLoadDetail(algo.key);
        });
    });

    document.getElementById("ss-cmp-target")?.addEventListener("change", ssRenderComparisonTarget);
});
