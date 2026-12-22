/* Akıllı Sulama Sistemi – Toprak Durumu Simülatörü (Faz 8).
   Form, özellik seçiminden sonra modelin hâlâ kullandığı girdileri sorar; gerçek bir geçmiş andan (seçilen veya rastgele)
   doldurulabilir ve beş toprak durumu çıktısının tamamını tahmin eder. soil_state.js yardımcılarına bağlıdır. */

const SS_COMBINED = "combined_all_zones";
const ssSim = { schema: null, scenario: null, scenarioInputs: null, ready: false };

function ssSimValue(id) {
    return document.getElementById(id).value;
}

function ssSimSyncZoneGroup() {
    document.getElementById("ss-sim-zone-group").classList.toggle("hidden", ssSimValue("ss-sim-experiment") !== SS_COMBINED);
}

function ssSimShowError(html) {
    const box = document.getElementById("ss-sim-error");
    box.innerHTML = html;
    box.classList.toggle("hidden", !html);
}

function ssInitSimulator() {
    if (!ssSim.ready) {
        const algorithm = document.getElementById("ss-sim-algorithm");
        algorithm.innerHTML = SS_ALGORITHMS.map((a) => `<option value="${a.key}">${ssEsc(a.label)}</option>`).join("");
        algorithm.value = "catboost";
        const experiment = document.getElementById("ss-sim-experiment");
        experiment.innerHTML = SS_EXPERIMENTS.map((e) => `<option value="${e.key}">${ssEsc(e.label)}</option>`).join("");
        experiment.value = SS_COMBINED;
        ssSim.ready = true;
    }
    ssSimSyncZoneGroup();
    ssSimLoadSchema();
}

async function ssSimLoadSchema() {
    const algorithm = ssSimValue("ss-sim-algorithm");
    const experiment = ssSimValue("ss-sim-experiment");
    const status = document.getElementById("ss-sim-status");
    status.innerHTML = `<p class="ss-note">Model şeması yükleniyor…</p>`;
    try {
        const schema = await ssFetchJson(
            `/api/soil-state/simulator/schema?algorithm=${encodeURIComponent(algorithm)}&experiment=${encodeURIComponent(experiment)}`
        );
        // Yanıt geldiğinde seçim değiştiyse eski yanıtı yok say.
        if (algorithm !== ssSimValue("ss-sim-algorithm") || experiment !== ssSimValue("ss-sim-experiment")) return;
        ssSim.schema = schema;
        ssSimRenderSchema(schema);
    } catch (error) {
        ssSim.schema = null;
        status.innerHTML = ssErrorHtml(error);
        document.getElementById("ss-sim-fields").innerHTML = "";
        document.getElementById("ss-sim-targets").innerHTML = "";
    }
}

function ssSimFeatureLabel(key) {
    const field = ((ssSim.schema || {}).fields || []).find((f) => f.key === key);
    return field ? field.label : key;
}

function ssSimRenderSchema(schema) {
    const status = document.getElementById("ss-sim-status");
    const fields = document.getElementById("ss-sim-fields");
    const predict = document.getElementById("ss-btn-predict");
    ["ss-btn-random", "ss-btn-moment"].forEach((id) => (document.getElementById(id).disabled = !schema.available));
    predict.disabled = !schema.available;
    document.getElementById("ss-sim-result-card").classList.add("hidden");
    ssSimShowError("");
    if (!schema.available) {
        status.innerHTML = ssMissingHtml(schema);
        fields.innerHTML = "";
        document.getElementById("ss-sim-targets").innerHTML = "";
        return;
    }
    status.innerHTML = "";
    document.getElementById("ss-sim-targets").innerHTML =
        `<div class="ss-note"><strong>Bu model şu çıktıları tahmin eder</strong> (özellik seçimi sonrası girdi sayısı parantezde):</div>` +
        `<div class="ss-chip-row">${schema.targets
            .map((t) =>
                t.trained
                    ? `<span class="ss-chip ss-chip-selected">${ssEsc(t.short_label)} <small>(${t.features.length})</small></span>`
                    : `<span class="ss-chip ss-chip-removed">${ssEsc(t.short_label)} <small>model yok</small></span>`
            )
            .join("")}</div>`;
    fields.innerHTML = schema.fields
        .filter((f) => f.key !== "zone_id")
        .map((f) => {
            const range =
                f.min === null || f.min === undefined
                    ? ""
                    : `Gözlenen aralık ${ssNum(f.min, 2)} – ${ssNum(f.max, 2)} (tipik ${ssNum(f.p05, 2)} – ${ssNum(f.p95, 2)}). `;
            return `<div class="pred-field">
                <label for="ss-in-${ssEsc(f.key)}">${ssEsc(f.label)}${f.unit ? ` (${ssEsc(f.unit)})` : ""}</label>
                <input type="number" step="any" id="ss-in-${ssEsc(f.key)}" data-ss-key="${ssEsc(f.key)}" value="${f.median === null || f.median === undefined ? "" : f.median}">
                <span class="ss-field-hint">${range}Kullanan çıktılar: ${ssEsc(f.used_by_labels.join(", "))}</span>
            </div>`;
        })
        .join("");
    ssSim.scenario = null;
    document.getElementById("ss-sim-scenario").classList.add("hidden");
}

function ssSimCollectInputs() {
    const inputs = {};
    for (const field of (ssSim.schema || {}).fields || []) {
        if (field.key === "zone_id") continue;
        const raw = ssSimValue(`ss-in-${field.key}`).trim();
        if (raw === "") {
            inputs[field.key] = null;
            continue;
        }
        const value = Number(raw);
        if (!Number.isFinite(value)) throw new Error(`'${field.label}' geçerli bir sayı olmalıdır.`);
        inputs[field.key] = value;
    }
    return inputs;
}

/* Girdiler seçilen senaryodan değişmediyse gözlenen değerler tahminle karşılaştırılır. */
function ssSimObservedFor(inputs, zoneId) {
    const scenario = ssSim.scenario;
    if (!scenario || !ssSim.scenarioInputs) return null;
    if (scenario.experiment === SS_COMBINED && Number(zoneId) !== Number(scenario.zone_id)) return null;
    const same = Object.keys(inputs).every((key) => {
        const original = ssSim.scenarioInputs[key];
        return (original === null || original === undefined ? null : original) === inputs[key];
    });
    return same ? scenario.actual : null;
}

function ssSimApplyScenario(scenario) {
    ssSim.scenario = scenario;
    ssSim.scenarioInputs = {};
    for (const field of (ssSim.schema || {}).fields || []) {
        if (field.key === "zone_id") continue;
        const value = scenario.inputs[field.key];
        ssSim.scenarioInputs[field.key] = value === undefined ? null : value;
        const input = document.getElementById(`ss-in-${field.key}`);
        if (input) input.value = value === null || value === undefined ? "" : String(value);
    }
    if (scenario.experiment === SS_COMBINED) document.getElementById("ss-sim-zone").value = String(scenario.zone_id);

    const splits = SS_TARGETS.filter((t) => scenario.split && scenario.split[t.key])
        .map((t) => `${ssEsc(t.short)}: ${ssSplitBadge(scenario.split[t.key])}`)
        .join(" &nbsp; ");
    const observed = SS_TARGETS.map((t) => `${ssEsc(t.short)}: <strong>${ssNum(scenario.actual[t.key], t.key === "ph" ? 2 : 1)}${t.unit ? ` ${ssEsc(t.unit)}` : ""}</strong>`).join(" • ");
    const box = document.getElementById("ss-sim-scenario");
    box.innerHTML = `<strong>Senaryo:</strong> Bölge ${ssEsc(scenario.zone_id)} • ${ssEsc(scenario.timestamp)}<br>
        <span class="ss-note">Bu anın veri bölümü: ${splits || "–"}</span><br>
        <strong>Gözlenen toprak durumu:</strong> ${observed}`;
    box.classList.remove("hidden");
    ssSimShowError("");
}

async function ssSimFetchScenario(timestamp) {
    const experiment = ssSimValue("ss-sim-experiment");
    const params = new URLSearchParams({ experiment });
    if (experiment === SS_COMBINED) params.set("zone", ssSimValue("ss-sim-zone"));
    if (timestamp) params.set("timestamp", timestamp);
    else params.set("seed", String(Math.floor(Math.random() * 1e9)));
    try {
        const scenario = await ssFetchJson(`/api/soil-state/simulator/scenario?${params.toString()}`);
        if (!scenario.available) {
            ssSimShowError(ssMissingHtml(scenario));
            return;
        }
        ssSimApplyScenario(scenario);
    } catch (error) {
        ssSimShowError(`<strong>Senaryo alınamadı.</strong> ${ssEsc(error.message)}`);
    }
}

function ssSimRenderResult(result, observed) {
    document.getElementById("ss-sim-estimates").innerHTML = result.estimates
        .map((e) => {
            const target = ssTarget(e.key);
            if (!e.available) {
                return `<div class="ss-est-card ss-est-off"><div class="ss-est-title">${ssEsc(e.label)}</div>
                    <div class="ss-est-meta">Bu algoritma için bu çıktının modeli eğitilmemiş.</div></div>`;
            }
            const digits = e.key === "ph" ? 2 : 1;
            const badges = [];
            if (e.bounded) badges.push(`<span class="ss-badge ss-badge-note">fiziksel sınıra kırpıldı (ham ${ssNum(e.raw_value, 2)})</span>`);
            if (e.missing_inputs.length) badges.push(`<span class="ss-badge ss-badge-bad">${e.missing_inputs.length} eksik girdi</span>`);
            if (e.out_of_range.length) badges.push(`<span class="ss-badge ss-badge-bad">aralık dışı girdi</span>`);
            const seen = observed && observed[e.key] !== null && observed[e.key] !== undefined ? observed[e.key] : null;
            const comparison =
                seen === null
                    ? ""
                    : `<div class="ss-est-meta">Gözlenen: <strong>${ssNum(seen, digits)}</strong> • mutlak fark ${ssNum(Math.abs(e.value - seen), digits)}</div>`;
            const used = e.features.map((f) => ssEsc(ssSimFeatureLabel(f))).join(", ");
            return `<div class="ss-est-card"><div class="ss-est-title">${ssEsc(e.label)}</div>
                <div class="ss-est-value">${ssNum(e.value, digits)}<small>${ssEsc(target.unit)}</small></div>
                ${comparison}
                <div class="ss-est-meta" title="${used}">Kullanılan girdi: ${e.features.length}</div>
                <div>${badges.join(" ")}</div></div>`;
        })
        .join("");
    document.getElementById("ss-sim-warnings").innerHTML = result.warnings.map((w) => `<li>${ssEsc(w)}</li>`).join("");
    document.getElementById("ss-sim-result-card").classList.remove("hidden");
}

async function ssSimSubmit(event) {
    event.preventDefault();
    if (!ssSim.schema || !ssSim.schema.available) return;
    ssSimShowError("");
    let inputs;
    try {
        inputs = ssSimCollectInputs();
    } catch (error) {
        ssSimShowError(`<strong>Geçersiz girdi.</strong> ${ssEsc(error.message)}`);
        return;
    }
    const experiment = ssSimValue("ss-sim-experiment");
    const zoneId = experiment === SS_COMBINED ? Number(ssSimValue("ss-sim-zone")) : null;
    try {
        const result = await ssFetchJson("/api/soil-state/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ algorithm: ssSimValue("ss-sim-algorithm"), experiment, zone_id: zoneId, inputs }),
        });
        ssSimRenderResult(result, ssSimObservedFor(inputs, zoneId));
    } catch (error) {
        document.getElementById("ss-sim-result-card").classList.add("hidden");
        ssSimShowError(`<strong>Tahmin yapılamadı.</strong> ${ssEsc(error.message)}`);
    }
}

function ssSimClear() {
    document.getElementById("ss-sim-form").reset();
    ssSim.scenario = null;
    ssSim.scenarioInputs = null;
    document.getElementById("ss-sim-scenario").classList.add("hidden");
    document.getElementById("ss-sim-result-card").classList.add("hidden");
    ssSimShowError("");
    if (ssSim.schema && ssSim.schema.available) ssSimRenderSchema(ssSim.schema);
}

document.addEventListener("DOMContentLoaded", () => {
    const onModelChange = () => {
        ssSimSyncZoneGroup();
        ssSim.scenario = null;
        ssSim.scenarioInputs = null;
        document.getElementById("ss-sim-scenario")?.classList.add("hidden");
        ssSimLoadSchema();
    };
    document.getElementById("ss-sim-algorithm")?.addEventListener("change", onModelChange);
    document.getElementById("ss-sim-experiment")?.addEventListener("change", onModelChange);
    document.getElementById("ss-btn-random")?.addEventListener("click", () => ssSimFetchScenario(null));
    document.getElementById("ss-btn-moment")?.addEventListener("click", () => {
        const moment = ssSimValue("ss-sim-moment");
        if (!moment) {
            ssSimShowError("<strong>Bir tarih ve saat seçin.</strong> Örneğin veri setinin kapsadığı dönemden bir an.");
            return;
        }
        ssSimFetchScenario(moment);
    });
    document.getElementById("ss-sim-form")?.addEventListener("submit", ssSimSubmit);
    document.getElementById("ss-btn-clear")?.addEventListener("click", ssSimClear);
});
