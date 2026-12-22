/* Akıllı Sulama Sistemi – EDA Aşama 5: Anlık Toprak Durumu modeli için keşifsel veri analizi (soil_state.js yardımcılarına bağlıdır).
   Veri /api/eda/phase5 ile gelir (python -m src.data.eda_phase_5_soil_state çıktıları); `loadPhase5` eda.js'in showPhase'inden çağrılır. */

const SS_VARIABLE_LABELS = {
    weather_temp: "Hava sıcaklığı (°C)",
    weather_humidity: "Bağıl nem (%)",
    weather_rain: "Yağış",
    irrigation_duration_minutes: "Sulama süresi (dk)",
    soil_moisture: "Toprak Nemi (%)",
    soil_temp_0_7cm: "Toprak Sıcaklığı 0-7 cm (°C)",
    soil_temp_7_18cm: "Toprak Sıcaklığı 7-18 cm (°C)",
    ec: "EC",
    ph: "pH",
    hours_since_last_irrigation: "Son sulamadan beri geçen süre (saat)",
    hours_since_last_rain: "Son yağıştan beri geçen süre (saat)",
};
const SS_FEATURE_PATTERNS = [
    [/^rain_sum_past_(\d+)h$/, (h) => `Son ${h} saat yağış toplamı`],
    [/^irr_min_past_(\d+)h$/, (h) => `Son ${h} saat sulama süresi toplamı`],
    [/^temp_roll_mean_(\d+)h$/, (h) => `Son ${h} saat sıcaklık ortalaması`],
    [/^humidity_roll_mean_(\d+)h$/, (h) => `Son ${h} saat nem ortalaması`],
];
const SS_WINDOW_FAMILIES = {
    rain_sum_hours: "Yağış toplamı (saat)",
    irrigation_sum_hours: "Sulama süresi toplamı (saat)",
    weather_mean_hours: "Hava sıcaklığı ve nem ortalaması (saat)",
};
const SS_WINDOW_FAMILY_LABELS = {
    rain_sum_past: "Yağış toplamı",
    irr_min_past: "Sulama süresi toplamı",
    temp_roll_mean: "Sıcaklık ortalaması",
    humidity_roll_mean: "Nem ortalaması",
};

const ssEda = { data: null };

function ssFeatureLabel(key) {
    if (SS_VARIABLE_LABELS[key]) return SS_VARIABLE_LABELS[key];
    for (const [pattern, label] of SS_FEATURE_PATTERNS) {
        const match = String(key).match(pattern);
        if (match) return label(match[1]);
    }
    return key;
}

function ssEdaTable(headers, rows) {
    return ssTableHtml(headers, rows.map((cells) => ({ cells })));
}

async function loadPhase5() {
    const status = document.getElementById("ss-eda-status");
    const body = document.getElementById("ss-eda-body");
    if (!status || !body) return;
    if (!ssEda.data) {
        try {
            const d = await ssFetchJson("/api/eda/phase5");
            if (d.available) ssEda.data = d;
            else {
                status.innerHTML = ssMissingHtml(d, ["Veri hazırlama", "EDA (Aşama 5)"]);
                body.classList.add("hidden");
                return;
            }
        } catch (error) {
            status.innerHTML = ssErrorHtml(error);
            return;
        }
    }
    status.innerHTML = "";
    body.classList.remove("hidden");
    ssEdaRender(ssEda.data);
}

function ssWindowChips(windows, added = []) {
    return `<div class="ss-chip-row">${(windows || [])
        .map((h) => `<span class="ss-chip ${added.includes(h) ? "ss-chip-new" : "ss-chip-selected"}">${h} sa${added.includes(h) ? " <small>yeni</small>" : ""}</span>`)
        .join("")}</div>`;
}

function ssEdaRender(d) {
    const t = d.tables || {};
    document.getElementById("ss-eda-conclusions").innerHTML = (d.conclusions_tr || []).map((line) => `<li>${ssEsc(line)}</li>`).join("");
    document.getElementById("ss-eda-report").textContent = `Tam rapor: ${d.report_path} • ${d.candidate_features.length} aday özellik incelendi, ${d.planned_features.length} özellik planlandı.`;

    const current = d.current_history_windows || {};
    const recommended = d.recommended_history_windows || {};
    const anyAdded = Object.keys(SS_WINDOW_FAMILIES).some((key) => (recommended[key] || current[key] || []).some((h) => !(current[key] || []).includes(h)));
    document.getElementById("ss-eda-windows").innerHTML =
        Object.entries(SS_WINDOW_FAMILIES)
            .map(([key, label]) => {
                const now = current[key] || [];
                const next = recommended[key] || now;
                const added = next.filter((h) => !now.includes(h));
                return `<div class="ss-note"><strong>${ssEsc(label)}</strong></div>
                    <div class="ss-note">Mevcut:</div>${ssWindowChips(now)}
                    <div class="ss-note">Önerilen:</div>${ssWindowChips(next, added)}`;
            })
            .join("") +
        `<p class="ss-note">${
            anyAdded
                ? "Yeni pencereler yalnızca bir öneridir; gerekçesi yukarıdaki sonuçlarda ve tabloda yer alır. Uygulamak ayrı bir karardır: özellik tanımı değişir ve veri hazırlama yeniden çalıştırılmalıdır."
                : "EDA, mevcut geçmiş pencerelerinde değişiklik önermiyor."
        }</p>`;

    document.getElementById("ss-eda-missing").innerHTML = ssEdaTable(
        ["Bölge", "Hedef", "Geçerli satır", "Eksik %", "En uzun boşluk (saat)"],
        (t.missingness || []).map((r) => [`Bölge ${r.zone}`, ssEsc(ssFeatureLabel(r.target)), r.valid_rows, ssNum(r.missing_pct, 1), ssNum(r.longest_invalid_run_hours, 1)])
    );

    const datasets = [...new Set((t.descriptive || []).map((r) => r.dataset))];
    const zoneSelect = document.getElementById("ss-eda-zone");
    const previousZone = zoneSelect.value;
    zoneSelect.innerHTML = datasets.map((ds) => `<option value="${ds}">${ssEsc(ssExperimentLabel(ds))}</option>`).join("");
    zoneSelect.value = datasets.includes(previousZone) ? previousZone : datasets[0];
    ssEdaRenderDescriptive();

    document.getElementById("ss-eda-zero").innerHTML = ssEdaTable(
        ["Veri kümesi", "Değişken", "Sıfır oranı %", "Olay olan gün %", "Pozitif ort.", "Pozitif p95", "Pozitif maks."],
        (t.zero_inflation || []).map((r) => [
            ssEsc(ssExperimentLabel(r.dataset)),
            ssEsc(ssFeatureLabel(r.variable)),
            ssNum(r.zero_share_pct, 1),
            ssNum(r.days_with_event_pct, 1),
            ssNum(r.positive_mean, 2),
            ssNum(r.positive_p95, 2),
            ssNum(r.positive_max, 2),
        ])
    );

    const targets = Object.keys(d.targets || {});
    const targetSelect = document.getElementById("ss-eda-target");
    const previousTarget = targetSelect.value;
    targetSelect.innerHTML = targets.map((k) => `<option value="${k}">${ssEsc(ssTarget(k).label)}</option>`).join("");
    targetSelect.value = targets.includes(previousTarget) ? previousTarget : targets[0];
    const assocSet = document.getElementById("ss-eda-dataset");
    const previousSet = assocSet.value;
    const assocSets = [...new Set((t.associations || []).map((r) => r.dataset))];
    assocSet.innerHTML = assocSets.map((ds) => `<option value="${ds}">${ssEsc(ssExperimentLabel(ds))}</option>`).join("");
    assocSet.value = assocSets.includes(previousSet) ? previousSet : assocSets[assocSets.length - 1];
    ssEdaRenderAssociations();

    document.getElementById("ss-eda-lag").innerHTML = ssEdaTable(
        ["Bölge", "Hedef", "En iyi gecikme (saat)", "r (en iyi)", "r (gecikme 0)", "r (24 saat)"],
        (t.temperature_best_lag || []).map((r) => [`Bölge ${r.zone}`, ssEsc(ssFeatureLabel(r.target)), r.best_lag_hours, ssNum(r.r_at_best_lag, 3), ssNum(r.r_at_lag_0, 3), ssNum(r.r_at_lag_24h, 3)])
    );
    document.getElementById("ss-eda-events").innerHTML = ssEdaTable(
        ["Bölge", "Olay", "Hedef", "Olay sayısı", "Tepe (dk)", "Tepe ort. Δ", "Yarı ömür (dk)"],
        (t.event_summary || []).map((r) => [`Bölge ${r.zone}`, ssEsc(r.event), ssEsc(ssFeatureLabel(r.target)), r.n_events, r.peak_offset_min, ssNum(r.peak_mean_delta, 2), ssNum(r.half_life_min, 0)])
    );
    document.getElementById("ss-eda-window-table").innerHTML = ssEdaTable(
        ["Aile", "Hedef", "Planlanan en iyi (saat)", "|ρ|", "Ek pencere (saat)", "|ρ|", "Kazanç", "Önerildi"],
        (t.window_recommendations || []).map((r) => [
            ssEsc(SS_WINDOW_FAMILY_LABELS[r.family] || r.family),
            ssEsc(ssFeatureLabel(r.target)),
            r.best_planned_window_h,
            ssNum(r.best_planned_abs_spearman, 3),
            r.best_extra_window_h,
            ssNum(r.best_extra_abs_spearman, 3),
            ssNum(r.gain, 3),
            r.recommended ? `<span class="ss-badge ss-badge-good">evet</span>` : `<span class="ss-badge ss-badge-note">hayır</span>`,
        ])
    );
    const vif = (t.vif || []).filter((r) => r.feature_set === "planned" && r.dataset === "combined_all_zones").sort((a, b) => b.vif - a.vif);
    document.getElementById("ss-eda-vif").innerHTML = ssEdaTable(
        ["Özellik", "VIF", "Yorum"],
        vif.map((r) => [ssEsc(ssFeatureLabel(r.feature)), ssNum(r.vif, 1), r.vif >= 10 ? `<span class="ss-badge ss-badge-bad">yüksek artıklık</span>` : r.vif >= 5 ? `<span class="ss-badge ss-badge-train">orta</span>` : `<span class="ss-badge ss-badge-good">düşük</span>`])
    );

    document.getElementById("ss-eda-figures").innerHTML = (d.figures || [])
        .map(
            (f) => `<figure><a href="${ssEsc(f.url)}" target="_blank" rel="noopener"><img src="${ssEsc(f.url)}" alt="${ssEsc(f.caption)}" loading="lazy"></a><figcaption>${ssEsc(f.caption)}</figcaption></figure>`
        )
        .join("");
}

function ssEdaRenderDescriptive() {
    const d = ssEda.data;
    if (!d) return;
    const dataset = document.getElementById("ss-eda-zone").value;
    const rows = (d.tables.descriptive || []).filter((r) => r.dataset === dataset);
    document.getElementById("ss-eda-descriptive").innerHTML = ssEdaTable(
        ["Değişken", "Rol", "Geçerli n", "Eksik %", "Ort.", "Std", "Min", "Medyan", "Maks.", "Çarpıklık"],
        rows.map((r) => [ssEsc(ssFeatureLabel(r.variable)), ssEsc(r.role), r.n_valid, ssNum(r.missing_pct, 1), ssNum(r.mean, 2), ssNum(r.std, 2), ssNum(r.min, 2), ssNum(r.median, 2), ssNum(r.max, 2), ssNum(r.skew, 2)])
    );
}

function ssEdaRenderAssociations() {
    const d = ssEda.data;
    if (!d) return;
    const target = document.getElementById("ss-eda-target").value;
    const dataset = document.getElementById("ss-eda-dataset").value;
    const rows = (d.tables.associations || [])
        .filter((r) => r.target === target && r.dataset === dataset && r.spearman !== null)
        .sort((a, b) => Math.abs(b.spearman) - Math.abs(a.spearman));
    const top = rows.slice(0, 12);
    ssChart("ss-eda-assoc-chart", {
        type: "bar",
        data: {
            labels: top.map((r) => ssFeatureLabel(r.feature)),
            datasets: [
                { label: "Spearman ρ", data: top.map((r) => r.spearman), backgroundColor: "#1e6f4c" },
                { label: "Pearson r", data: top.map((r) => r.pearson), backgroundColor: "#7570b3" },
            ],
        },
        options: {
            indexAxis: "y",
            responsive: true,
            maintainAspectRatio: false,
            scales: { x: { min: -1, max: 1, title: { display: true, text: "Korelasyon (eğitim bölümü, |Spearman|'a göre ilk 12 özellik)" } } },
        },
    });
    document.getElementById("ss-eda-assoc-table").innerHTML = ssEdaTable(
        ["Özellik", "n", "Pearson", "Spearman", "Karşılıklı bilgi"],
        rows.slice(0, 15).map((r) => [ssEsc(ssFeatureLabel(r.feature)), r.n, ssNum(r.pearson, 3), ssNum(r.spearman, 3), ssNum(r.mutual_info, 3)])
    );
}

document.addEventListener("DOMContentLoaded", () => {
    document.getElementById("ss-eda-zone")?.addEventListener("change", ssEdaRenderDescriptive);
    document.getElementById("ss-eda-target")?.addEventListener("change", ssEdaRenderAssociations);
    document.getElementById("ss-eda-dataset")?.addEventListener("change", ssEdaRenderAssociations);
});
