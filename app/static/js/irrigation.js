/* Akıllı Sulama Sistemi – Sulama Önerisi ve Ön Su Dengesi İstemcisi */
const irrigationState = {
    initialized: false,
    crops: [],
};

const IRR_STATUS_LABELS = {
    preliminary_irrigation_needed: { text: "Ön Sulama Gereksinimi Mevcut", cls: "low" },
    no_irrigation_needed_precipitation_sufficient: { text: "Yağış Yeterli — Sulama Gerekmiyor", cls: "normal" },
    hold_high_predicted_soil_moisture: { text: "Yüksek Tahmini Toprak Nemi — Sulamayı Bekletin", cls: "high" },
    preliminary_range_only: { text: "Ön Su Dengesi Aralığı (Açık Kc Seçilmedi)", cls: "normal" },
    insufficient_effective_precip_data: { text: "Etkili Yağış Verisi Eksik — Ön Net Hacim Hesaplanamadı", cls: "high" },
    insufficient_data: { text: "Yetersiz Veri — Sulama Hacmi Hesaplanamadı", cls: "high" },
};

async function initIrrigationSection() {
    if (!irrigationState.initialized) {
        bindIrrigationEvents();
        irrigationState.initialized = true;
    }
    if (irrigationState.crops.length === 0) {
        await loadIrrigationCrops();
    }
    refreshMlContextPreview();
}

function bindIrrigationEvents() {
    const cropSel = document.getElementById("irr-crop");
    const stageSel = document.getElementById("irr-stage");
    const useMlChk = document.getElementById("irr-use-ml");
    const form = document.getElementById("irrigation-form");

    if (cropSel) cropSel.addEventListener("change", syncIrrigationCropControls);
    if (stageSel) stageSel.addEventListener("change", syncIrrigationCropControls);
    if (useMlChk) useMlChk.addEventListener("change", refreshMlContextPreview);
    if (form) {
        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            await runIrrigationRecommendation();
        });
    }
}

async function loadIrrigationCrops() {
    const cropSel = document.getElementById("irr-crop");
    const errBox = document.getElementById("irr-error-box");
    if (!cropSel) return;

    try {
        const res = await fetch("/api/irrigation/crops");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        irrigationState.crops = data.crops || [];

        cropSel.innerHTML = irrigationState.crops
            .map((c) => {
                const suffix = c.supported ? "" : " (Desteklenmiyor — Kc yok)";
                return `<option value="${c.key}">${c.display_name}${suffix}</option>`;
            })
            .join("");

        syncIrrigationCropControls();
    } catch (err) {
        if (errBox) {
            errBox.textContent = `Ürün kataloğu yüklenemedi (${err.message}).`;
            errBox.classList.remove("hidden");
        }
    }
}

function syncIrrigationCropControls() {
    const cropKey = document.getElementById("irr-crop")?.value;
    const stageKey = document.getElementById("irr-stage")?.value;
    const noticeEl = document.getElementById("irr-crop-notice");
    const runBtn = document.getElementById("btn-irr-run");
    const kcGroup = document.getElementById("irr-selected-kc-group");
    const kcInput = document.getElementById("irr-selected-kc");
    const kcRangeLbl = document.getElementById("irr-kc-range-label");

    const cropObj = irrigationState.crops.find((c) => c.key === cropKey);
    if (!cropObj) return;

    if (!cropObj.supported) {
        if (noticeEl) {
            noticeEl.textContent = cropObj.note || "Bu ürün için doğrulanmış Kc referansı mevcut değildir.";
            noticeEl.classList.remove("hidden");
        }
        if (kcGroup) kcGroup.classList.add("hidden");
        if (runBtn) runBtn.disabled = true;
        return;
    }

    if (noticeEl) noticeEl.classList.add("hidden");
    if (runBtn) runBtn.disabled = false;

    const stageObj = cropObj.stages?.[stageKey];
    if (stageObj && stageObj.is_range) {
        if (kcGroup) kcGroup.classList.remove("hidden");
        if (kcRangeLbl) kcRangeLbl.textContent = `${stageObj.min.toFixed(2)}–${stageObj.max.toFixed(2)}`;
        if (kcInput) {
            kcInput.min = String(stageObj.min);
            kcInput.max = String(stageObj.max);
        }
    } else {
        if (kcGroup) kcGroup.classList.add("hidden");
        if (kcInput) kcInput.value = "";
    }
}

function getLatestMlBaseline() {
    if (typeof mlState !== "undefined" && mlState.simBaseline && mlState.simBaseline.result) {
        return mlState.simBaseline;
    }
    return null;
}

function refreshMlContextPreview() {
    const chk = document.getElementById("irr-use-ml");
    const box = document.getElementById("irr-ml-context-box");
    if (!chk || !box) return;

    if (!chk.checked) {
        box.textContent = "ML tahmini seçilmedi; yalnızca 24 saatlik atmosferik su dengesi hesaplanacaktır.";
        return;
    }

    const baseline = getLatestMlBaseline();
    if (!baseline) {
        box.textContent =
            "Akıllı Sulama Simülatöründe henüz çalıştırılmış bir ML tahmini bulunamadı. Önce Simülatör sekmesinden bir tahmin çalıştırın veya bu seçeneğin işaretini kaldırın.";
        return;
    }

    const r = baseline.result;
    const dispPred = r.out_of_physical_range ? r.predicted_soil_moisture_bounded : r.predicted_soil_moisture_raw;
    box.textContent =
        `Bağlanacak ML Tahmini: Bölge ${r.zone_id} (${r.algorithm_label.split(" (")[0]}) — ` +
        `Mevcut: ${r.current_soil_moisture.toFixed(2)}%, 24s Tahmin: ${dispPred.toFixed(2)}% ` +
        `(Tahmin zamanı: ${r.prediction_timestamp}). Not: Canlı Open-Meteo tahmini ile zaman bağlamı farklı olabilir.`;
}

async function runIrrigationRecommendation() {
    const errBox = document.getElementById("irr-error-box");
    const resCard = document.getElementById("irr-results-card");
    if (errBox) errBox.classList.add("hidden");
    if (resCard) resCard.classList.add("hidden");

    const crop = document.getElementById("irr-crop")?.value;
    const growthStage = document.getElementById("irr-stage")?.value;
    const selectedKcRaw = document.getElementById("irr-selected-kc")?.value;
    const lat = Number(document.getElementById("irr-lat")?.value);
    const lon = Number(document.getElementById("irr-lon")?.value);
    const effPrecipRaw = document.getElementById("irr-eff-precip")?.value;
    const effRaw = document.getElementById("irr-efficiency")?.value;
    const useMl = Boolean(document.getElementById("irr-use-ml")?.checked);

    const payload = {
        crop,
        growth_stage: growthStage,
        latitude: lat,
        longitude: lon,
        use_ml_prediction: useMl,
    };

    if (selectedKcRaw !== "" && selectedKcRaw !== undefined) {
        payload.selected_kc = Number(selectedKcRaw);
    }
    if (effPrecipRaw !== "" && effPrecipRaw !== undefined) {
        payload.effective_precip_fraction = Number(effPrecipRaw);
    }
    if (effRaw !== "" && effRaw !== undefined) {
        payload.irrigation_efficiency = Number(effRaw);
    }

    if (useMl) {
        const baseline = getLatestMlBaseline();
        if (!baseline) {
            if (errBox) {
                errBox.textContent = "Son ML tahmini bulunamadı. Lütfen önce Simülatörde bir tahmin çalıştırın veya seçeneği kapatın.";
                errBox.classList.remove("hidden");
            }
            return;
        }
        const r = baseline.result;
        const dispPred = r.out_of_physical_range ? r.predicted_soil_moisture_bounded : r.predicted_soil_moisture_raw;
        payload.predicted_soil_moisture_24h = Number(dispPred.toFixed(4));
        payload.current_soil_moisture = Number(r.current_soil_moisture.toFixed(4));
        payload.ml_prediction_timestamp = r.prediction_timestamp;
        payload.ml_algorithm_label = r.algorithm_label;
        payload.ml_zone_id = r.zone_id;
    }

    try {
        const res = await fetch("/api/irrigation/recommend", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            if (errBox) {
                errBox.textContent = data.detail || "Sulama önerisi hesaplanamadı.";
                errBox.classList.remove("hidden");
            }
            return;
        }
        renderIrrigationResults(data);
    } catch (_err) {
        if (errBox) {
            errBox.textContent = "Sulama önerisi isteği sırasında ağ hatası oluştu.";
            errBox.classList.remove("hidden");
        }
    }
}

function fmtIrrVal(val, suffix = "") {
    if (val === null || val === undefined || Number.isNaN(val)) return "Mevcut değil";
    return `${Number(val).toFixed(2)}${suffix}`;
}

function renderIrrigationResults(data) {
    const resCard = document.getElementById("irr-results-card");
    const banner = document.getElementById("irr-status-banner");
    const expl = document.getElementById("irr-explanation");
    const kpiGrid = document.getElementById("irr-kpi-grid");
    const mlBox = document.getElementById("irr-ml-result-box");
    const mlDetails = document.getElementById("irr-ml-details");
    const limGrid = document.getElementById("irr-limitations-grid");

    const statusMeta = IRR_STATUS_LABELS[data.recommendation_status] || {
        text: data.recommendation_status,
        cls: "normal",
    };

    if (banner) {
        banner.classList.remove("low", "normal", "high");
        banner.classList.add(statusMeta.cls);
        banner.textContent = statusMeta.text;
    }
    if (expl) expl.textContent = data.explanation || "";

    const kcText =
        data.selected_kc !== null && data.selected_kc !== undefined
            ? Number(data.selected_kc).toFixed(2)
            : data.etc_range_mm
              ? "Aralık (0.70–0.90)"
              : "Mevcut değil";

    const etcText =
        data.etc_24h_mm !== null && data.etc_24h_mm !== undefined
            ? `${Number(data.etc_24h_mm).toFixed(2)} mm`
            : data.etc_range_mm
              ? `${Number(data.etc_range_mm.min).toFixed(2)}–${Number(data.etc_range_mm.max).toFixed(2)} mm`
              : "Mevcut değil";

    const etcSub =
        data.etc_l_m2 !== null && data.etc_l_m2 !== undefined
            ? `${Number(data.etc_l_m2).toFixed(2)} L/m² (Su tüketimi)`
            : data.etc_range_mm
              ? `${Number(data.etc_range_mm.min).toFixed(2)}–${Number(data.etc_range_mm.max).toFixed(2)} L/m²`
              : "Bitki su tüketimi";

    const netText =
        data.preliminary_net_irrigation_mm !== null && data.preliminary_net_irrigation_mm !== undefined
            ? `${Number(data.preliminary_net_irrigation_mm).toFixed(2)} mm`
            : data.preliminary_net_irrigation_range_mm
              ? `${Number(data.preliminary_net_irrigation_range_mm.min).toFixed(2)}–${Number(data.preliminary_net_irrigation_range_mm.max).toFixed(2)} mm`
              : "Hesaplanamadı";

    const netSub =
        data.preliminary_net_irrigation_l_m2 !== null && data.preliminary_net_irrigation_l_m2 !== undefined
            ? `${Number(data.preliminary_net_irrigation_l_m2).toFixed(2)} L/m² (Ön değer)`
            : data.preliminary_net_irrigation_range_l_m2
              ? `${Number(data.preliminary_net_irrigation_range_l_m2.min).toFixed(2)}–${Number(data.preliminary_net_irrigation_range_l_m2.max).toFixed(2)} L/m²`
              : "Doğrulanmış veri gerekli";

    const grossCard =
        data.gross_irrigation_mm !== null && data.gross_irrigation_mm !== undefined
            ? `<div class="kpi-card kpi-purple"><div class="kpi-value">${Number(data.gross_irrigation_mm).toFixed(2)} mm</div><div class="kpi-label">Ön Brüt Sulama</div><div class="kpi-sub">${Number(data.gross_irrigation_l_m2).toFixed(2)} L/m² (Net / Ea)</div></div>`
            : "";

    if (kpiGrid) {
        kpiGrid.innerHTML = `
            <div class="kpi-card kpi-blue"><div class="kpi-value">${fmtIrrVal(data.et0_24h_mm, " mm")}</div><div class="kpi-label">24s Referans ET0</div><div class="kpi-sub">Open-Meteo Tahmini</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value">${kcText}</div><div class="kpi-label">Bitki Katsayısı (Kc)</div><div class="kpi-sub">${data.display_name || data.crop} (${data.growth_stage})</div></div>
            <div class="kpi-card kpi-orange"><div class="kpi-value">${etcText}</div><div class="kpi-label">24s Bitki Tüketimi (ETc)</div><div class="kpi-sub">${etcSub}</div></div>
            <div class="kpi-card kpi-green"><div class="kpi-value">${fmtIrrVal(data.forecast_precipitation_mm, " mm")}</div><div class="kpi-label">24s Yağış Tahmini</div><div class="kpi-sub">Etkili yağış: ${fmtIrrVal(data.estimated_effective_precipitation_mm, " mm")}</div></div>
            <div class="kpi-card kpi-blue"><div class="kpi-value">${netText}</div><div class="kpi-label">Ön Net Sulama</div><div class="kpi-sub">${netSub}</div></div>
            ${grossCard}
        `;
    }

    if (mlBox && mlDetails) {
        const sm = data.soil_moisture || {};
        const mlCtx = data.ml_context || {};
        if (mlCtx.used) {
            mlBox.classList.remove("hidden");
            mlDetails.innerHTML = `
                <p><strong>${sm.interpretation || ""}</strong></p>
                <p class="muted" style="margin-top:4px;">${mlCtx.time_context_note || ""}</p>
                <p class="muted" style="margin-top:4px;">${sm.soil_storage_limitation || ""}</p>
            `;
        } else {
            mlBox.classList.add("hidden");
        }
    }

    if (limGrid) {
        const assumptionsHtml = (data.assumptions || []).map((a) => `<li>${a}</li>`).join("") || "<li>Ek varsayım yok.</li>";
        const missingHtml = (data.missing_or_unavailable || []).map((m) => `<li>${m}</li>`).join("") || "<li>Eksik parametre yok.</li>";
        const comp = data.weather_forecast?.et0_method_comparison;
        const compText = comp && comp.comparable
            ? `API ET0: ${comp.api_et0_24h_mm} mm | Yerel FAO-56: ${comp.local_fao56_24h_mm} mm (Fark: ${comp.difference_mm} mm)`
            : comp?.reason || "Karşılaştırma mevcut değil.";

        limGrid.innerHTML = `
            <div class="sim-transparency-item"><strong>Varsayımlar</strong><ul>${assumptionsHtml}</ul></div>
            <div class="sim-transparency-item"><strong>Mevcut Olmayan / Eksik Bilgiler</strong><ul>${missingHtml}</ul></div>
            <div class="sim-transparency-item"><strong>Toprak Nemi Sensör Sınırlaması</strong>${data.soil_moisture?.soil_storage_limitation || ""}</div>
            <div class="sim-transparency-item"><strong>ET0 Yöntem Karşılaştırması</strong>${compText}</div>
        `;
    }

    if (resCard) resCard.classList.remove("hidden");
}
