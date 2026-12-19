/* Akıllı Sulama Sistemi – Geçmiş Veri Analizi İstemcisi */
const historicalState = {
    initialized: false,
    zones: [],
    crops: [],
    availableDatesData: null,
    charts: {},
};

function destroyHistChart(id) {
    if (historicalState.charts[id]) {
        historicalState.charts[id].destroy();
        delete historicalState.charts[id];
    }
}

async function initHistoricalSection() {
    if (!historicalState.initialized) {
        bindHistoricalEvents();
        historicalState.initialized = true;
    }
    if (historicalState.zones.length === 0 || historicalState.crops.length === 0) {
        await Promise.all([loadHistoricalZones(), loadHistoricalCrops()]);
    }
}

function bindHistoricalEvents() {
    const zoneSel = document.getElementById("hist-zone");
    const cropSel = document.getElementById("hist-crop");
    const stageSel = document.getElementById("hist-stage");
    const startInput = document.getElementById("hist-start-date");
    const endInput = document.getElementById("hist-end-date");
    const exampleBtn = document.getElementById("btn-hist-example-z1");
    const validRangeBtn = document.getElementById("btn-hist-valid-range");
    const form = document.getElementById("historical-form");

    if (zoneSel) {
        zoneSel.addEventListener("change", async () => {
            const zoneMeta = historicalState.zones.find((z) => z.zone_key === zoneSel.value);
            if (zoneMeta && cropSel) {
                cropSel.value = zoneMeta.default_crop;
                syncHistoricalCropControls();
            }
            await loadAvailableDatesForZone(zoneSel.value);
        });
    }
    if (cropSel) cropSel.addEventListener("change", syncHistoricalCropControls);
    if (stageSel) stageSel.addEventListener("change", syncHistoricalCropControls);
    if (startInput) startInput.addEventListener("change", updateHistoricalRangePreview);
    if (endInput) endInput.addEventListener("change", updateHistoricalRangePreview);
    if (exampleBtn) exampleBtn.addEventListener("click", applyVerifiedZone1Example);
    if (validRangeBtn) validRangeBtn.addEventListener("click", applyZoneValidDateRange);
    if (form) {
        form.addEventListener("submit", async (e) => {
            e.preventDefault();
            await runHistoricalAnalysis();
        });
    }
}

async function loadHistoricalZones() {
    const zoneSel = document.getElementById("hist-zone");
    const errBox = document.getElementById("hist-error-box");
    if (!zoneSel) return;

    try {
        const res = await fetch("/api/historical/zones");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        historicalState.zones = data.zones || [];

        zoneSel.innerHTML = historicalState.zones
            .map((z) => `<option value="${z.zone_key}">${z.label}</option>`)
            .join("");

        if (historicalState.zones.length > 0) {
            await loadAvailableDatesForZone(historicalState.zones[0].zone_key);
        }
    } catch (err) {
        if (errBox) {
            errBox.textContent = `Bölge listesi yüklenemedi (${err.message}).`;
            errBox.classList.remove("hidden");
        }
    }
}

async function loadAvailableDatesForZone(zoneKey) {
    const startInput = document.getElementById("hist-start-date");
    const endInput = document.getElementById("hist-end-date");
    const infoEl = document.getElementById("hist-date-availability-info");
    if (!startInput || !endInput) return;

    try {
        const res = await fetch(`/api/historical/available-dates?zone=${encodeURIComponent(zoneKey)}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        historicalState.availableDatesData = data;

        startInput.min = data.min_date;
        startInput.max = data.max_date;
        endInput.min = data.min_date;
        endInput.max = data.max_date;

        if (zoneKey === "zone_1" && data.first_valid_date === "2025-07-24") {
            startInput.value = "2025-07-24";
            endInput.value = "2025-07-28";
        } else {
            const validDates = data.valid_dates || [];
            if (validDates.length > 0) {
                const lastValid = validDates[validDates.length - 1];
                const firstIdx = Math.max(0, validDates.length - 14);
                startInput.value = validDates[firstIdx];
                endInput.value = lastValid;
            } else {
                startInput.value = data.min_date;
                endInput.value = data.max_date;
            }
        }

        if (infoEl) {
            const validSpan =
                data.first_valid_date && data.last_valid_date
                    ? ` | Geçerli ET0 günleri (≥120 gözlem): ${data.first_valid_date} – ${data.last_valid_date} (${data.valid_days_count} geçerli, ${data.unavailable_days_count} yetersiz gün)`
                    : "";
            infoEl.textContent =
                `${data.zone_label}: Veri aralığı ${data.min_date} – ${data.max_date}${validSpan}`;
        }
        updateHistoricalRangePreview();
    } catch (err) {
        if (infoEl) infoEl.textContent = `Tarih aralığı alınamadı (${err.message}).`;
    }
}

async function loadHistoricalCrops() {
    const cropSel = document.getElementById("hist-crop");
    if (!cropSel) return;

    try {
        const res = await fetch("/api/irrigation/crops");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        historicalState.crops = data.crops || [];

        cropSel.innerHTML = historicalState.crops
            .map((c) => {
                const suffix = c.supported ? "" : " (Desteklenmiyor — Kc yok)";
                return `<option value="${c.key}">${c.display_name}${suffix}</option>`;
            })
            .join("");

        syncHistoricalCropControls();
    } catch (_err) {
        // Handled cleanly if crops fail
    }
}

function syncHistoricalCropControls() {
    const cropKey = document.getElementById("hist-crop")?.value;
    const stageKey = document.getElementById("hist-stage")?.value;
    const noticeEl = document.getElementById("hist-crop-notice");
    const runBtn = document.getElementById("btn-hist-run");
    const kcGroup = document.getElementById("hist-selected-kc-group");
    const kcInput = document.getElementById("hist-selected-kc");
    const kcRangeLbl = document.getElementById("hist-kc-range-label");

    const cropObj = historicalState.crops.find((c) => c.key === cropKey);
    if (!cropObj) return;

    if (!cropObj.supported) {
        if (noticeEl) {
            noticeEl.textContent = cropObj.note || "Bu ürün için doğrulanmış Kc katsayısı mevcut değildir; ETc hesaplanamaz.";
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

async function runHistoricalAnalysis() {
    const errBox = document.getElementById("hist-error-box");
    const resWrap = document.getElementById("hist-results-wrap");
    if (errBox) errBox.classList.add("hidden");
    if (resWrap) resWrap.classList.add("hidden");

    const zone = document.getElementById("hist-zone")?.value;
    const startDate = document.getElementById("hist-start-date")?.value;
    const endDate = document.getElementById("hist-end-date")?.value;
    const crop = document.getElementById("hist-crop")?.value;
    const growthStage = document.getElementById("hist-stage")?.value;
    const selectedKcRaw = document.getElementById("hist-selected-kc")?.value;
    const includeMl = Boolean(document.getElementById("hist-include-ml")?.checked);
    const algorithm = document.getElementById("hist-ml-algo")?.value || "catboost";

    const payload = {
        zone,
        start_date: startDate,
        end_date: endDate,
        crop,
        growth_stage: growthStage,
        include_ml: includeMl,
        algorithm,
    };
    if (selectedKcRaw !== "" && selectedKcRaw !== undefined) {
        payload.selected_kc = Number(selectedKcRaw);
    }

    try {
        const res = await fetch("/api/historical/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            if (errBox) {
                errBox.textContent = data.detail || "Tarihsel analiz çalıştırılamadı.";
                errBox.classList.remove("hidden");
            }
            return;
        }
        renderHistoricalResults(data);
    } catch (_err) {
        if (errBox) {
            errBox.textContent = "Tarihsel analiz isteği sırasında ağ hatası oluştu.";
            errBox.classList.remove("hidden");
        }
    }
}

function renderHistoricalResults(data) {
    const resWrap = document.getElementById("hist-results-wrap");
    const kpiGrid = document.getElementById("hist-kpi-grid");
    const mlSummary = document.getElementById("hist-ml-summary");
    const tbody = document.querySelector("#hist-daily-table tbody");
    const expGrid = document.getElementById("hist-explanation-grid");

    const p = data.period || {};
    const s = data.summary || {};
    const sm = data.soil_moisture_stats || {};

    const etcTotalStr =
        s.period_etc_total_mm !== null && s.period_etc_total_mm !== undefined
            ? `${Number(s.period_etc_total_mm).toFixed(2)} mm`
            : s.period_etc_range_mm
              ? `${Number(s.period_etc_range_mm.min).toFixed(2)}–${Number(s.period_etc_range_mm.max).toFixed(2)} mm`
              : "Mevcut değil";

    if (kpiGrid) {
        kpiGrid.innerHTML = `
            <div class="kpi-card kpi-green"><div class="kpi-value">${p.valid_days_count}</div><div class="kpi-label">Geçerli Gün</div><div class="kpi-sub">Toplam ${p.total_calendar_days} takvim günü</div></div>
            <div class="kpi-card kpi-orange"><div class="kpi-value">${p.unavailable_days_count}</div><div class="kpi-label">Yetersiz / Eksik Gün</div><div class="kpi-sub">&lt;120 gözlem (&quot;0&quot; sayılmaz)</div></div>
            <div class="kpi-card kpi-blue"><div class="kpi-value">${s.period_et0_total_mm !== null ? Number(s.period_et0_total_mm).toFixed(2) + " mm" : "-"}</div><div class="kpi-label">Dönem ET0 Toplamı</div><div class="kpi-sub">Yalnızca geçerli günler</div></div>
            <div class="kpi-card kpi-purple"><div class="kpi-value">${etcTotalStr}</div><div class="kpi-label">Dönem ETc Toplamı</div><div class="kpi-sub">Bitki su tüketimi (sulama hacmi değil)</div></div>
            <div class="kpi-card kpi-blue"><div class="kpi-value">${s.period_rainfall_total_mm !== null ? Number(s.period_rainfall_total_mm).toFixed(2) + " mm" : "-"}</div><div class="kpi-label">Dönem Yağış Toplamı</div><div class="kpi-sub">Düzeltilmiş (mean × 24)</div></div>
            <div class="kpi-card kpi-green"><div class="kpi-value">${sm.avg_pct !== null ? Number(sm.avg_pct).toFixed(2) + "%" : "-"}</div><div class="kpi-label">Ort. Toprak Nemi</div><div class="kpi-sub">Min: ${sm.min_pct ?? "-"}% / Maks: ${sm.max_pct ?? "-"}% (0–100)</div></div>
        `;
    }

    const ml = data.ml_comparison || {};
    if (mlSummary) {
        if (ml.available) {
            const r2Text = ml.r2 !== null && ml.r2 !== undefined ? ml.r2.toFixed(4) : "Hesaplanamadı (<2 örnek veya sabit hedef)";
            mlSummary.innerHTML = `
                <p><strong>Model:</strong> ${ml.algorithm.toUpperCase()} | <strong>Tahmin Sayısı:</strong> ${ml.prediction_count} | <strong>MAE:</strong> ${ml.mae.toFixed(4)}% | <strong>RMSE:</strong> ${ml.rmse.toFixed(4)}% | <strong>R²:</strong> ${r2Text}</p>
                <p class="muted" style="margin-top:4px;">${ml.leakage_note || ""}</p>
            `;
        } else {
            mlSummary.innerHTML = `<p class="muted">${ml.reason || "ML karşılaştırması kullanılamıyor."}</p>`;
        }
    }

    const daily = data.daily || [];
    if (tbody) {
        tbody.innerHTML = daily
            .map((r) => {
                const kcStr =
                    r.kc !== null && r.kc !== undefined
                        ? Number(r.kc).toFixed(2)
                        : r.kc_range
                          ? `${r.kc_range.min.toFixed(2)}–${r.kc_range.max.toFixed(2)}`
                          : "-";
                const etcStr =
                    r.etc_mm_day !== null && r.etc_mm_day !== undefined
                        ? Number(r.etc_mm_day).toFixed(2)
                        : r.etc_range_mm_day
                          ? `${r.etc_range_mm_day.min.toFixed(2)}–${r.etc_range_mm_day.max.toFixed(2)}`
                          : "-";
                return `
                    <tr>
                        <td>${r.date}</td>
                        <td>${r.et0_mm_day !== null ? Number(r.et0_mm_day).toFixed(2) : "-"}</td>
                        <td>${kcStr}</td>
                        <td>${etcStr}</td>
                        <td>${r.rainfall_mm_day !== null ? Number(r.rainfall_mm_day).toFixed(2) : "-"}</td>
                        <td>${r.soil_moisture_avg_pct !== null ? Number(r.soil_moisture_avg_pct).toFixed(2) : "-"}</td>
                        <td>${r.status_detail}</td>
                    </tr>
                `;
            })
            .join("");
    }

    renderHistoricalCharts(daily, ml.series || []);

    const exp = data.scientific_explanation || {};
    if (expGrid) {
        expGrid.innerHTML = `
            <div class="sim-transparency-item"><strong>FAO-56 ET0 Yöntemi</strong>${exp.eto_method || ""}</div>
            <div class="sim-transparency-item"><strong>Yağış Toplulaştırma</strong>${exp.rainfall_method || ""}</div>
            <div class="sim-transparency-item"><strong>Toprak Nemi Sensör Notu</strong>${sm.sensor_note || ""}</div>
            <div class="sim-transparency-item"><strong>ETc ve Sulama Ayrımı</strong>${exp.etc_disclaimer || ""}</div>
        `;
    }

    if (resWrap) resWrap.classList.remove("hidden");
}

function updateHistoricalRangePreview() {
    const startVal = document.getElementById("hist-start-date")?.value;
    const endVal = document.getElementById("hist-end-date")?.value;
    const banner = document.getElementById("hist-range-preview-banner");
    const runBtn = document.getElementById("btn-hist-run");
    const avail = historicalState.availableDatesData;
    if (!banner || !startVal || !endVal || !avail) return;

    banner.classList.remove("hidden", "low", "normal", "high");
    if (startVal > endVal) {
        banner.classList.add("high");
        banner.textContent = "Başlangıç tarihi bitiş tarihinden büyük olamaz.";
        if (runBtn) runBtn.disabled = true;
        return;
    }

    const inRange = (avail.dates || []).filter((d) => d.date >= startVal && d.date <= endVal);
    const validInRange = inRange.filter((d) => d.et0_available).length;
    const insuffInRange = inRange.length - validInRange;

    if (validInRange === 0) {
        banner.classList.add("high");
        banner.textContent =
            `Seçili aralıkta (${startVal} – ${endVal}) günlük ET0 için yeterli (≥120 gözlem) gün bulunmuyor (${insuffInRange} gün yetersiz). ` +
            `Lütfen ${avail.first_valid_date} – ${avail.last_valid_date} aralığından tarih seçin.`;
    } else if (insuffInRange > 0) {
        banner.classList.add("low");
        banner.textContent =
            `Seçili aralıkta ${validInRange} geçerli gün ve ${insuffInRange} yetersiz gün (<120 gözlem) var. ` +
            `Toplamlar yalnızca geçerli günlerden hesaplanacaktır.`;
    } else {
        banner.classList.add("normal");
        banner.textContent = `Seçili aralıktaki ${validInRange} günün tamamı günlük ET0 hesabı için yeterlidir (≥120 gözlem).`;
    }
    syncHistoricalCropControls();
}

function applyZoneValidDateRange() {
    const avail = historicalState.availableDatesData;
    const startInput = document.getElementById("hist-start-date");
    const endInput = document.getElementById("hist-end-date");
    if (!avail || !startInput || !endInput || !avail.first_valid_date) return;

    startInput.value = avail.first_valid_date;
    endInput.value = avail.last_valid_date;
    updateHistoricalRangePreview();
}

async function applyVerifiedZone1Example() {
    const zoneSel = document.getElementById("hist-zone");
    const cropSel = document.getElementById("hist-crop");
    const stageSel = document.getElementById("hist-stage");
    const algoSel = document.getElementById("hist-ml-algo");
    const includeMlChk = document.getElementById("hist-include-ml");

    if (zoneSel && zoneSel.value !== "zone_1") {
        zoneSel.value = "zone_1";
        await loadAvailableDatesForZone("zone_1");
    }
    const startInput = document.getElementById("hist-start-date");
    const endInput = document.getElementById("hist-end-date");
    if (startInput) startInput.value = "2025-07-24";
    if (endInput) endInput.value = "2025-07-28";
    if (cropSel) cropSel.value = "tomato";
    if (stageSel) stageSel.value = "mid";
    if (algoSel) algoSel.value = "catboost";
    if (includeMlChk) includeMlChk.checked = true;

    syncHistoricalCropControls();
    updateHistoricalRangePreview();
    await runHistoricalAnalysis();
}

function renderHistoricalCharts(daily, mlSeries) {
    if (typeof Chart === "undefined") return;
    const labels = daily.map((d) => d.date);

    destroyHistChart("etoEtc");
    const c1 = document.getElementById("chart-hist-eto-etc");
    if (c1) {
        historicalState.charts.etoEtc = new Chart(c1, {
            type: "line",
            data: {
                labels,
                datasets: [
                    { label: "ET0 (mm/gün)", data: daily.map((d) => d.et0_mm_day), borderColor: "#2563eb", tension: 0.2 },
                    {
                        label: "ETc (mm/gün)",
                        data: daily.map((d) => d.etc_mm_day ?? (d.etc_range_mm_day ? (d.etc_range_mm_day.min + d.etc_range_mm_day.max) / 2 : null)),
                        borderColor: "#16a34a",
                        tension: 0.2,
                    },
                ],
            },
            options: { responsive: true, maintainAspectRatio: false },
        });
    }

    destroyHistChart("rain");
    const c2 = document.getElementById("chart-hist-rain");
    if (c2) {
        historicalState.charts.rain = new Chart(c2, {
            type: "bar",
            data: {
                labels,
                datasets: [{ label: "Yağış (mm/gün)", data: daily.map((d) => d.rainfall_mm_day), backgroundColor: "#0ea5e9" }],
            },
            options: { responsive: true, maintainAspectRatio: false },
        });
    }

    destroyHistChart("sm");
    const c3 = document.getElementById("chart-hist-sm");
    if (c3) {
        historicalState.charts.sm = new Chart(c3, {
            type: "line",
            data: {
                labels,
                datasets: [{ label: "Ort. Toprak Nemi (%)", data: daily.map((d) => d.soil_moisture_avg_pct), borderColor: "#d97706", tension: 0.2 }],
            },
            options: { responsive: true, maintainAspectRatio: false },
        });
    }

    destroyHistChart("ml");
    const c4 = document.getElementById("chart-hist-ml");
    if (c4) {
        historicalState.charts.ml = new Chart(c4, {
            type: "line",
            data: {
                labels: mlSeries.map((m) => m.date),
                datasets: [
                    { label: "Mevcut Tarihsel Nem (%)", data: mlSeries.map((m) => m.historical_actual_sm), borderColor: "#64748b", borderDash: [4, 4], tension: 0.2 },
                    { label: "ML 24s Tahmini (%)", data: mlSeries.map((m) => m.ml_predicted_sm), borderColor: "#7c3aed", tension: 0.2 },
                    { label: "24s Sonrası Gerçek Nem (%)", data: mlSeries.map((m) => m.actual_sm_24h_later), borderColor: "#059669", tension: 0.2 },
                ],
            },
            options: { responsive: true, maintainAspectRatio: false },
        });
    }
}
