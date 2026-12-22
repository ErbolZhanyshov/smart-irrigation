/* Akıllı Sulama Sistemi – Geçmiş Veri Analizi: Anlık Toprak Durumu Tahmini sekmesi (Faz 8).
   Seçilen bölge ve gün için tahmin edilen ve gözlenen toprak durumunu karşılaştırır. soil_state.js yardımcılarına bağlıdır;
   mevcut 24 saatlik geçmiş analiz (historical.js) değiştirilmez, yalnızca model sekmesiyle gizlenir/gösterilir. */

const ssHist = { zones: null, result: null };

function ssHistSetModel(model) {
    const soil = model === "soil-state";
    document.querySelectorAll("[data-hist-model]").forEach((btn) => btn.classList.toggle("active", btn.dataset.histModel === model));
    document.querySelectorAll(".irr-hist-body > *").forEach((el) => {
        if (!el.hasAttribute("data-hist-model-keep")) el.classList.toggle("hist-model-hidden", soil);
    });
    document.getElementById("hist-soil-state-panel")?.classList.toggle("hidden", !soil);
    if (soil) ssHistInit();
}

async function ssHistInit() {
    if (!ssHist.zones) {
        try {
            ssHist.zones = (await ssFetchJson("/api/historical/zones")).zones;
        } catch (_error) {
            ssHist.zones = [];
        }
    }
    ssHistSyncDateRange();
}

function ssHistDefaultDate(maxDate) {
    // Kayıt aralığının sonuna yakın bir gün: doğrulama/test döneminde, yani modelin görmediği günler.
    return new Date(Date.parse(`${maxDate}T00:00:00Z`) - 10 * 86400000).toISOString().slice(0, 10);
}

function ssHistSyncDateRange() {
    const zone = Number(document.getElementById("ss-hist-zone").value);
    const info = (ssHist.zones || []).find((z) => Number(z.zone_id) === zone);
    const input = document.getElementById("ss-hist-date");
    const note = document.getElementById("ss-hist-range");
    if (!info) {
        note.textContent = "";
        return;
    }
    input.min = info.min_date;
    input.max = info.max_date;
    if (!input.value || input.value < info.min_date || input.value > info.max_date) input.value = ssHistDefaultDate(info.max_date);
    note.textContent = `Bölge ${zone} kayıt aralığı: ${info.min_date} → ${info.max_date}. Aralığın son haftaları doğrulama ve test dönemidir (modelin eğitimde görmediği günler).`;
}

async function ssHistRun() {
    const algorithm = document.getElementById("ss-hist-algorithm").value;
    const scope = document.getElementById("ss-hist-scope").value;
    const zone = document.getElementById("ss-hist-zone").value;
    const date = document.getElementById("ss-hist-date").value;
    const status = document.getElementById("ss-hist-status");
    const results = document.getElementById("ss-hist-results");
    if (!date) {
        status.innerHTML = ssErrorHtml(new Error("Bir tarih seçin."));
        return;
    }
    const experiment = scope === "combined" ? SS_COMBINED : `zone_${zone}`;
    status.innerHTML = `<p class="ss-note">Tahminler hesaplanıyor…</p>`;
    try {
        const d = await ssFetchJson(
            `/api/soil-state/historical?algorithm=${encodeURIComponent(algorithm)}&experiment=${encodeURIComponent(experiment)}&zone=${encodeURIComponent(zone)}&date=${encodeURIComponent(date)}`
        );
        if (!d.available) {
            status.innerHTML = ssMissingHtml(d);
            results.classList.add("hidden");
            return;
        }
        status.innerHTML = "";
        ssHist.result = d;
        ssHistRender(d);
    } catch (error) {
        status.innerHTML = ssErrorHtml(error);
        results.classList.add("hidden");
    }
}

function ssHistRender(d) {
    document.getElementById("ss-hist-results").classList.remove("hidden");
    const partitions = (s) =>
        ["train", "embargo", "val", "test"]
            .filter((name) => s.partitions[name])
            .map((name) => `${ssSplitBadge(name)} ${s.partitions[name]}`)
            .join(" &nbsp; ");

    document.getElementById("ss-hist-summary").innerHTML = ssTableHtml(
        ["Hedef", "Satır (gözlemli)", "MAE", "RMSE", "Günün veri bölümü (satır sayısı)"],
        SS_TARGETS.map((t) => {
            const s = d.summary[t.key];
            return s
                ? { cells: [ssEsc(t.label), `${s.rows} (${s.rows_with_actual})`, ssNum(s.mae, 3), ssNum(s.rmse, 3), partitions(s)] }
                : { cells: [ssEsc(t.label), "–", "–", "–", `<span class="ss-note">bu çıktı için model eğitilmemiş</span>`] };
        })
    );
    document.getElementById("ss-hist-note").textContent =
        `${d.label} • ${d.experiment === SS_COMBINED ? "birleşik model" : "bölgeye özel model"} • Bölge ${d.zone} • ${d.date}. ${d.note}`;

    SS_TARGETS.forEach((t) => {
        const info = d.targets[t.key];
        const meta = document.getElementById(`ss-hist-meta-${t.key}`);
        if (!info || !info.available) {
            meta.textContent = "Bu çıktı için eğitilmiş model yok.";
            if (typeof destroyChart === "function") destroyChart(`ss-hist-chart-${t.key}`);
            return;
        }
        const s = d.summary[t.key];
        meta.innerHTML = `${ssSplitBadge(s.dominant_split)} MAE ${ssNum(s.mae, 3)} • RMSE ${ssNum(s.rmse, 3)} • ${s.rows_with_actual}/${s.rows} gözlemli satır`;
        ssChart(`ss-hist-chart-${t.key}`, {
            type: "line",
            data: {
                labels: info.ts,
                datasets: [
                    { label: "Gözlenen", data: info.actual, borderColor: "#0f2234", borderWidth: 1.6, pointRadius: 0, tension: 0, spanGaps: false },
                    { label: "Tahmin", data: info.estimated, borderColor: "#e7298a", borderWidth: 1.6, pointRadius: 0, tension: 0 },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                interaction: { mode: "index", intersect: false },
                scales: {
                    x: { ticks: { maxTicksLimit: 8, autoSkip: true } },
                    y: { title: { display: true, text: t.unit ? `${t.short} (${t.unit})` : t.short } },
                },
            },
        });
    });
}

document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll("[data-hist-model]").forEach((btn) => {
        btn.addEventListener("click", () => ssHistSetModel(btn.dataset.histModel));
    });
    document.getElementById("ss-hist-zone")?.addEventListener("change", ssHistSyncDateRange);
    document.getElementById("ss-hist-run")?.addEventListener("click", ssHistRun);
});
