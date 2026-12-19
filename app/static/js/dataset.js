/* Akıllı Sulama Sistemi – Veri Seti ve Aktif Bölgeler İstemcisi */
const datasetState = {
    loaded: false,
};

async function initDatasetSection() {
    if (datasetState.loaded) return;
    const zonesGrid = document.getElementById("dataset-zones-grid");
    const kpiGrid = document.getElementById("dataset-kpi-grid");
    if (!zonesGrid) return;

    try {
        const [zRes, oRes] = await Promise.all([
            fetch("/api/historical/zones"),
            fetch("/api/eda/overview"),
        ]);
        if (!zRes.ok || !oRes.ok) throw new Error("Veri seti bilgileri alınamadı.");
        const zData = await zRes.json();
        const oData = await oRes.json();

        const zones = zData.zones || [];
        const totalRows = zones.reduce((acc, z) => acc + (z.row_count || 0), 0);

        if (kpiGrid) {
            kpiGrid.innerHTML = `
                <div class="kpi-card kpi-blue"><div class="kpi-value">${totalRows.toLocaleString("tr-TR")}</div><div class="kpi-label">Toplam Temiz Kayıt</div><div class="kpi-sub">10 dakikalık zaman serisi</div></div>
                <div class="kpi-card kpi-green"><div class="kpi-value">${zones.length} Bölge</div><div class="kpi-label">Aktif Sulama Sektörü</div><div class="kpi-sub">Bölge 3 arşivlenmiştir</div></div>
                <div class="kpi-card kpi-purple"><div class="kpi-value">${oData.total_columns || "-"}</div><div class="kpi-label">Özellik &amp; Kalite Sütunu</div><div class="kpi-sub">Toprak, Hava, Aktüatör, Bayraklar</div></div>
                <div class="kpi-card kpi-orange"><div class="kpi-value">Arnesano</div><div class="kpi-label">Lecce, İtalya</div><div class="kpi-sub">40.335° K, 17.997° D (33 m)</div></div>
            `;
        }

        zonesGrid.innerHTML = zones
            .map(
                (z) => `
                <div class="dataset-zone-card">
                    <h4>${z.label}</h4>
                    <p class="muted" style="margin-top:4px;">Kayıt Sayısı: <strong>${z.row_count.toLocaleString("tr-TR")}</strong></p>
                    <p class="muted">Tarih Aralığı: <strong>${z.min_date} – ${z.max_date}</strong></p>
                    <p class="muted">Varsayılan Ürün: <code>${z.default_crop}</code></p>
                </div>
            `
            )
            .join("");

        datasetState.loaded = true;
    } catch (err) {
        zonesGrid.innerHTML = `<div class="callout callout-warn">Veri seti bilgileri yüklenemedi (${err.message}).</div>`;
    }
}
