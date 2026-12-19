/* Akıllı Sulama Sistemi – Proje Anlatımı ve Sunum İstemcisi */
const presentationState = {
    initialized: false,
    chart: null,
};

function initPresentationSection() {
    if (presentationState.initialized) return;
    presentationState.initialized = true;

    document.querySelectorAll(".pres-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
            const target = btn.dataset.presTab;
            document.querySelectorAll(".pres-tab").forEach((b) => b.classList.toggle("active", b === btn));
            document.querySelectorAll(".pres-panel").forEach((p) => {
                p.classList.toggle("hidden", p.id !== `pres-panel-${target}`);
            });
            if (target === "ml") renderPresentationMlChart();
        });
    });
}

function renderPresentationMlChart() {
    if (typeof Chart === "undefined") return;
    const canvas = document.getElementById("chart-pres-ml-mae");
    if (!canvas) return;
    if (presentationState.chart) {
        presentationState.chart.destroy();
    }
    presentationState.chart = new Chart(canvas, {
        type: "bar",
        data: {
            labels: ["CatBoost", "XGBoost", "Random Forest", "Decision Tree", "SVR", "LSTM", "Linear Regression"],
            datasets: [
                {
                    label: "Doğrulama MAE (%) — Ortak Örnekler (n=4.968)",
                    data: [3.0393, 3.1645, 3.5283, 3.5326, 3.8648, 4.9087, 5.2733],
                    backgroundColor: ["#16a34a", "#2563eb", "#0ea5e9", "#8b5cf6", "#f59e0b", "#ec4899", "#64748b"],
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: true, title: { display: true, text: "MAE (%)" } } },
        },
    });
}
