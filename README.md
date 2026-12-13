# 🌱 Smart Irrigation System

A machine learning-based project that predicts **soil moisture levels 24 hours ahead** using historical soil, irrigation, and weather data.

The project aims to support more efficient water management through data analysis, predictive modeling, and an interactive web application.

## 🎯 Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Feature engineering
- Soil moisture prediction
- Machine learning model comparison
- Interactive web application
- Data visualization and model evaluation

## 🧠 Machine Learning Models

The project currently implements five regression algorithms:

- Linear Regression
- Decision Tree
- Random Forest
- Support Vector Regression (SVR)
- XGBoost

Models are evaluated across five experiments: Zone 1, Zone 2, Zone 4, Zone 5, and a Combined Model.

**Prediction Target:** `target_sm_24h_point`

**Evaluation Metrics:** MAE, MSE, RMSE, R²

## 📊 Dataset

**Dataset:** Soil Moisture, Irrigation Actuator and Weather Dataset — Multi-Sector Precision-Irrigation

- **Source:** Mendeley Data
- **License:** CC BY 4.0
- **Location:** Arnesano, Lecce, Italy
- **Year:** 2025
- **Active Records:** 45,950
- **Active Zones:** 1, 2, 4, 5

## 🛠️ Technologies

- **Language:** Python
- **Backend:** FastAPI
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Frontend:** HTML, CSS, JavaScript
- **Testing:** Pytest

## 📁 Project Structure

```text
smart-irrigation/
├── app/
│   ├── services/
│   ├── templates/
│   └── static/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── reports/
├── src/
│   ├── data/
│   └── models/
├── tests/
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
git clone https://github.com/ErbolZhanyshov/smart-irrigation.git
cd smart-irrigation

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## 🧪 Run Tests

```bash
python -m pytest -q
```

## 👨‍💻 Authors

- Erbol Zhanyshov
- Tangnur Amanzhan

---

*Smart Irrigation System — Machine Learning for Smarter Water Management.*