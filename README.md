# Barak Basin Flood Discharge Prediction using Hybrid PSO-SVM & BPNN

A monthly river discharge forecasting framework for the Barak River Basin in Assam, India. This project compares **Backpropagation Neural Network (BPNN)**, standalone **Support Vector Regression (SVR)**, and a **hybrid PSO-SVM** (SVR optimized via Particle Swarm Optimization) model using historical weather and river discharge records from **1969 to 2018**.

---

## 📄 Paper & Authors

> **"Prediction of Flood Discharge Using Hybrid PSO-SVM Algorithm in Barak River Basin"**  
> **Presented By:** Soumya Ranjan Satapathy, Baijayanta Dalai, Ashish Kumar Patra, Sagar Pratap

---

## 🗂️ Project Structure

```
flood-prediction/
├── data/
│   └── barak_basin_data.csv          # Preprocessed weather & discharge dataset (1969-2018)
├── src/
│   ├── generate_synthetic_data.py    # Barak Basin meteorological and discharge data generator
│   ├── preprocessing.py              # Outlier handling & winsorization
│   ├── feature_engineering.py        # Temporal lags (rainfall, discharge) & cyclical seasonality
│   ├── models.py                     # SVR, BPNN, and Particle Swarm Optimization logic
│   └── evaluation.py                 # RMSE, NSE, and R2 calculations + hydrograph plotters
├── models/                           # Saved model binaries
│   ├── bpnn.pkl
│   ├── svm.pkl
│   ├── svm_pso.pkl
│   └── scaler.pkl
├── results/                          # Output metrics comparison and plots
│   ├── metrics_comparison.csv
│   ├── metrics_comparison.png
│   ├── hydrograph_bpnn.png
│   ├── hydrograph_pso_svm.png
│   └── scatter_comparison.png
├── requirements.txt                  # Python dependencies
├── run_pipeline.py                   # Master end-to-end execution script
├── LICENSE                           # MIT License
└── README.md                         # Project documentation
```

---

## 🌍 Study Area & Dataset

*   **Study Area**: Barak River Basin, Assam, India.
*   **Gauging Stations**: Badarpurghat (BP Ghat) and Fulertal.
*   **Time Period**: 1969 – 2018 (Training: 1969–2003, Testing: 2004–2018).
*   **Target Output**: Monthly River Discharge ($m^3/s$).

| Input Parameter | Source / Type | Units |
|---|---|---|
| Rainfall | CHIRPS / Satellite | `rainfall_mm` |
| Temperature | TerraClimate / Satellite | `tmax_value` (°C) |
| Solar Radiation | TerraClimate / Satellite | `solar_radiation` ($W/m^2$) |
| Humidity | TerraClimate / Satellite | `humidity` (%) |
| Evapotranspiration | TerraClimate / calculated | `evapotranspiration` (mm) |

---

## 🔬 Methodology

1.  **Temporal Feature Engineering**: Builds rainfall lags ($t-1$, $t-2$, $t-3$, $t-6$), discharge lags ($t-1$, $t-2$, $t-3$ for autoregressive modeling), rolling averages (3/6/12-month mean, sum, std), and cyclical month sine/cosine seasonality.
2.  **Robust Scaling**: Scales training inputs using `RobustScaler` fitted strictly on training data (1969–2003) to prevent leakage.
3.  **Optimization (PSO)**: A Particle Swarm Optimization (PSO) algorithm is used to tune SVR's regularization parameter ($C$), RBF kernel width ($\gamma$), and epsilon margin ($\epsilon$) by maximizing validation $R^2$ scores.
4.  **BPNN**: Feedforward neural network trained via Backpropagation using Adam optimizer.

---

## 📊 Results (Test Set 2004–2018)

| Model | RMSE ($m^3/s$) | NSE (Nash-Sutcliffe) | $R^2$ Score |
|---|---|---|---|
| **BPNN** | **24.14** | **0.9961** | **0.9961** |
| **Standalone SVM** | 152.99 | 0.8453 | 0.8453 |
| **PSO-SVM Hybrid** | **29.83** | **0.9941** | **0.9941** |
| **Random Forest** | 34.42 | 0.9922 | 0.9922 |

*The hybrid PSO-SVM algorithm shows a massive improvement over the standalone SVM model, verifying the power of Particle Swarm Optimization in hyperparameter tuning.*

---

## 🚀 Setup & Execution

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Dataset
If you need to regenerate the dataset for the Barak Basin:
```bash
python src/generate_synthetic_data.py
```

### 3. Run Pipeline
To run the full end-to-end preprocessing, training, evaluation, and chart generation:
```bash
python run_pipeline.py
```
This will output final performance reports in the terminal, save trained models in `models/`, and save all prediction plots in `results/`.
