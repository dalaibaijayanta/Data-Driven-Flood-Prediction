# Data-Driven Multi-Station River Streamflow Forecasting and Flood Prediction Using Hybrid PSO-SVM

A multi-station hydrological river streamflow forecasting and flood prediction framework predicting 48-hour forward streamflow discharge (`+48H`). This project benchmarks **Hybrid Particle Swarm Optimization-tuned Support Vector Machines (PSO-SVM)** against **Backpropagation Neural Networks (BPNN)**, standalone **Support Vector Regression (SVR)**, and **Random Forest (RF)** using real-world sensor telemetry records across 8 river gauging stations.

---

## Enhanced model and demo

[RiverFlow full-stack dashboard, API and database instructions](APP.md).

See [DEMO.md](DEMO.md) for the separate leakage-aware training pipeline, synthetic dataset, reproducible evaluation and inference. The synthetic demonstration is not evidence of real flood forecasting performance.

---

## 📄 Project & Authors

> **Thesis Title:** *"Data-Driven Multi-Station River Streamflow Forecasting and Flood Prediction Using Hybrid Particle Swarm Optimization-Tuned Support Vector Machines (PSO-SVM)"*  
> **Institution:** C.V. Raman Global University, Bhubaneswar, Odisha  
> **Department:** Department of Computer Science and Engineering  
> **Authors:** Saumya Ranjan Satpathy (2301020207), Ashish Kumar Patra (2301020208), Sagar Pratap (2301020318), Baijayanta Dalai (2301020723)  
> **Project Supervisor:** Dr. Madhusmita Sahu  

---

## ⚡ Quick Start: One-Click Automated Run (Windows)

For Windows users, an automated batch runner **`run.bat`** is provided. It automatically checks your system environment, installs all necessary libraries, verifies dataset integrity, and executes the complete pipeline:

1. **Double-click `run.bat`** in the project folder (or run `.\run.bat` in Command Prompt / PowerShell).
2. The script will automatically:
   - Verify Python 3.9+ installation.
   - Create and activate an isolated virtual environment (`venv`).
   - Upgrade `pip` and install all required packages from `requirements.txt`.
   - Verify that `data/train.csv` and `test.csv` exist.
   - Execute the end-to-end pipeline (`run_pipeline.py`).
   - Save trained model weights, evaluation plots, and predictions.

---

## 💻 Manual Setup & Execution (Windows / Linux / macOS)

If you prefer to run the project manually or are on Linux / macOS, follow these steps:

### Prerequisites
- **Python 3.9+** (Python 3.10, 3.11, or 3.12 recommended)
- **Git**
- Minimum 4 GB RAM

### Step 1: Clone the Repository
```bash
git clone https://github.com/90tash/Data-Driven-Flood-Prediction.git
cd Data-Driven-Flood-Prediction
```

### Step 2: Create and Activate a Virtual Environment
- **On Windows (Command Prompt / PowerShell):**
  ```powershell
  python -m venv venv
  venv\Scripts\activate
  ```
- **On Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### Step 3: Install Required Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the Machine Learning Pipeline
To execute data preprocessing, 107-feature engineering, PSO hyperparameter optimization, model benchmarking, and figure generation:
```bash
python run_pipeline.py
```

### Step 5: (Optional) Explore Interactive Jupyter Notebook
To inspect exploratory data analysis and basin hydrodynamics interactively:
```bash
jupyter notebook notebooks/flood_prediction.ipynb
```

---

## 🗂️ Project Repository Structure

```text
Data-Driven-Flood-Prediction/
├── run.bat                              # One-click automated setup & execution script (Windows)
├── run_pipeline.py                      # Master end-to-end execution script
├── requirements.txt                     # Python dependencies
├── test.csv                             # Blind test sensor telemetry dataset (2,282 samples)
├── LICENSE                              # MIT License
├── README.md                            # Project documentation
├── data/
│   ├── .gitkeep
│   └── train.csv                        # Multi-station historical sensor telemetry (6,843 samples)
│
├── src/                                 # Modular production package
│   ├── __init__.py
│   ├── preprocessing.py                 # Temporal time-series imputation & IQR winsorization
│   ├── feature_engineering.py          # Lag momentum (delta_6h, delta_24h), historical summaries, network stats
│   ├── models.py                       # SVR, BPNN, Random Forest, and Particle Swarm Optimization logic
│   └── evaluation.py                   # RMSE, NSE, and R2 calculations + hydrograph and scatter plotters
│
├── models/                              # Saved model binaries
│   ├── .gitkeep
│   ├── bpnn.pkl
│   ├── svm.pkl
│   ├── svm_pso.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   └── model_metadata.json
│
├── results/                             # Output metrics comparison, predictions and plots
│   ├── .gitkeep
│   ├── metrics_comparison.csv          # Numeric validation benchmarks across models
│   ├── metrics_comparison.png          # Comparison bar charts
│   ├── hydrograph_pso_svm.png          # Observed vs. PSO-SVM simulated flood wave
│   ├── hydrograph_bpnn.png             # Observed vs. BPNN simulated flood wave
│   ├── scatter_comparison.png          # 1:1 scatter correlation plots
│   └── test_predictions.csv           # 2,282 blind predictions on test.csv
│
└── notebooks/
    └── flood_prediction.ipynb                  # Interactive basin exploratory analysis notebook
```

---

## 🌍 Dataset & Sensor Network

* **Telemetry Network**: 8 interconnected river hydrometric gauging stations: `CHSI2`, `NASI2`, `EADM7`, `SCLM7`, `CLKM7`, `VALI2`, `NAPM7`, `DLDI4`.
* **Dataset Partitions**: 6,843 historical training records partitioned chronologically (80% train: 5,474; 20% validation: 1,369) to eliminate lookahead data leakage; 2,282 unlabelled test rows.
* **Temporal Lag Architecture**: Sensor measurements at $t_0, t_{-6}, t_{-12}, t_{-18}, t_{-24}, t_{-36}, t_{-48}, t_{-60}$ hours.
* **Target Output**: Operational 48-hour forward streamflow forecast at the primary downstream outlet station (`CHSI2_48H__0`).

---

## 🔬 Methodology Overview

1. **Data Preprocessing & Robust Imputation**:
   - Sequential forward-fill (`ffill`) and backward-fill (`bfill`) preserving hydrodynamic temporal continuity, with median fallback.
   - Domain-bounded Winsorization to $[Q_1 - 2.0\cdot IQR, Q_3 + 2.0\cdot IQR]$ with physical non-negative discharge constraints.
   - `RobustScaler` fitted strictly on training data to prevent leakage.
2. **Feature Engineering (107 Continuous Predictors)**:
   - **Rate of Rise / Momentum**: $\Delta_{6h} = s_{t0} - s_{t-6}$ (flash flood wave tracking) and $\Delta_{24h} = s_{t0} - s_{t-24}$ (diurnal flood trends).
   - **Historical Dynamics**: Rolling window mean, maximum, and standard deviation across $t_0$ to $t_{-60h}$.
   - **Spatial Network Dynamics**: Cross-station basin-wide average, peak, and dispersion descriptors.
3. **Particle Swarm Optimization (PSO)**:
   - Population of 8 particles over 15 iterations optimizing SVR hyperparameters ($C \in [0.1, 50]$, $\gamma \in [10^{-4}, 10^{-1}]$, $\epsilon \in [10^{-3}, 10^0]$) against a 5-fold cross-validation objective.
   - Discovered optimal triplet: $C^* = 50.00$, $\gamma^* = 0.00233$, $\epsilon^* = 0.1917$.

---

## 📊 Benchmark Results (Chronological Validation Set)

| Model Name | RMSE ($m^3/s$) | Nash-Sutcliffe Efficiency (NSE) | $R^2$ Score | Key Characteristics |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest** | **4.0720** | **0.9958** | **0.9958** | Non-parametric piecewise ensemble baseline |
| **PSO-SVM Hybrid** | **7.7512** | **0.9848** | **0.9848** | Continuous RKHS kernel, physically smooth hydrograph |
| **BPNN (MLP Regressor)** | **8.7550** | **0.9806** | **0.9806** | Feedforward network ($107 \rightarrow 64 \rightarrow 32 \rightarrow 1$) |
| **Standalone SVR** | **10.6992** | **0.9710** | **0.9710** | Default baseline ($C=10.0, \gamma=0.01$) |

> **Key Optimization Gain:** Hybrid PSO-SVM achieves a **27.55% reduction in RMSE** over standalone SVR ($10.6992 \rightarrow 7.7512$) and reduces peak flood crest error by **62.8%**, capturing rising limbs without phase lag.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
