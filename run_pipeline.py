"""
run_pipeline.py
================
Full end-to-end pipeline for Barak River Basin monthly flood discharge prediction.
Runs preprocessing, feature engineering, model training (BPNN, SVM, SVR-PSO), 
evaluation, and generates comparison plots.
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import custom modules
from src.preprocessing import preprocess_pipeline
from src.feature_engineering import create_temporal_features, impute_temporal_features, create_spatial_features
from src.models import train_random_forest, train_svm_pso, train_bpnn
from src.evaluation import temporal_train_test_split, compute_metrics, print_report, plot_hydrograph, plot_scatter_comparison, plot_metrics_bar

def main():
    print("=" * 70)
    print("      BARAK BASIN FLOOD DISCHARGE REGRESSION PIPELINE (1969-2018)      ")
    print("=" * 70)
    
    # Paths
    data_path = "data/barak_basin_data.csv"
    models_dir = "models"
    results_dir = "results"
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # ── 1. Load and Preprocess Data ──
    print("\n[Step 1] Preprocessing data...")
    df_clean = preprocess_pipeline(data_path)
    
    # ── 2. Feature Engineering ──
    print("\n[Step 2] Feature engineering...")
    df_features = create_temporal_features(df_clean)
    df_features = impute_temporal_features(df_features)
    df_features = create_spatial_features(df_features) # Mock spatial features for compatibility
    
    # Define Target and Predictors
    y = df_features["discharge_m3s"]
    
    # Drop non-feature columns
    cols_to_drop = [
        "HYBAS_ID", "year", "month", "discharge_m3s", "year_month",
        "latitude", "longitude"
    ]
    # Drop any string or category column
    X = df_features.drop(columns=cols_to_drop, errors="ignore")
    X = X.select_dtypes(include=[np.number])
    
    print(f"Features dimension: {X.shape[1]} features selected.")
    print("Predictor features:", list(X.columns))
    
    # ── 3. Train-Test Split (1969-2003 Train, 2004-2018 Test) ──
    print("\n[Step 3] Splitting data into Training (1969-2003) and Testing (2004-2018)...")
    X_train, X_test, y_train, y_test, X_train_s, X_test_s, scaler = temporal_train_test_split(
        df_features, X, y, train_end_year=2003
    )
    
    # Save Scaler
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    print(f"Scaler saved to {models_dir}/scaler.pkl")
    
    # ── 4. Model Training and Predictions ──
    
    # A. BPNN Regressor
    print("\n[Step 4A] Training Backpropagation Neural Network (BPNN)...")
    bpnn_model, bpnn_preds = train_bpnn(X_train_s, y_train, X_test_s)
    joblib.dump(bpnn_model, os.path.join(models_dir, "bpnn.pkl"))
    print("BPNN training complete.")
    
    # B. Standalone SVM (SVR with default tuning params)
    print("\n[Step 4B] Training Standalone SVM (SVR)...")
    from sklearn.svm import SVR
    svm_model = SVR(kernel="rbf", C=10.0, gamma=0.01)
    svm_model.fit(X_train_s, y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel())
    svm_preds = svm_model.predict(X_test_s)
    joblib.dump(svm_model, os.path.join(models_dir, "svm.pkl"))
    print("Standalone SVM training complete.")
    
    # C. SVR-PSO (Support Vector Regression optimized by PSO)
    print("\n[Step 4C] Training SVR-PSO (Optimized SVR parameters via Particle Swarm Optimization)...")
    # Using small particle swarm sizes for quick demonstration (8 particles, 15 iterations)
    svr_pso_model, pso_preds = train_svm_pso(
        X_train_s, y_train, X_test_s, n_particles=8, n_iterations=15
    )
    joblib.dump(svr_pso_model, os.path.join(models_dir, "svm_pso.pkl"))
    print("SVR-PSO training complete.")
    
    # D. Random Forest (RF)
    print("\n[Step 4D] Training Random Forest Regressor...")
    rf_model, rf_preds = train_random_forest(X_train_s, y_train, X_test_s)
    joblib.dump(rf_model, os.path.join(models_dir, "random_forest.pkl"))
    print("Random Forest training complete.")
    
    # ── 5. Evaluation and Performance Reports ──
    print("\n[Step 5] Evaluating models on Test set (2004-2018)...")
    
    print_report(y_test, bpnn_preds, label="BPNN MODEL PERFORMANCE")
    print_report(y_test, svm_preds, label="STANDALONE SVM PERFORMANCE")
    print_report(y_test, pso_preds, label="PSO-SVM HYBRID PERFORMANCE")
    print_report(y_test, rf_preds, label="RANDOM FOREST PERFORMANCE")
    
    # Compile Metrics
    metrics_bpnn = compute_metrics(y_test, bpnn_preds, model_name="BPNN", split_name="Test")
    metrics_svm = compute_metrics(y_test, svm_preds, model_name="SVM", split_name="Test")
    metrics_pso = compute_metrics(y_test, pso_preds, model_name="PSO-SVM", split_name="Test")
    metrics_rf = compute_metrics(y_test, rf_preds, model_name="RandomForest", split_name="Test")
    
    summary_df = pd.concat([metrics_bpnn, metrics_svm, metrics_pso, metrics_rf], ignore_index=True)
    summary_df.to_csv(os.path.join(results_dir, "metrics_comparison.csv"), index=False)
    print(f"\nSaved metrics summary to {results_dir}/metrics_comparison.csv")
    print(summary_df[["model", "rmse", "nse", "r2"]])
    
    # ── 6. Generating Visualizations ──
    print("\n[Step 6] Generating visual plots in results/ directory...")
    
    # 1. Comparison Bar Chart (R2 & NSE)
    plot_metrics_bar(summary_df, save_path=os.path.join(results_dir, "metrics_comparison.png"))
    
    # 2. Hydrographs (Time Series Overlay - Observed vs Simulated)
    plot_hydrograph(y_test, pso_preds, title="Barak River Hydrograph: Observed vs PSO-SVM Simulated (2004-2018)", 
                    save_path=os.path.join(results_dir, "hydrograph_pso_svm.png"))
    
    plot_hydrograph(y_test, bpnn_preds, title="Barak River Hydrograph: Observed vs BPNN Simulated (2004-2018)", 
                    save_path=os.path.join(results_dir, "hydrograph_bpnn.png"))
    
    # 3. Scatter Plots (Observed vs Predicted)
    results_scatter = {
        "BPNN Model": (y_test, bpnn_preds),
        "Standalone SVM": (y_test, svm_preds),
        "PSO-SVM Hybrid": (y_test, pso_preds),
        "Random Forest": (y_test, rf_preds)
    }
    plot_scatter_comparison(results_scatter, title="Observed vs Predicted Discharge (m³/s) Scatter Plot",
                            save_path=os.path.join(results_dir, "scatter_comparison.png"))
    
    print("\n" + "=" * 70)
    print("      PIPELINE COMPLETED SUCCESSFULLY! Check 'results/' for plots.      ")
    print("=" * 70)

if __name__ == "__main__":
    main()
