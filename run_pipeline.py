"""
run_pipeline.py
================
Full end-to-end pipeline for hydrological river flood forecasting.
Runs preprocessing, feature engineering, model training (BPNN, SVM, SVR-PSO, RF), 
evaluation, and generates comparison plots on real sensor telemetry.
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
    print("   HYDROLOGICAL RIVER TELEMETRY FLOOD FORECASTING PIPELINE (+48H)    ")
    print("=" * 70)
    
    # Paths
    train_path = "data/train.csv"
    test_path = "test.csv"
    models_dir = "models"
    results_dir = "results"
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    
    # Target definition (Predicting 48-hour forward streamflow for primary gauge)
    target_col = "CHSI2_48H__0"
    all_targets = [
        "CHSI2_48H__0", "NASI2_48H__0", "EADM7_48H__0", "SCLM7_48H__0",
        "CLKM7_48H__0", "VALI2_48H__0", "NAPM7_48H__0", "DLDI4_48H__0"
    ]
    
    # ── 1. Load and Preprocess Data ──
    print(f"\n[Step 1] Preprocessing training data from {train_path}...")
    df_clean = preprocess_pipeline(train_path)
    
    # ── 2. Feature Engineering ──
    print("\n[Step 2] Engineering temporal lag momentum and network dynamics...")
    df_features = create_temporal_features(df_clean)
    df_features = create_spatial_features(df_features)
    df_features = impute_temporal_features(df_features)
    
    # Define Target and Predictors
    y = df_features[target_col]
    
    # Drop all future target columns and metadata to prevent data leakage
    cols_to_drop = all_targets + ["id"]
    X = df_features.drop(columns=cols_to_drop, errors="ignore")
    X = X.select_dtypes(include=[np.number])
    feature_names = list(X.columns)
    
    print(f"Features dimension: {X.shape[1]} features extracted.")
    print(f"Target selected: {target_col}")
    
    # ── 3. Train-Validation Split (Chronological Sequential Split) ──
    print("\n[Step 3] Splitting data chronologically (80% Train, 20% Validation)...")
    X_train, X_val, y_train, y_val, X_train_s, X_val_s, scaler = temporal_train_test_split(
        df_features, X, y, train_ratio=0.8
    )
    
    # Save Scaler
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    print(f"Scaler saved to {models_dir}/scaler.pkl")
    
    # ── 4. Model Training and Predictions ──
    
    # A. BPNN Regressor
    print("\n[Step 4A] Training Backpropagation Neural Network (BPNN)...")
    bpnn_model, bpnn_preds = train_bpnn(X_train_s, y_train, X_val_s)
    joblib.dump(bpnn_model, os.path.join(models_dir, "bpnn.pkl"))
    print("BPNN training complete.")
    
    # B. Standalone SVM (SVR with baseline parameters)
    print("\n[Step 4B] Training Standalone SVM (SVR)...")
    from sklearn.svm import SVR
    svm_model = SVR(kernel="rbf", C=10.0, gamma=0.01)
    svm_model.fit(X_train_s, y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel())
    svm_preds = svm_model.predict(X_val_s)
    joblib.dump(svm_model, os.path.join(models_dir, "svm.pkl"))
    print("Standalone SVM training complete.")
    
    # C. SVR-PSO (Support Vector Regression optimized by PSO)
    print("\n[Step 4C] Training SVR-PSO (Optimized SVR parameters via Particle Swarm Optimization)...")
    svr_pso_model, pso_preds = train_svm_pso(
        X_train_s, y_train, X_val_s, n_particles=8, n_iterations=15
    )
    joblib.dump(svr_pso_model, os.path.join(models_dir, "svm_pso.pkl"))
    print("SVR-PSO training complete.")
    
    # D. Random Forest (RF)
    print("\n[Step 4D] Training Random Forest Regressor...")
    rf_model, rf_preds = train_random_forest(X_train_s, y_train, X_val_s)
    joblib.dump(rf_model, os.path.join(models_dir, "random_forest.pkl"))
    print("Random Forest training complete.")
    
    # ── 5. Evaluation and Performance Reports ──
    print("\n[Step 5] Evaluating models on Validation set...")
    
    print_report(y_val, bpnn_preds, label="BPNN MODEL PERFORMANCE")
    print_report(y_val, svm_preds, label="STANDALONE SVM PERFORMANCE")
    print_report(y_val, pso_preds, label="PSO-SVM HYBRID PERFORMANCE")
    print_report(y_val, rf_preds, label="RANDOM FOREST PERFORMANCE")
    
    # Compile Metrics
    metrics_bpnn = compute_metrics(y_val, bpnn_preds, model_name="BPNN", split_name="Validation")
    metrics_svm = compute_metrics(y_val, svm_preds, model_name="SVM", split_name="Validation")
    metrics_pso = compute_metrics(y_val, pso_preds, model_name="PSO-SVM", split_name="Validation")
    metrics_rf = compute_metrics(y_val, rf_preds, model_name="RandomForest", split_name="Validation")
    
    summary_df = pd.concat([metrics_bpnn, metrics_svm, metrics_pso, metrics_rf], ignore_index=True)
    summary_df.to_csv(os.path.join(results_dir, "metrics_comparison.csv"), index=False)
    print(f"\nSaved metrics summary to {results_dir}/metrics_comparison.csv")
    print(summary_df[["model", "rmse", "nse", "r2"]])
    
    # ── 6. Generating Visualizations ──
    print("\n[Step 6] Generating visual plots in results/ directory...")
    
    # 1. Comparison Bar Chart (R2 & NSE)
    plot_metrics_bar(summary_df, save_path=os.path.join(results_dir, "metrics_comparison.png"))
    
    # 2. Hydrographs (Time Series Overlay - Observed vs Simulated)
    plot_hydrograph(y_val, pso_preds, title=f"River Hydrograph: Observed vs PSO-SVM Simulated (+48H {target_col})", 
                    save_path=os.path.join(results_dir, "hydrograph_pso_svm.png"))
    
    plot_hydrograph(y_val, bpnn_preds, title=f"River Hydrograph: Observed vs BPNN Simulated (+48H {target_col})", 
                    save_path=os.path.join(results_dir, "hydrograph_bpnn.png"))
    
    # 3. Scatter Plots (Observed vs Predicted)
    results_scatter = {
        "BPNN Model": (y_val, bpnn_preds),
        "Standalone SVM": (y_val, svm_preds),
        "PSO-SVM Hybrid": (y_val, pso_preds),
        "Random Forest": (y_val, rf_preds)
    }
    plot_scatter_comparison(results_scatter, title=f"Observed vs Predicted Streamflow ({target_col}) Scatter Plot",
                            save_path=os.path.join(results_dir, "scatter_comparison.png"))
    
    # ── 7. Generate Predictions on Blind Test Set (test.csv) ──
    if os.path.exists(test_path):
        print(f"\n[Step 7] Generating test predictions on {test_path}...")
        df_test_raw = preprocess_pipeline(test_path)
        df_test_feat = create_temporal_features(df_test_raw)
        df_test_feat = create_spatial_features(df_test_feat)
        df_test_feat = impute_temporal_features(df_test_feat)
        
        # Ensure exact same feature alignment
        X_test_blind = df_test_feat[feature_names]
        X_test_blind_s = scaler.transform(X_test_blind)
        
        test_preds = svr_pso_model.predict(X_test_blind_s)
        
        submission_df = pd.DataFrame({
            "id": df_test_raw["id"] if "id" in df_test_raw.columns else np.arange(len(test_preds)),
            f"predicted_{target_col}": test_preds
        })
        pred_path = os.path.join(results_dir, "test_predictions.csv")
        submission_df.to_csv(pred_path, index=False)
        print(f"Saved {len(submission_df):,} test predictions to {pred_path}")
    
    print("\n" + "=" * 70)
    print("      PIPELINE COMPLETED SUCCESSFULLY! Check 'results/' for outputs.     ")
    print("=" * 70)

if __name__ == "__main__":
    main()
