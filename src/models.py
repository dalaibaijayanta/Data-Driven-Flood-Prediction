"""
models.py
=========
Random Forest, SVR-PSO, and BPNN model training for Barak Basin monthly
river discharge forecasting (Regression).
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error
import warnings
warnings.filterwarnings("ignore")


# ── Random Forest Regressor ───────────────────────────────────────────────────

def build_random_forest(**kwargs) -> RandomForestRegressor:
    """
    Instantiate the Random Forest Regressor.
    """
    defaults = dict(
        n_estimators=150,
        max_depth=10,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    defaults.update(kwargs)
    return RandomForestRegressor(**defaults)


def train_random_forest(X_train: np.ndarray,
                        y_train: np.ndarray,
                        X_test: np.ndarray):
    """
    Fit Random Forest Regressor and return (model, predictions).
    """
    model = build_random_forest()
    # Flatten y_train if needed
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()
    model.fit(X_train, y_tr)
    preds = model.predict(X_test)
    return model, preds


# ── BPNN (Backpropagation Neural Network) Regressor ──────────────────────────

def build_bpnn(**kwargs) -> MLPRegressor:
    """
    Instantiate a feedforward Backpropagation Neural Network (MLPRegressor).
    """
    defaults = dict(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.01,
        max_iter=1500,
        random_state=42,
    )
    defaults.update(kwargs)
    return MLPRegressor(**defaults)


def train_bpnn(X_train: np.ndarray,
               y_train: np.ndarray,
               X_test: np.ndarray):
    """
    Fit BPNN and return (model, predictions).
    """
    model = build_bpnn()
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()
    model.fit(X_train, y_tr)
    preds = model.predict(X_test)
    return model, preds


# ── Particle Swarm Optimization (PSO) ─────────────────────────────────────────

class Particle:
    """Single PSO particle."""

    def __init__(self, bounds: list):
        self.position      = np.array([np.random.uniform(lo, hi) for lo, hi in bounds])
        self.velocity      = np.random.uniform(-1, 1, len(bounds))
        self.best_position = self.position.copy()
        self.best_score    = -np.inf


class PSO:
    """
    Particle Swarm Optimizer.
    """

    def __init__(self, n_particles: int, bounds: list, n_iterations: int,
                 w: float = 0.7, c1: float = 1.5, c2: float = 1.5):
        self.particles   = [Particle(bounds) for _ in range(n_particles)]
        self.bounds      = bounds
        self.n_iter      = n_iterations
        self.w, self.c1, self.c2 = w, c1, c2
        self.gbest_pos   = None
        self.gbest_score = -np.inf

    def optimize(self, objective_fn, verbose: bool = True):
        """
        Run the PSO loop to MAXIMIZE the objective_fn.
        """
        for it in range(self.n_iter):
            for p in self.particles:
                score = objective_fn(p.position)
                if score > p.best_score:
                    p.best_score    = score
                    p.best_position = p.position.copy()
                if score > self.gbest_score:
                    self.gbest_score = score
                    self.gbest_pos   = p.position.copy()

            for p in self.particles:
                r1, r2     = np.random.random(2)
                cognitive  = self.c1 * r1 * (p.best_position - p.position)
                social     = self.c2 * r2 * (self.gbest_pos   - p.position)
                p.velocity = self.w * p.velocity + cognitive + social
                p.position = p.position + p.velocity
                for i, (lo, hi) in enumerate(self.bounds):
                    p.position[i] = np.clip(p.position[i], lo, hi)

            if verbose and (it + 1) % 5 == 0:
                print(f"  [PSO] iter {it+1}/{self.n_iter} | best Validation R2={self.gbest_score:.4f}")

        return self.gbest_pos, self.gbest_score


# ── SVR-PSO (Support Vector Regression with PSO) ──────────────────────────────

def train_svm_pso(X_train: np.ndarray,
                  y_train: np.ndarray,
                  X_test: np.ndarray,
                  n_particles: int = 8,
                  n_iterations: int = 15,
                  max_subsample: int = 2000,
                  verbose: bool = True):
    """
    Tune SVR hyperparameters (C, gamma, epsilon) using PSO,
    then fit a final SVR model on the full training set.

    PSO Search space:
    C       : [0.1, 50.0]
    gamma   : 10^[-4, -1]
    epsilon : 10^[-3, 0]
    """
    y_tr = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()

    # Objective function to maximize (using R2 score on a validation split)
    def objective(params):
        C, log_gamma, log_epsilon = params
        gamma = 10 ** log_gamma
        epsilon = 10 ** log_epsilon
        
        svr = SVR(kernel="rbf", C=C, gamma=gamma, epsilon=epsilon)
        
        # Split train data into validation split (80% train, 20% validation)
        split_idx = int(len(X_train) * 0.8)
        
        # Fit on train split
        svr.fit(X_train[:split_idx], y_tr[:split_idx])
        # Validate on validation split
        y_val_pred = svr.predict(X_train[split_idx:])
        val_score = r2_score(y_tr[split_idx:], y_val_pred)
        
        return val_score if not np.isnan(val_score) else -999.0

    # Bounds for: C, log10(gamma), log10(epsilon)
    bounds = [(0.1, 50.0), (-4, -1), (-3, 0)]

    if verbose:
        print("[SVR-PSO] Starting PSO hyperparameter search ...")

    pso = PSO(n_particles=n_particles, bounds=bounds, n_iterations=n_iterations)
    best_params, best_r2 = pso.optimize(objective, verbose=verbose)

    best_C = best_params[0]
    best_gamma = 10 ** best_params[1]
    best_epsilon = 10 ** best_params[2]

    if verbose:
        print(f"[SVR-PSO] Best params found -> C={best_C:.3f}, gamma={best_gamma:.5f}, "
              f"epsilon={best_epsilon:.5f} | Val R2={best_r2:.4f}")

    # Re-train SVR on full training set
    model = SVR(kernel="rbf", C=best_C, gamma=best_gamma, epsilon=best_epsilon)
    model.fit(X_train, y_tr)
    preds = model.predict(X_test)
    
    return model, preds


# ── Threshold Selection (Mocked for regression compatibility) ──────────────────

def choose_threshold(y_true: np.ndarray,
                     y_pred: np.ndarray,
                     target_max_acc: float = 0.90,
                     n_thresholds: int = 17) -> tuple:
    """
    Mocked for regression. Instead of thresholding, returns a default tuple.
    """
    # Calculate dummy stats to satisfy notebook calls
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    stats = {"accuracy": r2, "precision": rmse, "recall": r2, "f1": r2}
    return 0.5, stats
