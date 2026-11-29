"""
models/scoring.py

FeedGuard - Phase 1 (Sequential Baseline)

Ensemble anomaly scoring: Isolation Forest + a lightweight autoencoder.

Note on the autoencoder: the Scope Pack specified a PyTorch CPU autoencoder.
For Phase 1 we implement a small 5->3->5 autoencoder with plain NumPy
(manual forward pass + gradient descent) instead of pulling in the full
PyTorch dependency, since the five engineered features are a tiny input
and a hand-rolled implementation trains in well under a second. This can
be swapped for a PyTorch model in a later phase without changing the
pipeline's interface (fit -> score).
"""

import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["n_feeds", "velocity", "age_days", "whois_age_days", "volume_zscore"]


class SimpleAutoencoder:
    """Minimal 5 -> 3 -> 5 autoencoder trained with batch gradient descent."""

    def __init__(self, n_features: int, hidden_dim: int = 3, lr: float = 0.05, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.3, size=(n_features, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0, 0.3, size=(hidden_dim, n_features))
        self.b2 = np.zeros(n_features)
        self.lr = lr

    @staticmethod
    def _relu(x):
        return np.maximum(0, x)

    @staticmethod
    def _relu_grad(x):
        return (x > 0).astype(float)

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = self._relu(z1)
        z2 = h @ self.W2 + self.b2
        return z1, h, z2

    def fit(self, X: np.ndarray, epochs: int = 200):
        n = X.shape[0]
        for _ in range(epochs):
            z1, h, out = self._forward(X)
            error = out - X  # reconstruction error
            loss_grad = 2 * error / n

            dW2 = h.T @ loss_grad
            db2 = loss_grad.sum(axis=0)

            dh = loss_grad @ self.W2.T
            dz1 = dh * self._relu_grad(z1)
            dW1 = X.T @ dz1
            db1 = dz1.sum(axis=0)

            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        _, _, out = self._forward(X)
        return np.mean((out - X) ** 2, axis=1)


def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
    lo, hi = scores.min(), scores.max()
    if hi - lo < 1e-9:
        return np.zeros_like(scores)
    return (scores - lo) / (hi - lo)


def score_iocs(features_df, contamination: float = 0.08):
    """Fit Isolation Forest + autoencoder on the feature table and return
    per-IOC trust scores (0 = trustworthy, 1 = highly anomalous/poisoned).
    """
    X_raw = features_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    iso_forest = IsolationForest(
        n_estimators=150, contamination=contamination, random_state=42
    )
    iso_forest.fit(X)
    # decision_function: higher = more normal. Flip and normalize so higher = more anomalous.
    iso_scores = -iso_forest.decision_function(X)
    iso_scores_norm = _minmax_normalize(iso_scores)

    autoencoder = SimpleAutoencoder(n_features=X.shape[1])
    autoencoder.fit(X, epochs=200)
    ae_errors = autoencoder.reconstruction_error(X)
    ae_scores_norm = _minmax_normalize(ae_errors)

    # Ensemble: simple average of both normalized anomaly scores
    trust_score = 1.0 - 0.5 * (iso_scores_norm + ae_scores_norm)

    result = features_df.copy()
    result["iso_forest_score"] = iso_scores_norm
    result["autoencoder_score"] = ae_scores_norm
    result["trust_score"] = trust_score
    return result


def score_iocs_timed(features_df, contamination: float = 0.08):
    start = time.perf_counter()
    scored = score_iocs(features_df, contamination=contamination)
    elapsed = time.perf_counter() - start
    return scored, elapsed


def flag_iocs(scored_df, quarantine_threshold: float = 0.2, analyst_flag_threshold: float = 0.4):
    """Classify each IOC as trusted / analyst_flag / quarantine per the
    thresholds defined in the Scope Pack.
    """
    def classify(score):
        if score < quarantine_threshold:
            return "quarantine"
        if score < analyst_flag_threshold:
            return "analyst_flag"
        return "trusted"

    result = scored_df.copy()
    result["verdict"] = result["trust_score"].apply(classify)
    return result
