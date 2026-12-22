"""FedAvg simulation across telecom sites with non-IID KPI data.

Motivation: telecom operators / tower companies hold sensitive per-site
KPI data that cannot always be centralised (commercial, regulatory and
cross-operator constraints). Federated learning trains a shared anomaly
model while raw site data never leaves the site -- only model weights
are exchanged.

Implemented from scratch with NumPy (logistic regression + FedAvg) so
every step is inspectable. Data are SYNTHETIC: each site has its own
traffic level, KPI offsets and anomaly rate (non-IID), mimicking urban /
suburban / rural sites with different equipment ages.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

FEATURES = ["rsrp_dbm", "sinr_db", "throughput_mbps", "drop_rate_pct",
            "latency_ms", "cpu_util_pct", "temp_c", "power_kw"]
# Shared ground-truth anomaly direction in standardised space.
TRUE_W = np.array([-1.1, -1.3, -0.9, 1.5, 1.0, 0.7, 0.55, 0.35])


def _site_data(rng, n, offset, anomaly_rate, noise=1.0):
    X = rng.normal(0, noise, (n, len(FEATURES))) + offset
    # Centre on the site offset so the anomaly rate is roughly as
    # requested, while the shared direction TRUE_W is what models learn.
    logit = 0.75 * (X - offset) @ TRUE_W + np.log(anomaly_rate / (1 - anomaly_rate)) - 0.55
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    return X, y


def make_sites(n_sites: int = 10, seed: int = 42):
    """Non-IID sites: different offsets, sizes and anomaly rates."""
    rng = np.random.default_rng(seed)
    sites = []
    for s in range(n_sites):
        offset = rng.normal(0, 0.55, len(FEATURES))          # site character
        n = int(rng.integers(500, 1600))                      # site size
        rate = float(rng.uniform(0.05, 0.22))                 # label skew
        X, y = _site_data(rng, n, offset, rate)
        sites.append({"name": f"site_{s:02d}", "X": X, "y": y,
                      "offset": offset, "anomaly_rate": float(y.mean())})
    return sites


def make_test_set(n: int = 4000, seed: int = 7):
    """Held-out mixed population (fresh offsets = unseen-site generalisation)."""
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for _ in range(8):
        offset = rng.normal(0, 0.55, len(FEATURES))
        X, y = _site_data(rng, n // 8, offset, float(rng.uniform(0.05, 0.22)))
        Xs.append(X); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def _sgd(X, y, w, b, epochs=3, lr=0.08, l2=1e-3, rng=None):
    w, b = w.copy(), float(b)
    n = len(y)
    for _ in range(epochs):
        idx = rng.permutation(n) if rng is not None else np.arange(n)
        for i in range(0, n, 64):
            j = idx[i:i + 64]
            p = _sigmoid(X[j] @ w + b)
            g = (p - y[j]) / len(j)
            w -= lr * (X[j].T @ g + l2 * w)
            b -= lr * g.sum()
    return w, b


def evaluate(w, b, X, y) -> float:
    return float(roc_auc_score(y, _sigmoid(X @ w + b)))


def train_centralized(sites, Xte, yte, epochs=25, seed=42):
    """Upper bound: pool all raw data (what privacy rules may forbid)."""
    X = np.vstack([s["X"] for s in sites]); y = np.concatenate([s["y"] for s in sites])
    rng = np.random.default_rng(seed)
    w, b = _sgd(X, y, np.zeros(len(FEATURES)), 0.0, epochs=epochs, rng=rng)
    return w, b, evaluate(w, b, Xte, yte)


def train_local_only(sites, Xte, yte, seed=42):
    """Each site alone; report mean AUC of local models on the global test."""
    rng = np.random.default_rng(seed)
    aucs = []
    for s in sites:
        w, b = _sgd(s["X"], s["y"], np.zeros(len(FEATURES)), 0.0,
                    epochs=25, rng=rng)
        aucs.append(evaluate(w, b, Xte, yte))
    return aucs


def train_federated(sites, Xte, yte, rounds=30, local_epochs=3,
                    client_frac=0.7, seed=42):
    """FedAvg: server broadcasts weights, sites train locally on private
    data, server averages returned weights weighted by site size.
    Raw KPI rows never leave a site; only (w, b) vectors are exchanged.
    Returns (w, b, history) with per-round test AUC + communication cost.
    """
    rng = np.random.default_rng(seed)
    w, b = np.zeros(len(FEATURES)), 0.0
    history = []
    params_per_round = len(FEATURES) + 1
    for r in range(1, rounds + 1):
        k = max(1, int(round(client_frac * len(sites))))
        chosen = rng.choice(len(sites), k, replace=False)
        ws, bs, ns = [], [], []
        for c in chosen:
            s = sites[c]
            wc, bc = _sgd(s["X"], s["y"], w, b, epochs=local_epochs, rng=rng)
            ws.append(wc); bs.append(bc); ns.append(len(s["y"]))
        ns = np.array(ns, dtype=float)
        w = np.average(ws, axis=0, weights=ns)
        b = float(np.average(bs, weights=ns))
        history.append({
            "round": r, "test_auc": evaluate(w, b, Xte, yte),
            "clients": int(k),
            # float32 weights up + down per participating client
            "comm_kb_cumulative": round(r * k * params_per_round * 4 * 2 / 1024, 2),
        })
    return w, b, history
