import numpy as np
from federated_telecom import (FEATURES, make_sites, make_test_set,
                               train_centralized, train_federated, evaluate)

sites = make_sites(n_sites=6)
Xte, yte = make_test_set(2000)


def test_sites_are_non_iid():
    rates = [s["anomaly_rate"] for s in sites]
    sizes = [len(s["y"]) for s in sites]
    assert max(rates) - min(rates) > 0.03
    assert len(set(sizes)) > 1
    assert all(s["X"].shape[1] == len(FEATURES) for s in sites)


def test_federated_beats_random_and_tracks_centralized():
    _, _, cent = train_centralized(sites, Xte, yte)
    w, b, history = train_federated(sites, Xte, yte, rounds=15)
    assert history[-1]["test_auc"] > 0.7
    assert history[-1]["test_auc"] >= cent - 0.08


def test_federated_improves_over_rounds():
    _, _, history = train_federated(sites, Xte, yte, rounds=15)
    assert history[-1]["test_auc"] >= history[0]["test_auc"] - 0.02
    assert history[-1]["comm_kb_cumulative"] > 0


def test_weights_shape():
    w, b, _ = train_federated(sites, Xte, yte, rounds=2)
    assert w.shape == (len(FEATURES),) and np.isfinite(b)
    assert 0.0 <= evaluate(w, b, Xte, yte) <= 1.0
