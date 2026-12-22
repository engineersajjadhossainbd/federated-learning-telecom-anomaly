"""Compare local-only vs federated (FedAvg) vs centralized training."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from federated_telecom import (make_sites, make_test_set, train_centralized,
                               train_federated, train_local_only)

ROOT = os.path.join(os.path.dirname(__file__), "..")
sites = make_sites(n_sites=10)
Xte, yte = make_test_set()
print("Sites (non-IID):")
for s in sites:
    print(f"  {s['name']}: n={len(s['y']):5d}  anomaly rate={s['anomaly_rate']:.3f}")
total_rows = sum(len(s["y"]) for s in sites)
print(f"Total private rows across sites: {total_rows} (never centralised in FL)")

local_aucs = train_local_only(sites, Xte, yte)
_, _, cent_auc = train_centralized(sites, Xte, yte)
_, _, history = train_federated(sites, Xte, yte, rounds=30)
fed_auc = history[-1]["test_auc"]
print(f"\nLocal-only   mean AUC: {np.mean(local_aucs):.3f} "
      f"(min {min(local_aucs):.3f}, max {max(local_aucs):.3f})")
print(f"Federated    AUC after 30 rounds: {fed_auc:.3f}")
print(f"Centralized  AUC (privacy-violating upper bound): {cent_auc:.3f}")
print(f"FL gap to centralized: {cent_auc - fed_auc:+.3f} AUC; "
      f"communication: {history[-1]['comm_kb_cumulative']} KB total "
      f"vs ~{total_rows * 8 * 4 / 1024:.0f} KB of raw float32 KPI rows")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
r = [h["round"] for h in history]; a = [h["test_auc"] for h in history]
axes[0].plot(r, a, "o-", color="#0B6E4F", label="Federated (FedAvg)")
axes[0].axhline(cent_auc, ls="--", color="#C0392B", label="Centralized")
axes[0].axhline(np.mean(local_aucs), ls=":", color="#2471A3", label="Local-only mean")
axes[0].set_xlabel("communication round"); axes[0].set_ylabel("test ROC-AUC")
axes[0].set_title("Federated vs centralized vs local"); axes[0].legend()
axes[1].bar(["local-only\n(mean)", "federated\n(30 rounds)", "centralized"],
            [np.mean(local_aucs), fed_auc, cent_auc],
            color=["#2471A3", "#0B6E4F", "#C0392B"])
axes[1].set_ylim(0.5, 1.0); axes[1].set_ylabel("test ROC-AUC")
axes[1].set_title("Privacy-utility trade-off")
fig.suptitle("Federated learning for telecom anomaly detection (synthetic, non-IID sites)",
             fontweight="bold")
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "results", "results.png"), dpi=150)

metrics = {
    "data": "synthetic non-IID telecom KPI sites",
    "n_sites": len(sites), "total_private_rows": int(total_rows),
    "site_anomaly_rates": [round(s["anomaly_rate"], 3) for s in sites],
    "local_only_mean_auc": round(float(np.mean(local_aucs)), 4),
    "local_only_aucs": [round(a, 4) for a in local_aucs],
    "federated_auc_30_rounds": round(float(fed_auc), 4),
    "centralized_auc": round(float(cent_auc), 4),
    "communication_kb_total": history[-1]["comm_kb_cumulative"],
    "history": [{"round": h["round"], "test_auc": round(h["test_auc"], 4)}
                for h in history],
}
with open(os.path.join(ROOT, "results", "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("\nWrote results/metrics.json and results/results.png")
