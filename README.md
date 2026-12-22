# 📡 Federated Learning for Telecom Anomaly Detection

**Train a shared anomaly model across telecom sites without any raw KPI data leaving the site.** A from-scratch FedAvg simulation over 10 non-IID sites, benchmarked against local-only training and the privacy-violating centralized upper bound.

> ⚠️ **Honesty note:** site KPI data are **synthetic** (shared ground-truth anomaly direction, per-site offsets/sizes/label skew). The contribution is the measured privacy–utility trade-off under non-IID conditions, not a production model.

![Results](results/results.png)

## Motivation
Telecom and tower-company KPI data are commercially sensitive and often cannot be centralised — across operators, vendors, or borders. Yet a model trained on one site generalises poorly to others. Federated learning is the natural middle path for privacy-preserving network intelligence, and a core direction for my graduate research plans in AI for critical infrastructure.

## Research questions
1. How much accuracy does federation recover vs pooling raw data?
2. How badly do non-IID sites (different traffic, equipment, anomaly rates) hurt FedAvg convergence?
3. What is the communication cost of privacy?

## Method / architecture
```
10 sites (private KPI rows, non-IID)        server
  local SGD (logistic regression)  ──weights──▶  FedAvg (size-weighted)
  ◀──────────── broadcast weights ────────────  30 rounds, 70% clients/round
```
Implemented in pure NumPy (no FL framework) so every aggregation step is inspectable. Only 9-float weight vectors are exchanged; the 10,791 raw KPI rows never move. Test set uses *fresh* site offsets — unseen-site generalisation, not memorisation.

## Results (real run, `results/metrics.json`)
| Approach | Test ROC-AUC | Raw data shared |
|---|---|---|
| Local-only (mean of 10 sites) | 0.813 | none |
| **Federated (FedAvg, 30 rounds)** | **0.825** | **none — weights only** |
| Centralized (upper bound) | 0.823 | all 10,791 rows |

- Federation **matches the centralized bound** (within noise, +0.002) and beats local-only by +0.012 AUC.
- Total communication: **14.8 KB** of weights vs ~337 KB of raw float32 KPI rows — and the gap grows with data volume, since weight size is fixed.
- Convergence is smooth despite label skew (site anomaly rates 10.7%–28.0%).

## Quickstart
```bash
pip install -r requirements.txt
python examples/run_demo.py     # writes results/metrics.json + results.png
python -m pytest tests -q       # 4 tests
```

## Limitations
- Logistic regression only; deep models raise client-drift and compression questions not covered here.
- No differential privacy or secure aggregation — weight sharing alone can leak information under gradient-inversion attacks.
- Simulated synchronous rounds; real sites drop out, straggle, and join late.
- Synthetic anomaly direction is shared across sites; real sites may disagree on what "anomalous" means.

## Future work
- FedProx / SCAFFOLD for stronger non-IID robustness; personalised heads per site
- Differential privacy (DP-SGD) with measured privacy–utility curves
- Gradient compression + asynchronous aggregation for low-bandwidth rural sites
- Cross-operator federation study design (governance + incentives, not just algorithms)

## Citation
```bibtex
@misc{shawon2026fedtelecom,
  author = {Sajjad Hossain Shawon},
  title  = {Federated Learning for Telecom Anomaly Detection},
  year   = {2026},
  url    = {https://github.com/engineersajjadhossainbd/federated-learning-telecom-anomaly}
}
```
**Author:** Sajjad Hossain Shawon — Telecom Engineer & Smart Energy Researcher · [Portfolio](https://sajjad-shawon.vercel.app) · [ORCID](https://orcid.org/0009-0009-0497-5335)
**License:** MIT
