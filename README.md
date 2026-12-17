# Day 20 – K-Means Clustering: Food Delivery Tracker
Segment 40,000 synthetic customers using K-Means. Evaluate k=2..8 with silhouette scores and select the highest-scoring candidate.

## Features
Customer order count, total spend, average order value, average delivery time, rating, distance and discount-order rate. StandardScaler is applied before K-Means because feature units differ.

## Run (Windows PowerShell)
```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
python run.py
pytest -q
pip-audit
```
After setup, `python run.py` is the one-command pipeline run. Settings: `config/settings.json`.

## Outputs
`customer_segments.csv`, `silhouette_scores.csv`, `cluster_profile.csv`, `silhouette_plot.png`, `cluster_sizes.png`, `run_report.json`.

## Validation
Checks empty data, schema, unique/non-null customer IDs, finite non-negative numeric fields, order count >=1, rating 1–5, discount rate 0–1. Tests include invalid IDs, negative spend, bad ratings/discounts, missing columns and invalid k.

## Design and trade-offs
- Data is synthetic; segments are for demonstrating workflow, not real customer evidence.
- Silhouette is calculated on a deterministic sample up to 5,000 rows to control runtime; K-Means fits all 40,000 rows.
- Silhouette measures cohesion/separation, not commercial usefulness. Validate segments against business KPIs.
- K-Means favors compact/spherical clusters and is sensitive to outliers, scaling and initialization.
- Highest silhouette among k=2..8 is a heuristic; most separable clusters may not be most actionable.
- Benchmark excludes dependency installation and CI startup.

## CI/security
GitHub Actions runs tests, pip-audit and pipeline on pushes and pull requests. Run `pip-audit` locally after installing dev requirements.
