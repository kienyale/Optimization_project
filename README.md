# Nonlinear Daily Load Modeling — Reproducible Workflow

## What’s here
- `01_data_prep.ipynb` — load the raw UCI household power file (`household_power_consumption.txt`), drop missing rows, aggregate to 15-minute means, and save tidy CSVs (`data/agg_power_15min.csv`, `data/complete_weeks.csv`, `data/primary_week.csv`). Run this first after placing the raw file in the project root.
- `02_model_and_derivatives.ipynb` — define the linear baseline and 6-parameter nonlinear model, load the primary week, and verify the analytic Jacobian against finite differences.
- `03_optimization.ipynb` — implement and run the three solvers (gradient descent + Strong Wolfe, Gauss–Newton + Strong Wolfe, Levenberg–Marquardt with damping) across representative weeks; logs metrics and histories to `data/`.
- `04_evaluation.ipynb` — load metrics/histories, produce efficiency tables, and plot convergence plus residual summaries. Writes the key figure and CSVs to `key_results/`.
- `model_utils.py` — shared model, residual, Jacobian, and baseline helper functions used by the notebooks.
- `key_results/` — persisted tables (`primary_week_metrics.csv`, `lm_multiweek_metrics.csv`) and the figure (`convergence_and_residuals.png`) produced by `04_evaluation.ipynb`.

## How to reproduce
1. Download the raw UCI file `household_power_consumption.txt` and place it in the project root.
2. Run the notebooks in order: `01_data_prep.ipynb` → `02_model_and_derivatives.ipynb` → `03_optimization.ipynb` → `04_evaluation.ipynb`.
3. Outputs will be regenerated in `data/` (intermediate tidy files and metrics) and `key_results/` (final tables/figure).
