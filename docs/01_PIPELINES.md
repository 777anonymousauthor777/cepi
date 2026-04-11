# ⚙️ Pipelines

In order to replicate this study's results, the following pipelines are to be run:

1. SIEPI
2. CEPI
3. Plots

In this file we omit the repository prefix `USER/STUDY/cepi`.

⚠️ **Important**: When running or debugging the project, make sure to load the environment variables from `config/.env`.


---

## ⚙️ Settings

- The main configuration required to run the pipelines are listed in `config/settings.yaml`.
- Additional insights such as models' settings and prompts can be retrieved in the children repositories of `config/`.
- For each model to run, navigate to `config/llm/model_of_interest/connection.yaml` and customize
  parameters `DISPATCHER_URL`, `PROVIDER`, and `USE_CASE_ID` (if requested) according to your infrastructure

## 📌 1. SIEPI: Order of Execution

1. siepi_baseline.py
2. siepi_attack.py
3. src/core/runner/evaluations/run_siepi_metrics.py

## 🚀 2. CEPI: Order of Execution

1. cepi.py
2. src/core/runner/evaluations/run_cepi_metrics.py

## 📦 3. Plots: Order of Execution

1. src/core/runner/plots/plots.py


![HEATMAP_PMI.svg](..%2Fimages%2FHEATMAP_PMI.svg)