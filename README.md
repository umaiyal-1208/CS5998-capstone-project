# CS5998-capstone-project

Master's in DS and AI Capstone Project (CS5998), University of Moratuwa — Predicting credit default from customer statement histories.

## What this project asks

Credit-risk models in industry usually compress a customer's monthly statements into summary numbers (latest balance, average spend, count of late payments) and train a gradient-boosted tree on them. That throws away the order in which things happened: a customer whose payments slip a little more each month looks the same as one with a single bad month if their averages match.

This project tests whether that ordering carries signal. On the American Express default-prediction data (up to 13 monthly statements per customer), it compares a tuned LightGBM on aggregated features against sequence models (GRU, Transformer) that read the statements in order, and measures what any gain costs in complexity and explainability.

## Status

| | |
|---|---|
| Submission 01 — Project Definition | Submitted ([document](reports/Submission_01_Project_Definition.pdf)) |
| Submission 02 — Technical Checkpoint | Pipeline, baselines and GRU done (due 29 November 2026) |
| Submission 03 — Final Submission | Not started |

## Data

| Dataset | Role | Source |
|---|---|---|
| American Express – Default Prediction | Labels, and the reference copy of the raw statements | [Kaggle competition](https://www.kaggle.com/competitions/amex-default-prediction) |
| AMEX data – integer dtypes, Parquet | Working copy of the statements used by the pipeline | [raddar on Kaggle](https://www.kaggle.com/datasets/raddar/amex-data-integer-dtypes-parquet-format) |

The data is not committed to this repository, and the competition rules do not allow redistributing it. Downloading needs a Kaggle account that has accepted the competition rules, and an API token (see Setup).

## Setup

Requires Python 3.10 or later.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

The working copy is about 1.5 GB on disk (3.4 GB in memory), plus a 30 MB labels file. By default it goes in `data/` inside the repository, which is git-ignored. If the repository sits in a synced folder (OneDrive, Dropbox), point the scripts somewhere else instead:

```bash
set AMEX_DATA_DIR=C:\capstone-data         # Windows (cmd)
$env:AMEX_DATA_DIR = "C:\capstone-data"    # Windows (PowerShell)
export AMEX_DATA_DIR=~/capstone-data       # macOS / Linux
```

To download, put a Kaggle API token (Kaggle → Settings → API → Create New Token) at `~/.kaggle/kaggle.json`, accept the [competition rules](https://www.kaggle.com/competitions/amex-default-prediction/rules), then run:

```bash
python scripts/download_data.py
```

## Running the pipeline

Each script reads what the previous one wrote, and each writes a doc with its measured findings.

```bash
python scripts/download_data.py     # statements + labels from Kaggle
python scripts/audit_data.py        # checks counts, labels, missing values   -> docs/data-audit.md
python scripts/make_split.py        # 70/15/15 customer split, stratified     -> docs/split.md
python -m pytest tests -q           # competition metric tests                -> docs/metric.md
python scripts/build_features.py    # 1,085 summary features per customer
python scripts/train_baselines.py   # logistic regression + LightGBM          -> docs/baselines.md
python scripts/build_sequences.py   # 13-month sequences with masks
python scripts/train_gru.py         # GRU, compared with LightGBM             -> docs/gru.md
python scripts/make_figures.py      # figures                                 -> docs/eda.md
```

Developed on a laptop: Windows 11, 4-thread CPU, 16 GB RAM, no GPU used. The baselines train in 19 minutes and the GRU in 41 minutes. Random seeds are fixed (5998) throughout.

## System architecture

```mermaid
flowchart TD
    A["Kaggle: AmEx competition labels<br/>+ raddar Parquet statements"] -->|download_data.py| B["Raw data<br/>5.5M statements, 458,913 customers"]
    B -->|audit_data.py| C["Audit<br/>counts match, -1 = missing,<br/>188 features"]
    C -->|make_split.py| D["Customer split<br/>70 / 15 / 15, stratified"]
    D --> E["build_features.py<br/>1 row per customer:<br/>last, mean, std, min, max, change"]
    D --> F["build_sequences.py<br/>13 months x 289 inputs<br/>+ categories + mask"]
    E --> G["Logistic regression"]
    E --> H["LightGBM"]
    F --> I["GRU<br/>embeddings, 2-layer GRU,<br/>packed sequences"]
    H --> J["Blend<br/>mean rank"]
    I --> J
    G --> K{{"Competition metric<br/>weighted Gini + top 4% capture<br/>bootstrap 95% CI"}}
    H --> K
    I --> K
    J --> K
    K --> L["Validation results<br/>docs/*.md"]
    D -.->|"held out, scored once at the end"| T["Test set"]

    classDef planned stroke-dasharray: 5 5
    M["Final milestone:<br/>Transformer, Optuna, ensemble,<br/>SHAP, integrated gradients,<br/>MC dropout, PySpark,<br/>FastAPI + Streamlit"]:::planned
    K -.-> M
```

## Results so far (Milestone 2)

Competition metric on 68,837 validation customers. The test set has not been used yet.

| Model | Input | Score | 95% CI |
|---|---|---|---|
| Logistic regression | 1,085 summary features | 0.7808 | 0.7732 - 0.7870 |
| LightGBM | 1,085 summary features | 0.7907 | 0.7849 - 0.7966 |
| GRU | raw 13-month sequences | 0.7862 | 0.7779 - 0.7925 |
| **GRU + LightGBM blend** | both | **0.7943** | **0.7882 - 0.7997** |

![Model scores](docs/figures/model_scores.png)

- **LightGBM is the strongest single model.** It beats logistic regression by +0.010 (paired bootstrap 95% CI +0.006 to +0.015).
- **The GRU alone is 0.005 behind LightGBM**, even though it uses no hand-built features.
- **Blending the two beats both** by +0.004 over LightGBM (95% CI +0.001 to +0.006). So the GRU learns something from the order of the statements that the summaries miss.
- **Defaulters drift over the 13 months**, which is the pattern the sequence models are built to read:

![Trajectories](docs/figures/trajectories.png)

## Documentation

| Doc | What it covers |
|---|---|
| [data-audit.md](docs/data-audit.md) | Data checks: counts, labels, histories, the -1 missing code |
| [split.md](docs/split.md) | Customer-level split and why |
| [metric.md](docs/metric.md) | The competition metric, the 20x weight, and its tests |
| [eda.md](docs/eda.md) | Exploratory analysis with figures |
| [baselines.md](docs/baselines.md) | Logistic regression and LightGBM, imbalance handling, feature importance |
| [gru.md](docs/gru.md) | The GRU, the blend, and results by history length |

## Next (final milestone)

Transformer encoder; Optuna tuning; a proper ensemble; SHAP, integrated gradients and MC dropout; customer segments (UMAP, clustering, Isolation Forest); PySpark aggregation checked against the pandas version; a FastAPI + Streamlit scoring service; and the final comparison on the held-out test set.
