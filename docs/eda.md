# Exploratory data analysis

Figures are drawn by `scripts/make_figures.py` from the data and the saved
results. The tables behind them are in `docs/data-audit.md`, `docs/baselines.md`
and `docs/gru.md`. This page brings the main patterns together and says what
each one means for the models.

## 1. History length and default

![Default rate by number of statements](figures/default_by_history.png)

84% of customers have all 13 monthly statements, and they default at 23.2%.
Every shorter history defaults more often, from 31.8% (2 statements) to 46.2%
(10 statements). The overall rate is 25.9%.

**What it means for the models:** history length carries signal of its own,
so it must not be hidden. The summary features include `n_statements`, and the
sequence models keep it visible through the padding mask instead of filling in
missing months.

## 2. Defaulters drift over time

![Mean P_2 and B_9 by month for defaulters and non-defaulters](figures/trajectories.png)

This is the pattern the project is built on. For customers with full
histories, the two groups do not just sit at different levels; they move
apart over the 13 months:

- **P_2** (the strongest single feature, a payment variable): defaulters fall
  from 0.44 to 0.33, while non-defaulters stay flat at about 0.75.
- **B_9** (a balance variable): defaulters rise from 0.37 to 0.48, while
  non-defaulters stay flat at about 0.10.

**What it means for the models:** a model that sees only the latest statement
misses the direction of travel. The baselines capture some of it with the
`change`, `min`, `max` and `mean` features; the GRU reads the trajectory
directly. These are group averages, so they show that trends exist, not that
every defaulter follows one.

## 3. Missing values

![Missing values by feature family](figures/missing_by_family.png)

Missing values are concentrated in a few columns rather than spread thinly:

- 122 of the 188 features have some missing values, but most of them have less
  than 10% missing.
- 30 features are over 50% missing, and 23 of those are Delinquency
  variables. Delinquency is also the largest family (96 features).
- Payment and Risk features are almost complete.
- The integer columns encode missing as -1, not NaN. Counting only NaN would
  undercount badly (`docs/data-audit.md`).

**What it means for the models:** a missing field can be informative in credit
data (for example, a delinquency field may be empty because there was never a
delinquency). So nothing is dropped yet. LightGBM handles NaN natively, and the
GRU gets a 0/1 missing flag for each of the 112 features with missing values
in training.

## 4. Which features carry the signal

![LightGBM gain by feature family](figures/importance_by_family.png)

Gain is the total improvement in the training loss from splits on each
feature, a standard LightGBM importance measure. The 3 Payment features give
40% of it (P_2 alone about 39%). Balance gives 26%, Delinquency 21%, Risk 7%
and Spend 6%. Delinquency has the most columns but much of it is sparse.

Gain shows what LightGBM relied on, not what causes default, and correlated
features share credit. SHAP values, planned for the final milestone, will
give a per-customer view.

## 5. Model comparison

![Model scores with 95% confidence intervals](figures/model_scores.png)

All four are scored on the same 68,837 validation customers with the
competition metric. The GRU alone is slightly behind LightGBM, but their blend
beats every single model, and the paired bootstrap says that gain is real
(+0.0038, 95% CI +0.0011 to +0.0060). See `docs/gru.md`.

![GRU learning curve](figures/gru_learning_curve.png)

The GRU's training loss falls every epoch, but its validation score peaks at
epoch 6 and then falls: overfitting. Early stopping kept the epoch 6 weights.

## Still to explore (final milestone)

- **Drift over time:** whether the relationship between features and default
  changes across the 13 calendar months, checked with a time-aware split.
- **Customer segments:** UMAP projections and clustering, and Isolation Forest
  for unusual statement histories, then whether the models fail more often on
  those groups.
- **Missingness patterns:** whether features go missing together (D_134 to
  D_138 all have the same 96.5% missing rate, which suggests a shared source).
