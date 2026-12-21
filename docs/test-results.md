# Final results on the held-out test set

Made by `scripts/evaluate_test.py`, run once on 21 December 2026. The 68,837
test customers were split off at the start (`scripts/make_split.py`) and were
not used for training, early stopping or any decision. Every choice, including
which blend is the final model, was fixed on the validation customers before
the script read the test set. These are the project's headline numbers.

## Choosing the final model (on validation)

| Blend | Validation score |
|---|---|
| **LightGBM + GRU** | **0.7943** |
| LightGBM + Transformer | 0.7938 |
| All three | 0.7940 |

The LightGBM + GRU blend had the best validation score, so it became the final
model. The three were within 0.0005 of each other, so the choice matters little,
and the test set confirms that (below).

## Test results

| Model | Score | 95% CI | Gini | Top 4% |
|---|---|---|---|---|
| Logistic regression | 0.7855 | 0.7783 - 0.7911 | 0.9181 | 0.6528 |
| LightGBM | 0.7941 | 0.7869 - 0.7995 | 0.9241 | 0.6640 |
| GRU | 0.7903 | 0.7823 - 0.7975 | 0.9213 | 0.6592 |
| Transformer | 0.7884 | 0.7818 - 0.7940 | 0.9214 | 0.6554 |
| **Final model: LightGBM + GRU blend** | **0.7967** | **0.7892 - 0.8027** | **0.9250** | **0.6684** |
| LightGBM + Transformer blend | 0.7958 | 0.7896 - 0.8023 | 0.9249 | 0.6667 |
| All-three blend | 0.7960 | 0.7894 - 0.8027 | 0.9248 | 0.6671 |

Paired bootstrap differences (200 resamples of the test customers):

| Comparison | Difference | 95% CI |
|---|---|---|
| LightGBM minus logistic regression | +0.0088 | +0.0051 to +0.0126 |
| GRU minus LightGBM | -0.0037 | -0.0077 to +0.0007 |
| Transformer minus LightGBM | -0.0058 | -0.0093 to -0.0020 |
| Transformer minus GRU | -0.0021 | -0.0054 to +0.0013 |
| Final blend minus LightGBM | +0.0026 | +0.0000 to +0.0048 |

## What the test set shows

1. **The validation ranking holds.** Every model's test score is close to its
   validation score (all within 0.005, slightly higher on test), and the order
   is the same: final blend, then LightGBM, then the sequence models, then
   logistic regression. Nothing was overfitted to the validation set.

2. **On their own, the sequence models do not beat gradient boosting.** The
   GRU is 0.0037 below LightGBM (interval just touching zero); the Transformer
   is 0.0058 below (interval clearly below zero). Hand-built summaries plus
   LightGBM remain the strongest single model on this data.

3. **Blending a sequence model with LightGBM still helps, but the gain is
   small.** The final blend is +0.0026 above LightGBM on test, against +0.0038
   on validation. The lower end of the interval is now at zero, so the gain is
   real but only just: about a quarter of a point on the competition metric.
   An honest summary is that the order of statements carries a little extra
   signal beyond the summaries, not a lot.

4. **The short-history lead did not survive.** On validation, both sequence
   models were ahead of LightGBM for customers with 1 to 5 statements. On test
   they are behind (GRU 0.6126, Transformer 0.6228, LightGBM 0.6273), and all
   the intervals in that group overlap widely (about +-0.025). The validation
   result was noise from a small group, which is exactly why it was reported
   as a lead to test rather than a finding.

5. **History length matters far more than the choice of model.** Every model
   scores about 0.82 on full 13-month histories, about 0.69 on 6 to 12 months
   and about 0.62 on 1 to 5 months. The gap between groups (about 0.20) is
   more than ten times the largest gap between models in any group (0.016). Customers with short histories
   are where a lender is least certain, whatever model is used.

## Caveats

- One seed per neural model, and no hyperparameter tuning for any model.
  Tuning could change the gaps, which are small.
- Bootstrap intervals cover sampling of customers, not seed-to-seed variation
  in training.
- The script refuses to run again without `--again`, so the test set has been
  used exactly once.

---

## Script output

Saved at `data/results/test-output.md`; reproduced here.

```
Chosen: Blend: LightGBM + GRU.

Test set by history length (score, 95% CI)
| History        | Customers | Default rate | LightGBM                 | GRU                      | Transformer              | Final blend              |
| All 13 months  | 57,924    | 23.2%        | 0.8174 (0.8103 - 0.8245) | 0.8139 (0.8059 - 0.8196) | 0.8135 (0.8047 - 0.8216) | 0.8192 (0.8112 - 0.8253) |
| 6 to 12 months | 6,906     | 41.9%        | 0.6985 (0.6794 - 0.7194) | 0.6827 (0.6626 - 0.7022) | 0.6895 (0.6683 - 0.7101) | 0.6974 (0.6756 - 0.7167) |
| 1 to 5 months  | 4,007     | 36.6%        | 0.6273 (0.6018 - 0.6515) | 0.6126 (0.5863 - 0.6473) | 0.6228 (0.5975 - 0.6436) | 0.6234 (0.5989 - 0.6533) |
```
