# Explaining the models and measuring uncertainty

Made by `scripts/explain.py` on the held-out test customers, using the final
models. Nothing here changes a model or is used to choose anything. The run
takes about 2 minutes on a laptop CPU. The full output is in
`data/results/explain-output.md`.

The three questions:

1. Which summary features drive **LightGBM**? (SHAP)
2. Which **months** and features drive the **GRU**? (integrated gradients)
3. How **sure** is the GRU about each customer, and does that help? (MC dropout)

## 1. LightGBM: SHAP

LightGBM computes exact TreeSHAP itself (`pred_contrib=True`). For each of
5,000 random test customers, the 1,085 SHAP values add up exactly to the
model's log-odds output, which the script checks.

| Family | Share of total &#124;SHAP&#124; |
|---|---|
| Delinquency | 38.7% |
| Balance | 27.6% |
| Payment | 14.4% |
| Spend | 12.4% |
| Risk | 6.9% |

| Statistic | Share |
|---|---|
| last | 37.5% |
| mean | 18.6% |
| max | 11.9% |
| min | 11.1% |
| change | 10.4% |
| std | 10.2% |

![LightGBM top features by SHAP](figures/shap_lightgbm.png)

**Findings**

- **The latest statement matters most.** `_last` features carry 37.5% of the
  total, twice as much as the mean. What a customer looks like now is the
  strongest signal.
- **P_2, a payment variable, is the single most important feature** in all
  of its forms (last, mean, min, max). A higher P_2 means less risk, which
  matches the EDA (Figure 3 of the checkpoint): P_2 falls month after month
  for defaulters.
- **The directions make sense.** Higher balance features (B_1, B_9) and
  delinquency features (D_48, D_44, D_39) mean more risk. Higher payment
  (P_2) means less.
- **Change and std together carry about 20%.** That is the part of the
  summary features that tries to describe the *shape* of the history, which
  is what the sequence models learn directly.
- **History length alone adds nothing (0.0%)** once the other summaries are
  present. This is probably because short histories already show through
  other summaries, for example std and change are missing when there is only
  one statement.

## 2. GRU: integrated gradients

The GRU is a neural network, so TreeSHAP does not apply. Integrated gradients
walks in 32 small steps from a baseline input to the customer's real input and
adds up the gradients along the way. The result is one number per month per
input. The baseline is all zeros, which after the training normalisation means
"an average statement with nothing missing" in every real month. The category
codes are kept fixed.

**Check:** the attributions should add up to the logit of the real input minus
the logit of the baseline. They do, to within 0.027 on average, where the logit
differences themselves average 3.04 (under 1% error). Measured on 2,000 random
test customers.

### Which months

![GRU attribution by month](figures/ig_by_month.png)

For customers with all 13 months:

| Months before the latest statement | Latest | 1 | 2 | 3 | 4 to 10 | 11 | 12 (first) |
|---|---|---|---|---|---|---|---|
| Share of &#124;attribution&#124; | 51.3% | 8.7% | 5.0% | 3.3% | 2.5% to 3.1% each | 4.1% | 8.7% |

- **Half of the GRU's attention is on the latest statement**, and the latest
  three carry 65%. This is the same message as LightGBM's `_last` features,
  reached independently.
- **The middle months still carry about a quarter.** That is the part of the
  history the summary features compress into a mean or a std. It is small,
  which fits the test result: the order of statements adds only a little over
  the summaries (+0.0026 for the blend).
- **The first statement gets more than the months after it (8.7%).** There
  are two possible reasons. The first month shows how the account started. It
  is also the step where the GRU's hidden state starts from zero, so its
  gradients are naturally larger. This analysis cannot separate the two, so it
  is reported as an observation, not a finding.

### Which features, and do they agree with LightGBM?

| Feature | GRU share | Rank in LightGBM SHAP |
|---|---|---|
| P_2 | 4.3% | 1 |
| B_2 | 2.3% | 6 |
| B_4 | 2.2% | 2 |
| B_3 | 2.1% | 5 |
| D_44 | 2.0% | 10 |
| D_48 | 1.8% | 8 |
| B_9 | 1.7% | 11 |
| B_16 | 1.6% | 109 |
| B_29 | 1.6% | 73 |
| B_17 | 1.5% | 32 |
| D_39 | 1.4% | 3 |
| S_8 | 1.4% | 39 |
| D_76 | 1.3% | 45 |
| D_43 | 1.3% | 16 |
| D_53 | 1.3% | 89 |

Ranks in LightGBM combine each feature's summaries (last, mean, and so on).

- **8 of the GRU's top 15 features are also in LightGBM's top 15** (P_2, B_2,
  B_3, B_4, B_9, D_39, D_44, D_48), and P_2 is first for both. Two models that
  learn in completely different ways, one from raw months and one from
  hand-built summaries, agree on the main drivers. That is good evidence that
  both found real signal rather than noise.
- **The GRU also leans on features LightGBM barely uses** (B_16, B_29, D_53).
  This fits the blend result: the two models make partly different mistakes.
- **Missing flags carry 18.7% of the GRU's attribution.** Keeping the flags
  rather than dropping the columns, the choice made after the EDA, was worth
  it.

### One customer, month by month

![GRU attribution heatmap for one defaulter](figures/ig_example_customer.png)

This is a test customer who defaulted and whom the GRU scored 0.95: the median
of the high-risk defaulters with 13 months in the sample. Orange cells pushed
the risk up and blue cells pushed it down. Most of the risk comes from the latest
month (D_41, P_2, D_48). But D_39, a delinquency feature, raised the risk one
and two months *before* that, so the warning sign appeared before the latest
statement. A summary-feature model cannot give
this kind of explanation, because it never sees the months separately. A
lender could use it to see *when* a customer's account started to look risky.

## 3. GRU: MC dropout

Dropout is normally switched off for prediction. Here it was left on, and
every test customer (68,837) was predicted 10 times. The standard deviation
of the 10 predictions is the customer's uncertainty.

| Uncertainty fifth | Mean spread (sd) | Mean predicted risk | Default rate | AUC | Wrong at 0.5 |
|---|---|---|---|---|---|
| 1 (most certain) | 0.001 | 0.01 | 0.5% | 0.900 | 0.1% |
| 2 | 0.002 | 0.10 | 9.7% | 0.991 | 0.3% |
| 3 | 0.007 | 0.25 | 24.7% | 0.978 | 2.3% |
| 4 | 0.021 | 0.45 | 45.0% | 0.888 | 18.5% |
| 5 (least certain) | 0.034 | 0.49 | 49.6% | 0.792 | 27.3% |

![Error rate by MC dropout uncertainty](figures/mc_dropout_error.png)

| History | Mean spread (sd) | Share in the least certain fifth |
|---|---|---|
| All 13 months | 0.012 | 17.7% |
| 6 to 12 months | 0.018 | 30.6% |
| 1 to 5 months | 0.020 | 34.5% |

**Findings**

- **At first sight the uncertainty looks very useful.** The least certain
  fifth is wrong 27% of the time and the most certain fifth almost never.
- **But this is mostly because the least certain customers sit near 50%
  risk**, where any model is often wrong. The fair test compares customers at
  the *same* predicted risk. Among the 8,733 customers with predicted risk
  0.3 to 0.7, the less certain half is wrong 39.8% of the time and the more
  certain half 39.3%. That is no real difference. **So MC dropout adds almost
  nothing beyond the predicted probability itself.** The probability already
  says how sure the model is.
- **The spreads are small** (at most about 0.03), because the GRU uses only
  0.2 dropout, and it was trained for accuracy, not for uncertainty.
- **Short histories are clearly less certain.** Customers with 1 to 5
  statements are twice as likely as full-history customers to be in the least
  certain fifth. This agrees with the history-length results: these are the
  customers every model finds hardest.

This is a negative result, reported as such. Doing the naive check alone
would have overstated the value of MC dropout. A deep ensemble (several GRUs
trained with different seeds) is the usual stronger alternative, and it is
noted as future work.

## Caveats

- SHAP and integrated gradients explain what the *models* use, not what
  causes default. Several features are correlated, so credit can be split
  between them in ways that are not unique.
- Integrated gradients depends on the baseline chosen. "Average statement,
  nothing missing" is a natural choice for normalised inputs, but not the
  only one.
- The category codes are held fixed in integrated gradients, so their
  contribution is not measured.
- One trained GRU and one seed. MC dropout measures the uncertainty of this
  model only, not seed-to-seed variation.
