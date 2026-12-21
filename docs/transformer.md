# Transformer: the second sequence model

Made by `scripts/train_transformer.py` on the same padded sequences as the GRU
(13 months x 289 inputs + 11 category codes per customer). Same 321,239
training customers, same 68,837 validation customers, same training setup as
the GRU (AdamW, batch 512, early stopping on the competition metric), so any
difference comes from the architecture. 326,633 parameters, about 44 minutes
of compute on a laptop CPU (4 threads). The script reports 211 minutes because
the laptop went to sleep during epoch 8; the other epochs took 6 to 7 minutes
each. The test set was not loaded.

## Results

| Model | Score | 95% CI |
|---|---|---|
| LightGBM (best baseline) | 0.7907 | 0.7849 - 0.7966 |
| GRU | 0.7862 | 0.7779 - 0.7925 |
| Transformer | 0.7872 | 0.7809 - 0.7938 |
| Blend: LightGBM + GRU | 0.7943 | 0.7882 - 0.7997 |
| Blend: LightGBM + Transformer | 0.7938 | 0.7873 - 0.8003 |
| Blend: all three | 0.7940 | 0.7877 - 0.8007 |

## What the results show

1. **Attention does not beat LightGBM either.** The Transformer scores 0.7872,
   0.0033 below LightGBM (paired bootstrap -0.0069 to -0.0001). Two different
   sequence architectures now land in the same place, just under gradient
   boosting on hand-built summaries.

2. **The Transformer and the GRU are tied.** The Transformer is 0.0015 ahead,
   but the interval (-0.0017 to +0.0048) covers zero. Letting every month
   attend to every other month did not find more than reading them in order.
   With only 13 steps, the GRU's memory is not a real bottleneck, which is the
   main thing attention was meant to fix.

3. **Every blend with a sequence model beats LightGBM alone, and by the same
   amount.** All three blends score 0.7938 to 0.7943. Adding the Transformer to
   the LightGBM + GRU blend changes nothing (-0.0003, interval -0.0020 to
   +0.0017). So the GRU and the Transformer have learned largely the *same*
   extra signal from the order of the statements. That signal is real, but one
   sequence model is enough to capture it.

4. **The short-history pattern repeats.** For customers with 1 to 5
   statements the Transformer is ahead of LightGBM (+0.0075), as the GRU was
   (+0.0107); for longer histories both sequence models are behind. Two
   independent models showing the same pattern makes it more likely to be
   real, but the group is still small (3,904 customers). The test-set
   evaluation adds confidence intervals per group.

5. **It overfits in the same way as the GRU.** Training loss falls every
   epoch (0.2387 to 0.2096), but the validation score peaks at epoch 5
   (0.7872) and does not improve after the learning rate is halved. Early
   stopping kept the epoch 5 weights.

## Design choices

- **Same input layer as the GRU** (embeddings for the 11 categories, a linear
  projection to 128 values, LayerNorm, ReLU), so the comparison isolates the
  sequence part of the model.
- **Positions count back from the latest statement.** Sequences are padded at
  the end, so counting forward would give the latest month a different
  position for every history length. Counting back means position 0 is always
  the latest statement, which sits just before the 120-day default window for
  every customer.
- **Padding is hidden from attention** with a key padding mask, the
  Transformer's equivalent of the GRU's packed sequences.
- **Pre-norm layers** (LayerNorm before attention), which train more stably
  without a learning-rate warm-up.
- **Output from the latest month plus the mean over real months.** The latest
  month carries what attention gathered for "now"; the mean is a robust
  summary of the whole history.

## Caveats

- One seed, no tuning, as for the GRU. The validation score is slightly
  optimistic because early stopping used it.
- The final blend is chosen on validation before the test set is read
  (`scripts/evaluate_test.py`). On validation the three blends are within
  0.0005 of each other, so the choice matters little.

---

## Script output

Train 321,239 customers, validation 68,837; 13 months x 289 inputs + 11 categories (6s to load). 4 CPU threads.

Transformer with 326,633 parameters.

| Epoch | Train loss | Valid score | Gini | Top 4% | LR | Minutes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2387 | 0.7827 | 0.9178 | 0.6477 | 1e-03 | 6.0 |
| 2 | 0.2273 | 0.7844 | 0.9199 | 0.6489 | 1e-03 | 7.0 |
| 3 | 0.2240 | 0.7852 | 0.9204 | 0.6499 | 1e-03 | 5.9 |
| 4 | 0.2215 | 0.7834 | 0.9205 | 0.6463 | 1e-03 | 5.9 |
| 5 | 0.2194 | 0.7872 | 0.9210 | 0.6533 | 1e-03 | 7.1 |
| 6 | 0.2174 | 0.7870 | 0.9214 | 0.6527 | 1e-03 | 5.8 |
| 7 | 0.2157 | 0.7845 | 0.9201 | 0.6490 | 1e-03 | 6.3 |
| 8 | 0.2096 | 0.7858 | 0.9203 | 0.6512 | 5e-04 | 167.1 |

Best epoch 5: validation score 0.7872. Training took 211 minutes.

## Transformer against LightGBM and the GRU

Same 68,837 validation customers for every row.

| Model                         |   Score | 95% CI          |   Gini |   Top 4% |
|:------------------------------|--------:|:----------------|-------:|---------:|
| LightGBM (best baseline)      |  0.7907 | 0.7849 - 0.7966 | 0.923  |   0.6583 |
| GRU                           |  0.7862 | 0.7779 - 0.7925 | 0.9213 |   0.651  |
| Transformer                   |  0.7872 | 0.7809 - 0.7938 | 0.921  |   0.6533 |
| Blend: LightGBM + GRU         |  0.7943 | 0.7882 - 0.7997 | 0.9245 |   0.6642 |
| Blend: LightGBM + Transformer |  0.7938 | 0.7873 - 0.8003 | 0.9242 |   0.6635 |
| Blend: all three              |  0.794  | 0.7877 - 0.8007 | 0.9243 |   0.6637 |

Transformer minus LightGBM: -0.0033, 95% CI -0.0069 to -0.0001 (paired bootstrap); ahead in 2% of resamples.
Transformer minus GRU: +0.0015, 95% CI -0.0017 to +0.0048 (paired bootstrap); ahead in 82% of resamples.
All-three blend minus LightGBM: +0.0035, 95% CI +0.0004 to +0.0063 (paired bootstrap); ahead in 98% of resamples.
All-three blend minus LightGBM + GRU blend: -0.0003, 95% CI -0.0020 to +0.0017 (paired bootstrap); ahead in 42% of resamples.

## By history length

| History        | Customers   |   LightGBM |    GRU |   Transformer |   Transformer - LightGBM |
|:---------------|:------------|-----------:|-------:|--------------:|-------------------------:|
| All 13 months  | 58,021      |     0.8148 | 0.8116 |        0.8107 |                  -0.0042 |
| 6 to 12 months | 6,912       |     0.6812 | 0.6719 |        0.6678 |                  -0.0134 |
| 1 to 5 months  | 3,904       |     0.6152 | 0.6259 |        0.6226 |                   0.0075 |
