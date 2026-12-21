"""Explain the models' predictions and measure the GRU's uncertainty, on test customers.

    python scripts/explain.py

Three questions, each answered on the held-out test customers (the models are
already final; nothing here changes them or is used to choose anything):

1. Which summary features drive LightGBM?  SHAP values.
   LightGBM computes exact TreeSHAP itself (predict with pred_contrib=True), so
   no extra package is needed. For each customer, the SHAP values of the 1,085
   features add up to the model's log-odds output minus the average, so each
   value is that feature's share of pushing this customer's risk up or down.
   Measured on a random 5,000 test customers.

2. Which months and features drive the GRU?  Integrated gradients.
   The GRU has no trees, so SHAP's fast exact method does not apply. Integrated
   gradients is the standard method for neural networks: it walks in small
   steps from a baseline input to the customer's real input and adds up the
   gradients on the way. The result has one value per month per input, and the
   values add up to the model's logit minus the baseline's logit, so it can be
   checked. The baseline is all zeros, which after the training normalisation
   means "an average statement with nothing missing" in every real month.
   The category codes are kept fixed. Measured on a random 2,000 test customers.
   This is what the summary features cannot show: *when* in the history the
   signal is.

3. How sure is the GRU?  MC dropout.
   Dropout is normally switched off for prediction. Leaving it on and
   predicting the same customer many times gives a spread of answers; a wide
   spread means the model is unsure. Measured on all test customers with 10
   passes. The check is whether the customers the model is unsure about really
   are the ones it gets wrong more often; if so, the uncertainty is useful (for
   example, to send those customers to a human reviewer).

Prints the tables for docs/explainability.md, draws four figures into
docs/figures/, and saves the MC dropout mean and spread per test customer to
data/preds/gru_mc_test.parquet for the demo app.
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score

from audit_data import ID, TARGET
from build_features import AGG_FILE
from make_figures import BLUE, GRID, MUTED, ORANGE, OUT, RAMP, save
from train_baselines import PREDS, RESULTS, family, shift_categories
from train_gru import MODELS, SEQ, GRUModel, load

SEED = 5998
N_SHAP = 5_000
N_IG = 2_000
IG_STEPS = 32
MC_PASSES = 10
TOP = 15


# ---------------------------------------------------------------- shared helpers

def input_names(meta: dict) -> list[str]:
    """Names of the 289 inputs per month, in the order build_sequences.py wrote them."""
    return meta["numeric"] + [f"{c} missing" for c in meta["flagged"]]


def base_feature(name: str) -> str:
    """'P_2_last' -> 'P_2', 'P_2 missing' -> 'P_2', so the two models can be compared."""
    name = name.replace(" missing", "")
    return name if name == "n_statements" else "_".join(name.split("_")[:2])


def load_gru(n_inputs: int, meta: dict) -> GRUModel:
    model = GRUModel(n_inputs, meta["cardinality"])
    model.load_state_dict(torch.load(MODELS / "gru.pt"))
    return model.eval()


def integrated_gradients(model, x, cat, lengths, steps: int = IG_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """Attributions with the same shape as x (customers, months, inputs), and the
    completeness gap: logit(x) - logit(baseline) - sum(attributions), which
    should be close to zero if enough steps were taken."""
    model.eval()
    x = x.float()
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)
    for k in range(steps):
        alpha = (k + 0.5) / steps                     # midpoint rule
        point = (baseline + alpha * (x - baseline)).requires_grad_(True)
        out = model(point, cat, lengths).sum()
        (grad,) = torch.autograd.grad(out, point)
        total += grad
    attr = (x - baseline) * total / steps
    with torch.no_grad():
        gap = model(x, cat, lengths) - model(baseline, cat, lengths) - attr.sum(dim=(1, 2))
    return attr.detach().numpy(), gap.numpy()


def mc_dropout(model, x, cat, lengths, passes: int = MC_PASSES, batch: int = 4096) -> np.ndarray:
    """Probabilities from `passes` forward passes with dropout left on: shape (passes, customers)."""
    model.eval()
    for m in model.modules():                         # dropout on, everything else as in prediction
        if isinstance(m, (torch.nn.Dropout, torch.nn.GRU)):
            m.train()
    out = np.zeros((passes, len(x)), dtype=np.float32)
    with torch.no_grad():
        for p in range(passes):
            for i in range(0, len(x), batch):
                s = slice(i, i + batch)
                out[p, s] = torch.sigmoid(model(x[s].float(), cat[s], lengths[s])).numpy()
    model.eval()
    return out


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


# ---------------------------------------------------------------- 1. SHAP for LightGBM

def shap_lightgbm(rng) -> pd.Series:
    booster = lgb.Booster(model_file=str(RESULTS / "lightgbm_none.txt"))
    features = booster.feature_name()
    test = pd.read_parquet(AGG_FILE, filters=[("split", "==", "test")])
    rows = shift_categories(test.iloc[np.sort(rng.choice(len(test), N_SHAP, replace=False))])

    t = time.time()
    contrib = booster.predict(rows[features], pred_contrib=True)   # last column is the average (bias)
    shap = pd.DataFrame(contrib[:, :-1], columns=features)
    logit = booster.predict(rows[features], raw_score=True)
    assert np.allclose(contrib.sum(axis=1), logit, atol=1e-4), "SHAP values must add up to the output"
    print(f"SHAP for {N_SHAP:,} test customers and {len(features):,} features "
          f"({time.time() - t:.0f}s). Checked: each customer's values add up to the model's output.\n")

    imp = shap.abs().mean()
    share = imp / imp.sum()

    print("### LightGBM: share of total |SHAP| by feature family\n")
    fam = share.groupby(share.index.map(family)).sum().sort_values(ascending=False)
    print(fam.map(pct).rename("Share").rename_axis("Family").reset_index().to_markdown(index=False))

    print("\n### LightGBM: share of total |SHAP| by summary statistic\n")
    stat = share.groupby(share.index.map(lambda c: "count" if c == "n_statements" else c.rsplit("_", 1)[-1]))
    print(stat.sum().sort_values(ascending=False).map(pct).rename("Share").rename_axis("Statistic")
          .reset_index().to_markdown(index=False))

    print(f"\n### LightGBM: top {TOP} features by mean |SHAP|\n")
    top = share.sort_values(ascending=False).head(TOP)
    direction = [np.corrcoef(rows[c].fillna(rows[c].median()), shap[c])[0, 1] for c in top.index]
    print(pd.DataFrame({"Feature": top.index, "Share": top.map(pct).values,
                        "Higher value means": ["more risk" if d > 0 else "less risk" if d < 0 else "-" for d in direction]})
          .to_markdown(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(top.index[::-1], 100 * top.values[::-1], color=BLUE, height=0.7, edgecolor="white", linewidth=2)
    ax.set_xlabel("Share of total |SHAP| (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"LightGBM: the {TOP} features that move predictions most")
    save(fig, "shap_lightgbm.png")

    by_base = share.groupby(share.index.map(base_feature)).sum()
    return by_base.sort_values(ascending=False)


# ---------------------------------------------------------------- 2. Integrated gradients for the GRU

def ig_gru(rng, model, meta, tx, tcat, tlen, ty, tids, shap_base: pd.Series) -> None:
    names = input_names(meta)
    pick = np.sort(rng.choice(len(ty), N_IG, replace=False))
    t = time.time()
    attrs, gaps = [], []
    for i in range(0, N_IG, 250):
        idx = torch.from_numpy(pick[i:i + 250])
        a, g = integrated_gradients(model, tx[idx], tcat[idx], tlen[idx])
        attrs.append(a)
        gaps.append(g)
    attr, gap = np.concatenate(attrs), np.concatenate(gaps)
    L = tlen[pick].numpy()
    with torch.no_grad():
        idx = torch.from_numpy(pick)
        spread = (model(tx[idx].float(), tcat[idx], tlen[idx])
                  - model(torch.zeros_like(tx[idx].float()), tcat[idx], tlen[idx])).abs().numpy()
    print(f"\nIntegrated gradients for {N_IG:,} test customers, {IG_STEPS} steps "
          f"({time.time() - t:.0f}s). Completeness check: the attributions add up to the logit "
          f"difference to within {np.abs(gap).mean():.4f} on average "
          f"(the differences themselves average {spread.mean():.2f}).\n")

    # Which months: |attribution| summed over inputs, counted back from the latest statement.
    per_month = np.abs(attr).sum(axis=2)                       # (customers, 13)
    full = L == 13
    share_back = per_month[full][:, ::-1] / per_month[full].sum(axis=1, keepdims=True)
    month_share = share_back.mean(axis=0)                      # index 0 = latest statement
    print(f"### GRU: share of |attribution| by month ({full.sum():,} customers with all 13 months)\n")
    print(pd.DataFrame({"Months before latest statement": range(13), "Share": [pct(v) for v in month_share]})
          .to_markdown(index=False))
    print(f"\nLatest 3 statements: {pct(month_share[:3].sum())} of the attribution; "
          f"the 6 oldest: {pct(month_share[7:].sum())}.")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(13), 100 * month_share[::-1], color=BLUE, width=0.7, edgecolor="white", linewidth=2)
    ax.axhline(100 / 13, color=MUTED, linestyle="--", linewidth=1, label="Equal share (7.7%)")
    ax.legend(loc="upper left")
    ax.set_xticks(range(13), [str(12 - k) for k in range(12)] + ["Latest"])
    ax.set_xlabel("Months before the latest statement")
    ax.set_ylabel("Share of |attribution| (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("GRU: how much each month drives the prediction")
    save(fig, "ig_by_month.png")

    # Which inputs, and do they agree with LightGBM?
    per_input = pd.Series(np.abs(attr).sum(axis=(0, 1)), index=names)
    per_base = per_input.groupby(per_input.index.map(base_feature)).sum()
    per_base = per_base / per_base.sum()
    top = per_base.sort_values(ascending=False).head(TOP)
    print(f"\n### GRU: top {TOP} features by |attribution| (value and missing flag combined)\n")
    print(pd.DataFrame({"Feature": top.index, "Share": top.map(pct).values,
                        "Rank in LightGBM SHAP": [int(shap_base.index.get_loc(f)) + 1 if f in shap_base.index
                                                  else "-" for f in top.index]}).to_markdown(index=False))
    shared = set(top.index) & set(shap_base.head(TOP).index)
    print(f"\n{len(shared)} of the GRU's top {TOP} features are also in LightGBM's top {TOP}: "
          f"{', '.join(sorted(shared))}.")
    missing_share = per_input[[n for n in names if n.endswith(" missing")]].sum() / per_input.sum()
    print(f"Missing flags carry {pct(missing_share)} of the GRU's attribution.")

    # One example customer for the report: a defaulter with 13 months the GRU ranks as high risk.
    with torch.no_grad():
        idx = torch.from_numpy(pick)
        p = torch.sigmoid(model(tx[idx].float(), tcat[idx], tlen[idx])).numpy()
    cand = np.flatnonzero(full & (ty[pick] == 1) & (p > 0.8))
    j = cand[np.argsort(p[cand])[len(cand) // 2]]                  # the median such customer
    a = pd.DataFrame(attr[j].T, index=names)                       # inputs x months
    a = a.groupby(a.index.map(base_feature)).sum()
    rows = a.abs().sum(axis=1).sort_values(ascending=False).head(8).index
    m = a.loc[rows].to_numpy()
    lim = np.abs(m).max()
    cmap = LinearSegmentedColormap.from_list("div", [RAMP[3], BLUE, "#f2f2f2", ORANGE, "#a6400f"])
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    im = ax.imshow(m, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(range(13), [str(12 - k) for k in range(12)] + ["Latest"])
    ax.set_xlabel("Months before the latest statement")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Attribution (orange raises risk)")
    cb.outline.set_visible(False)
    ax.set_title(f"GRU: why one defaulter scored {p[j]:.2f}, month by month")
    save(fig, "ig_example_customer.png")
    print(f"\nExample customer for the heatmap: {tids.iloc[pick[j]][:12]}..., predicted {p[j]:.2f}, "
          f"defaulted. Strongest inputs: {', '.join(rows[:4])}.")


# ---------------------------------------------------------------- 3. MC dropout

def mc_gru(model, tx, tcat, tlen, ty, tids) -> None:
    t = time.time()
    runs = mc_dropout(model, tx, tcat, tlen)
    mean, sd = runs.mean(axis=0), runs.std(axis=0)
    print(f"\nMC dropout: {MC_PASSES} passes over {len(ty):,} test customers ({(time.time() - t) / 60:.1f} min).\n")
    PREDS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({ID: tids, TARGET: ty, "mean": mean, "sd": sd}).to_parquet(PREDS / "gru_mc_test.parquet", index=False)

    # The spread is naturally largest near p = 0.5, so compare like with like: within each
    # band of predicted risk, split customers into the more and less certain half.
    q = pd.qcut(sd, 5, labels=["1 (most certain)", "2", "3", "4", "5 (least certain)"])
    rows = []
    for name in q.categories:
        sel = np.asarray(q == name)
        rows.append({"Uncertainty fifth": name, "Customers": f"{sel.sum():,}",
                     "Mean spread (sd)": f"{sd[sel].mean():.3f}",
                     "Mean predicted risk": f"{mean[sel].mean():.2f}",
                     "Default rate": pct(ty[sel].mean()),
                     "AUC": f"{roc_auc_score(ty[sel], mean[sel]):.3f}" if 0 < ty[sel].mean() < 1 else "-",
                     "Wrong at 0.5": pct(((mean[sel] > 0.5) != ty[sel]).mean())})
    print("### GRU MC dropout: are uncertain customers harder?\n")
    print(pd.DataFrame(rows).to_markdown(index=False))

    band = (mean > 0.3) & (mean < 0.7)
    hi = band & (sd > np.median(sd[band]))
    lo = band & (sd <= np.median(sd[band]))
    print(f"\nLike for like, customers with predicted risk 0.3 to 0.7 ({band.sum():,}): "
          f"the less certain half is wrong at 0.5 for {pct(((mean[hi] > 0.5) != ty[hi]).mean())}, "
          f"the more certain half for {pct(((mean[lo] > 0.5) != ty[lo]).mean())}.")

    L = tlen.numpy()
    rows = []
    for label, sel in [("All 13 months", L == 13), ("6 to 12 months", (L >= 6) & (L < 13)),
                       ("1 to 5 months", L < 6)]:
        rows.append({"History": label, "Customers": f"{sel.sum():,}", "Mean spread (sd)": f"{sd[sel].mean():.3f}",
                     "Share in the least certain fifth": pct(np.asarray(q == q.categories[-1])[sel].mean())})
    print("\n### Uncertainty by history length\n")
    print(pd.DataFrame(rows).to_markdown(index=False))

    err = np.array([((mean[np.asarray(q == c)] > 0.5) != ty[np.asarray(q == c)]).mean() for c in q.categories])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(5), 100 * err, color=[RAMP[0], RAMP[1], RAMP[1], RAMP[2], RAMP[3]], width=0.7,
           edgecolor="white", linewidth=2)
    for k, v in enumerate(err):
        ax.text(k, 100 * v + 0.6, pct(v), ha="center", fontsize=9, color=MUTED)
    ax.set_xticks(range(5), ["Most certain", "2", "3", "4", "Least certain"])
    ax.set_xlabel("Customers split into fifths by MC dropout spread")
    ax.set_ylabel("Wrong at a 0.5 cut-off (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("GRU: less certain customers are wrong more often, but they sit near 50% risk")
    save(fig, "mc_dropout_error.png")


def main() -> None:
    t0 = time.time()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    print("## 1. LightGBM: SHAP\n")
    shap_base = shap_lightgbm(rng)

    meta = json.loads((SEQ / "meta.json").read_text())
    tx, tcat, tlen, ty, tids = load("test")
    ty = ty.astype(int)
    model = load_gru(tx.shape[2], meta)

    print("\n## 2. GRU: integrated gradients")
    ig_gru(rng, model, meta, tx, tcat, tlen, ty, tids, shap_base)

    print("\n## 3. GRU: MC dropout")
    mc_gru(model, tx, tcat, tlen, ty, tids)
    print(f"\nDone in {(time.time() - t0) / 60:.0f} minutes. Figures in docs/figures/.")


if __name__ == "__main__":
    main()
