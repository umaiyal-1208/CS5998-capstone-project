"""Credit default risk explorer: the final models, one test customer at a time.

    set AMEX_DATA_DIR=C:/capstone-data
    streamlit run app/app.py

Pick a held-out test customer and see
  * the risk from LightGBM, the GRU and the final blend, with the GRU's MC
    dropout spread,
  * why: the GRU's month-by-month integrated gradients (computed live) and
    LightGBM's top SHAP reasons (computed live),
  * the customer's history of two key variables, P_2 (payment) and B_9 (balance).

Everything is read from files the pipeline scripts wrote; the app trains
nothing. Only test customers are offered, so every prediction shown is for a
customer the models never saw in training.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import lightgbm as lgb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from audit_data import ID, TARGET  # noqa: E402
from build_features import AGG_FILE  # noqa: E402
from explain import base_feature, input_names, integrated_gradients, load_gru  # noqa: E402
from make_figures import BLUE, MUTED, ORANGE, RAMP  # noqa: E402
from train_baselines import PREDS, RESULTS, shift_categories  # noqa: E402
from train_gru import SEQ, load  # noqa: E402

st.set_page_config(page_title="Credit default risk explorer", layout="wide")
DIVERGING = LinearSegmentedColormap.from_list("div", [RAMP[3], BLUE, "#f2f2f2", ORANGE, "#a6400f"])
MONTHS = [str(12 - k) for k in range(12)] + ["Latest"]


@st.cache_resource(show_spinner="Loading test customers and models...")
def resources():
    meta = json.loads((SEQ / "meta.json").read_text())
    tx, tcat, tlen, ty, tids = load("test")
    preds = pd.DataFrame({ID: tids, TARGET: ty.astype(int), "months": tlen.numpy()})
    for name, col in [("lightgbm_test", "lgb"), ("gru_test", "gru"), ("final_blend_test", "blend")]:
        preds[col] = pd.read_parquet(PREDS / f"{name}.parquet")["pred"].to_numpy()
    mc = pd.read_parquet(PREDS / "gru_mc_test.parquet")
    preds["mc_sd"] = mc["sd"].to_numpy()
    preds["blend_pct"] = preds["blend"].rank(pct=True)
    booster = lgb.Booster(model_file=str(RESULTS / "lightgbm_none.txt"))
    agg = pd.read_parquet(AGG_FILE, filters=[("split", "==", "test")]).set_index(ID).loc[tids]
    scores = json.loads((RESULTS / "test-done.json").read_text())
    return meta, tx, tcat, tlen, preds, load_gru(tx.shape[2], meta), booster, agg, scores


meta, tx, tcat, tlen, preds, gru, booster, agg, scores = resources()
names = input_names(meta)


# ---------------------------------------------------------------- choose a customer

st.sidebar.title("Choose a customer")
st.sidebar.caption(f"{len(preds):,} held-out test customers, never used in training.")
group = st.sidebar.radio("Pick from", ["Customers who defaulted", "Customers who paid",
                                       "Short histories (1 to 5 months)", "Any customer"])
pools = {"Customers who defaulted": preds[TARGET] == 1, "Customers who paid": preds[TARGET] == 0,
         "Short histories (1 to 5 months)": preds["months"] <= 5,
         "Any customer": pd.Series(True, index=preds.index)}
pool = np.flatnonzero(pools[group].to_numpy())
if "row" not in st.session_state or st.sidebar.button("Pick another at random", type="primary"):
    st.session_state.row = int(np.random.default_rng().choice(pool))
typed = st.sidebar.text_input("...or paste a customer ID")
if typed:
    hit = np.flatnonzero(preds[ID].to_numpy() == typed.strip())
    if len(hit):
        st.session_state.row = int(hit[0])
    else:
        st.sidebar.error("Not a test customer ID.")
row = st.session_state.row
c = preds.iloc[row]
reveal = st.sidebar.checkbox("Show what actually happened", value=False)


# ---------------------------------------------------------------- risk

st.title("Credit default risk explorer")
st.caption(f"Customer `{c[ID]}` · {int(c['months'])} monthly statements")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Final model (LightGBM + GRU blend)", f"Riskier than {100 * c['blend_pct']:.0f}%",
          help="The blend averages the two models' rankings, so its output is a rank, "
               "not a probability: the share of test customers it rates as less risky.")
k2.metric("LightGBM probability of default", f"{c['lgb']:.1%}")
k3.metric("GRU probability of default", f"{c['gru']:.1%}",
          help="MC dropout: the GRU predicted this customer 10 times with dropout on.")
k3.caption(f"MC dropout spread: ± {c['mc_sd']:.3f}")
if reveal:
    k4.metric("What happened", "Defaulted" if c[TARGET] == 1 else "Paid")
else:
    k4.metric("What happened", "Hidden", help="Tick 'Show what actually happened' in the sidebar.")

high = c["blend_pct"] >= 0.75
st.info(("**High risk.** " if high else "**Lower risk.** ")
        + f"The final model ranks this customer above {100 * c['blend_pct']:.0f}% of test customers. "
        + ("Short histories are the hardest case for every model, so treat this score with extra care."
           if c["months"] <= 5 else ""))


# ---------------------------------------------------------------- why

tab1, tab2, tab3 = st.tabs(["Why: GRU, month by month", "Why: LightGBM's top reasons", "Statement history"])

with tab1:
    idx = torch.tensor([row])
    attr, gap = integrated_gradients(gru, tx[idx], tcat[idx], tlen[idx])
    n = int(c["months"])
    a = pd.DataFrame(attr[0].T, index=names).iloc[:, :n]
    a = a.groupby(a.index.map(base_feature)).sum()
    top = a.abs().sum(axis=1).sort_values(ascending=False).head(10).index
    m = np.full((len(top), 13), np.nan)
    m[:, 13 - n:] = a.loc[top].to_numpy()                       # right-align: latest month at the right
    lim = np.nanmax(np.abs(m))

    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(np.ma.masked_invalid(m), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_facecolor("white")
    ax.set_yticks(range(len(top)), top)
    ax.set_xticks(range(13), MONTHS)
    ax.set_xlabel("Months before the latest statement (blank = no statement)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Orange raises risk, blue lowers it")
    cb.outline.set_visible(False)
    left, right = st.columns([5, 2])
    left.pyplot(fig, width="stretch")
    plt.close(fig)

    month_share = np.abs(a.to_numpy()).sum(axis=0)
    month_share = month_share / month_share.sum()
    latest = month_share[-1]
    peak_feat, peak_month = np.unravel_index(np.nanargmax(m), m.shape)
    right.markdown(
        f"Integrated gradients, computed live for this customer (completeness gap {abs(gap[0]):.3f}). "
        f"The latest statement carries **{latest:.0%}** of the explanation. "
        f"The strongest push towards default is **{top[peak_feat]}** "
        f"{'in the latest month' if peak_month == 12 else f'{12 - peak_month} month(s) before the latest'}.")

with tab2:
    features = booster.feature_name()
    x = shift_categories(agg.iloc[[row]].reset_index())[features]
    contrib = pd.Series(booster.predict(x, pred_contrib=True)[0][:-1], index=features)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.barh(top.index, top.values, color=[ORANGE if v > 0 else BLUE for v in top.values],
            height=0.7, edgecolor="white", linewidth=2)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("SHAP value (log-odds): orange raises risk, blue lowers it")
    ax.grid(axis="y", visible=False)
    left, right = st.columns([5, 2])
    left.pyplot(fig, width="stretch")
    plt.close(fig)
    up = contrib[contrib > 0].sort_values(ascending=False).head(3).index
    right.markdown("Exact TreeSHAP for this customer, computed live from the 1,085 summary features. "
                f"Biggest reasons for risk: **{', '.join(up)}**.")

with tab3:
    seq = tx[row, :n].float().numpy()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, feat, label in [(axes[0], "P_2", "P_2 (payment): lower is riskier"),
                            (axes[1], "B_9", "B_9 (balance): higher is riskier")]:
        j = meta["numeric"].index(feat)
        v = seq[:, j] * meta["std"][feat] + meta["mean"][feat]
        if feat in meta["flagged"]:
            v[seq[:, len(meta["numeric"]) + meta["flagged"].index(feat)] == 1] = np.nan
        ax.plot(range(13 - n, 13), v, color=BLUE, linewidth=2, marker="o", markersize=5)
        ax.set_xticks(range(13), MONTHS, fontsize=8)
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    left, right = st.columns([5, 2])
    left.pyplot(fig, width="stretch")
    plt.close(fig)
    right.caption("Values are the customer's real statements (normalisation undone; missing months left blank). "
               "In the EDA, defaulters' P_2 falls and B_9 rises month after month.")


# ---------------------------------------------------------------- how good are the models

with st.expander("How good are these models? (all 68,837 test customers)"):
    s = scores["scores"]
    st.table(pd.DataFrame({"Model": ["Logistic regression", "LightGBM", "GRU", "Transformer",
                                     "Final: LightGBM + GRU blend"],
                           "Competition score": [f"{s[k]:.4f}" for k in ["Logistic regression", "LightGBM", "GRU",
                                                                         "Transformer", scores["final"]]]}))
    st.caption("Competition metric: half normalised Gini, half the share of defaulters caught in the riskiest 4%. "
               "Each model was scored once on the test set, after every choice was made on validation.")
