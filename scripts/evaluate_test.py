"""Score every model once on the held-out test customers.

    python scripts/evaluate_test.py

This is the only script that reads the test set. Every choice was made before it
runs, on the validation customers only:

  * the models and their settings (train_baselines.py, train_gru.py,
    train_transformer.py), including early stopping;
  * which blend is the "final model": the candidate blend with the best
    validation score, picked at the top of this script before any test
    prediction is made.

The test customers were split off at the start (make_split.py), stratified on
the label, and have not been used for training, early stopping or any decision.
So these scores are an honest estimate of how the models do on new customers,
unlike the validation scores, which are slightly optimistic because early
stopping and the blend choice used them.

Logistic regression was not saved by train_baselines.py, so it is refitted here
on the same training customers with the same settings; it has no early stopping,
so the refit is identical to the original.

Writes data/preds/<model>_test.parquet (used later by the explanation scripts
and the demo app). The script refuses to run a second time unless --again is
given, so the test set is not quietly used for tuning.
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from audit_data import ID, TARGET
from build_features import AGG_FILE
from metric import amex_components
from train_baselines import CAT_COLS, PREDS, RESULTS, LogRegPrep, bootstrap, shift_categories
from train_gru import MODELS, SEQ, GRUModel, load, predict
from train_transformer import TransformerModel

DONE = RESULTS / "test-done.json"


def rank(p):
    return pd.Series(p).rank(pct=True).to_numpy()


def ci(y, p):
    lo, hi = np.percentile(bootstrap(y, p), [2.5, 97.5])
    return f"{lo:.4f} - {hi:.4f}"


def valid_preds() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    names = {"LightGBM": "lightgbm_none", "GRU": "gru", "Transformer": "transformer"}
    frames = {k: pd.read_parquet(PREDS / f"{v}_valid.parquet").set_index(ID) for k, v in names.items()}
    ids = frames["LightGBM"].index
    y = frames["LightGBM"][TARGET].to_numpy()
    return y, {k: f.loc[ids, "pred"].to_numpy() for k, f in frames.items()}


BLENDS = {
    "Blend: LightGBM + GRU": ["LightGBM", "GRU"],
    "Blend: LightGBM + Transformer": ["LightGBM", "Transformer"],
    "Blend: all three": ["LightGBM", "GRU", "Transformer"],
}


def blend(preds: dict[str, np.ndarray], members: list[str]) -> np.ndarray:
    return sum(rank(preds[m]) for m in members) / len(members)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--again", action="store_true", help="allow a second run on the test set")
    args = parser.parse_args()
    if DONE.exists() and not args.again:
        raise SystemExit(f"The test set was already scored ({DONE}). Use --again only to reproduce, not to tune.")

    # 1. Choose the final blend on validation only.
    vy, vp = valid_preds()
    vscores = {name: amex_components(vy, blend(vp, m))["score"] for name, m in BLENDS.items()}
    final = max(vscores, key=vscores.get)
    print("## Final blend, chosen on validation before the test set is read\n")
    print(pd.DataFrame([{"Blend": k, "Validation score": f"{v:.4f}"} for k, v in vscores.items()])
          .to_markdown(index=False))
    print(f"\nChosen: **{final}**.\n")

    # 2. Predictions on the test customers.
    torch.set_grad_enabled(False)
    meta = json.loads((SEQ / "meta.json").read_text())
    tx, tcat, tlen, ty, tids = load("test")
    ty = ty.astype(int)
    tp = {}
    for name, cls, file in [("GRU", GRUModel, "gru.pt"), ("Transformer", TransformerModel, "transformer.pt")]:
        model = cls(tx.shape[2], meta["cardinality"])
        model.load_state_dict(torch.load(MODELS / file))
        tp[name] = predict(model, tx, tcat, tlen)

    agg = pd.read_parquet(AGG_FILE)
    features = [c for c in agg.columns if c not in (ID, TARGET, "split")]
    test = agg[agg["split"] == "test"].set_index(ID).loc[tids].reset_index()
    assert (test[TARGET].to_numpy() == ty).all(), "test customers must line up across the two views"

    booster = lgb.Booster(model_file=str(RESULTS / "lightgbm_none.txt"))
    tp["LightGBM"] = booster.predict(shift_categories(test)[features])

    train = agg[agg["split"] == "train"].reset_index(drop=True)
    del agg
    prep = LogRegPrep().fit(train, [c for c in features if c not in CAT_COLS])
    logreg = LogisticRegression(max_iter=500, C=0.1).fit(prep.transform(train), train[TARGET].to_numpy())
    del train
    tp["Logistic regression"] = logreg.predict_proba(prep.transform(test))[:, 1]

    for name in BLENDS:
        tp[name] = blend(tp, BLENDS[name])

    PREDS.mkdir(parents=True, exist_ok=True)
    for name in ["Logistic regression", "LightGBM", "GRU", "Transformer", final]:
        key = "final_blend" if name == final else name.lower().replace(" ", "_")
        pd.DataFrame({ID: tids, TARGET: ty, "pred": tp[name]}).to_parquet(PREDS / f"{key}_test.parquet", index=False)

    # 3. Scores.
    order = ["Logistic regression", "LightGBM", "GRU", "Transformer", *BLENDS]
    rows = []
    for name in order:
        parts = amex_components(ty, tp[name])
        rows.append({"Model": name + (" (final)" if name == final else ""), "Score": f"{parts['score']:.4f}",
                     "95% CI": ci(ty, tp[name]), "Gini": f"{parts['gini']:.4f}", "Top 4%": f"{parts['top_four']:.4f}"})
    print(f"## Test set: {len(ty):,} customers never used before\n")
    print(pd.DataFrame(rows).to_markdown(index=False))

    print()
    for a, b in [("LightGBM", "Logistic regression"), ("GRU", "LightGBM"), ("Transformer", "LightGBM"),
                 ("Transformer", "GRU"), (final, "LightGBM")]:
        diff = bootstrap(ty, tp[a], tp[b])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"{a} minus {b}: {diff.mean():+.4f}, 95% CI {lo:+.4f} to {hi:+.4f} (paired bootstrap).")

    L = tlen.numpy()
    rows = []
    for label, sel in [("All 13 months", L == 13), ("6 to 12 months", (L >= 6) & (L < 13)),
                       ("1 to 5 months", L < 6)]:
        row = {"History": label, "Customers": f"{sel.sum():,}", "Default rate": f"{100 * ty[sel].mean():.1f}%"}
        for name in ["LightGBM", "GRU", "Transformer", final]:
            s = amex_components(ty[sel], tp[name][sel])["score"]
            row[name if name != final else "Final blend"] = f"{s:.4f} ({ci(ty[sel], tp[name][sel])})"
        rows.append(row)
    print("\n## Test set by history length (score, 95% CI)\n")
    print(pd.DataFrame(rows).to_markdown(index=False))

    RESULTS.mkdir(parents=True, exist_ok=True)
    DONE.write_text(json.dumps({"final": final, "scores": {k: amex_components(ty, v)["score"] for k, v in tp.items()}},
                               indent=2))


if __name__ == "__main__":
    main()
