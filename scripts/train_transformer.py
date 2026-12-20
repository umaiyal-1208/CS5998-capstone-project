"""Train a Transformer encoder over each customer's statements.

    python scripts/train_transformer.py                 # full training run
    python scripts/train_transformer.py --sample 0.1    # quick run on 10% of training customers

This is the project's second improved model. The GRU reads the months strictly
in order and has to squeeze everything it has seen into one hidden state. Self-
attention instead lets every month look at every other month directly, so a
pattern like "this month's balance against the balance six months ago" is one
step away rather than six. With only 13 months per customer attention is cheap,
so this costs about the same as the GRU on a laptop CPU.

Architecture, per month (the same input layer as the GRU, for a fair comparison):
    11 category codes -> one small embedding each (4 numbers per category)
    [289 numeric inputs, 44 embedding values] -> linear layer -> LayerNorm -> ReLU -> 128
    + a learned embedding of the month's position, counted back from the
      customer's latest statement (0 = latest, 1 = one month before, ...)
then over the months:
    2 pre-norm Transformer encoder layers, 4 attention heads, feed-forward 256,
    dropout 0.2; padded months are hidden from attention with a key padding mask
and from the encoded months:
    [latest month's vector, mean over real months] -> dropout -> 64 -> ReLU -> dropout -> 1 logit

Why count positions back from the latest statement: sequences are padded at the
end, so counting from the first statement would put a 3-month customer's latest
month at position 2 and a 13-month customer's at position 12. All customers'
latest statements fall in the same few weeks before the default window, so
"months before the latest statement" means the same thing for every customer.

Training is identical to the GRU (binary cross-entropy, AdamW, batch 512, metric-
based early stopping on the validation customers, patience 3) so that any
difference comes from the architecture. The test set is not loaded.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from audit_data import ID, TARGET
from metric import amex_components
from paths import DATA
from train_baselines import PREDS, bootstrap
from train_gru import BATCH, DROPOUT, EMBED, HIDDEN, LR, MAX_EPOCHS, MODELS, PATIENCE, SEED, SEQ, load, predict

HEADS = 4
LAYERS = 2
FF = 256
MAX_LEN = 13


class TransformerModel(nn.Module):
    def __init__(self, n_inputs: int, cardinality: list[int]):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(k, EMBED) for k in cardinality)
        self.project = nn.Sequential(
            nn.Linear(n_inputs + EMBED * len(cardinality), HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.ReLU(),
        )
        self.position = nn.Embedding(MAX_LEN, HIDDEN)
        layer = nn.TransformerEncoderLayer(HIDDEN, HEADS, FF, DROPOUT, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, LAYERS, norm=nn.LayerNorm(HIDDEN), enable_nested_tensor=False)
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT), nn.Linear(2 * HIDDEN, 64), nn.ReLU(),
            nn.Dropout(DROPOUT), nn.Linear(64, 1),
        )

    def forward(self, x, cat, lengths):
        steps = torch.arange(x.shape[1], device=x.device)
        real = steps[None, :] < lengths[:, None]                       # (batch, 13) True for real months
        back = (lengths[:, None] - 1 - steps[None, :]).clamp(min=0)    # months before the latest statement

        emb = [e(cat[..., k]) for k, e in enumerate(self.embeddings)]
        h = self.project(torch.cat([x, *emb], dim=-1)) + self.position(back)
        h = self.encoder(h, src_key_padding_mask=~real)

        last = h[torch.arange(len(h)), lengths - 1]                    # the latest real month
        w = real.unsqueeze(-1).float()
        mean = (h * w).sum(1) / w.sum(1)                               # average over real months only
        return self.head(torch.cat([last, mean], dim=-1)).squeeze(-1)


def rank(p):
    return pd.Series(p).rank(pct=True).to_numpy()


def compare(valid_ids, y, p_tf, lengths) -> None:
    def preds(name):
        df = pd.read_parquet(PREDS / f"{name}_valid.parquet").set_index(ID).loc[valid_ids]
        assert (df[TARGET].to_numpy() == y).all(), "validation customers must line up"
        return df["pred"].to_numpy()

    p_lgb, p_gru = preds("lightgbm_none"), preds("gru")
    models = [("LightGBM (best baseline)", p_lgb), ("GRU", p_gru), ("Transformer", p_tf),
              ("Blend: LightGBM + GRU", (rank(p_lgb) + rank(p_gru)) / 2),
              ("Blend: LightGBM + Transformer", (rank(p_lgb) + rank(p_tf)) / 2),
              ("Blend: all three", (rank(p_lgb) + rank(p_gru) + rank(p_tf)) / 3)]
    rows = []
    for name, p in models:
        parts = amex_components(y, p)
        lo, hi = np.percentile(bootstrap(y, p), [2.5, 97.5])
        rows.append({"Model": name, "Score": f"{parts['score']:.4f}", "95% CI": f"{lo:.4f} - {hi:.4f}",
                     "Gini": f"{parts['gini']:.4f}", "Top 4%": f"{parts['top_four']:.4f}"})
    print("\n## Transformer against LightGBM and the GRU\n")
    print(f"Same {len(y):,} validation customers for every row.\n")
    print(pd.DataFrame(rows).to_markdown(index=False))

    print()
    for name, a, b in [("Transformer minus LightGBM", p_tf, p_lgb), ("Transformer minus GRU", p_tf, p_gru),
                       ("All-three blend minus LightGBM", models[5][1], p_lgb),
                       ("All-three blend minus LightGBM + GRU blend", models[5][1], models[3][1])]:
        diff = bootstrap(y, a, b)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        print(f"{name}: {diff.mean():+.4f}, 95% CI {lo:+.4f} to {hi:+.4f} (paired bootstrap); "
              f"ahead in {(diff > 0).mean():.0%} of resamples.")

    # Does attention help where the GRU did not? Split by history length.
    L = lengths.numpy()
    rows = []
    for label, sel in [("All 13 months", L == 13), ("6 to 12 months", (L >= 6) & (L < 13)),
                       ("1 to 5 months", L < 6)]:
        s = {n: amex_components(y[sel], p[sel])["score"] for n, p in models[:3]}
        rows.append({"History": label, "Customers": f"{sel.sum():,}",
                     "LightGBM": f"{s[models[0][0]]:.4f}", "GRU": f"{s['GRU']:.4f}",
                     "Transformer": f"{s['Transformer']:.4f}",
                     "Transformer - LightGBM": f"{s['Transformer'] - s[models[0][0]]:+.4f}"})
    print("\n## By history length\n")
    print(pd.DataFrame(rows).to_markdown(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sample", type=float, default=1.0, help="share of training customers to use")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="maximum epochs")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    meta = json.loads((SEQ / "meta.json").read_text())
    t0 = time.time()

    x, cat, lengths, y, _ = load("train")
    if args.sample < 1:
        keep = np.sort(rng.choice(len(y), int(len(y) * args.sample), replace=False))
        x, cat, lengths, y = x[keep], cat[keep], lengths[keep], y[keep]
    vx, vcat, vlen, vy, vids = load("valid")
    y_t = torch.from_numpy(y)
    print(f"Train {len(y):,} customers, validation {len(vy):,}; "
          f"{x.shape[1]} months x {x.shape[2]} inputs + {cat.shape[2]} categories "
          f"({time.time() - t0:.0f}s to load). {torch.get_num_threads()} CPU threads.\n")

    model = TransformerModel(x.shape[2], meta["cardinality"])
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = nn.BCEWithLogitsLoss()
    print(f"Transformer with {n_params:,} parameters.\n")
    print("| Epoch | Train loss | Valid score | Gini | Top 4% | LR | Minutes |")
    print("|---:|---:|---:|---:|---:|---:|---:|")

    MODELS.mkdir(parents=True, exist_ok=True)
    out = MODELS / ("transformer.pt" if args.sample == 1 else "transformer_sample.pt")
    best, best_epoch, since_best = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        model.train()
        order = torch.from_numpy(rng.permutation(len(y)))
        total = 0.0
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            loss = loss_fn(model(x[idx].float(), cat[idx], lengths[idx]), y_t[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)

        parts = amex_components(vy, predict(model, vx, vcat, vlen))
        lr = opt.param_groups[0]["lr"]
        sched.step(parts["score"])
        print(f"| {epoch} | {total / len(y):.4f} | {parts['score']:.4f} | {parts['gini']:.4f} | "
              f"{parts['top_four']:.4f} | {lr:.0e} | {(time.time() - t) / 60:.1f} |", flush=True)

        if parts["score"] > best:
            best, best_epoch, since_best = parts["score"], epoch, 0
            torch.save(model.state_dict(), out)
        else:
            since_best += 1
            if since_best >= PATIENCE:
                break

    print(f"\nBest epoch {best_epoch}: validation score {best:.4f}. "
          f"Training took {(time.time() - t0) / 60:.0f} minutes.")
    model.load_state_dict(torch.load(out))
    p = predict(model, vx, vcat, vlen)

    if args.sample == 1:
        PREDS.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({ID: vids, TARGET: vy.astype(int), "pred": p}).to_parquet(
            PREDS / "transformer_valid.parquet", index=False)
    compare(vids, vy.astype(int), p, vlen)


if __name__ == "__main__":
    main()
