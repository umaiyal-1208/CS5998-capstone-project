"""Draw the figures used in the docs, README and checkpoint video.

    python scripts/make_figures.py

Every figure is drawn from files the other scripts wrote (the raw data, the
audit's columns.csv, saved validation predictions, the saved LightGBM model and
the GRU training log), so rerunning this after any change redraws them from the
new results. Figures are saved to docs/figures/.
"""
from __future__ import annotations

import re

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from audit_data import AUDIT, DATE, GROUPS, ID, TARGET  # noqa: E402
from metric import amex_components  # noqa: E402
from paths import DATA, REPO_ROOT, TRAIN_LABELS, TRAIN_PARQUET  # noqa: E402
from train_baselines import PREDS, RESULTS, bootstrap  # noqa: E402

OUT = REPO_ROOT / "docs" / "figures"

BLUE, ORANGE = "#257de0", "#f47230"        # categorical slots 1 and 2
RAMP = ["#b6d5f8", "#6aabf1", "#2370cd", "#0e3d7e"]  # sequential blue, light to dark
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print(f"  {name}")


def default_by_history(labels: pd.DataFrame, counts: pd.Series) -> None:
    df = labels.assign(n=labels[ID].map(counts))
    g = df.groupby("n")[TARGET].agg(["mean", "size"])
    overall = df[TARGET].mean()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(g.index, 100 * g["mean"], color=BLUE, width=0.7, edgecolor="white", linewidth=2)
    ax.axhline(100 * overall, color=MUTED, linestyle="--", linewidth=1,
               label=f"All customers: {100 * overall:.1f}%")
    ax.legend(loc="upper left")
    for n in (1, 13):
        ax.text(n, 100 * g.loc[n, "mean"] + 1, f"{g.loc[n, 'size']:,}\ncustomers",
                ha="center", fontsize=8, color=MUTED)
    ax.set_xticks(range(1, 14))
    ax.set_xlabel("Statements in the customer's history")
    ax.set_ylabel("Default rate (%)")
    ax.set_ylim(0, 60)
    ax.grid(axis="x", visible=False)
    ax.set_title("Customers with shorter histories default more often")
    save(fig, "default_by_history.png")


def missing_by_family() -> None:
    cols = pd.read_csv(AUDIT / "columns.csv")
    bands = pd.cut(cols["missing_share"], [-0.001, 0, 0.10, 0.50, 1.0],
                   labels=["None", "Up to 10%", "10% to 50%", "Over 50%"])
    table = pd.crosstab(cols["group"], bands)
    table = table.loc[table.sum(axis=1).sort_values().index]

    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(len(table))
    for band, color in zip(table.columns, RAMP):
        ax.barh(table.index, table[band], left=left, color=color, edgecolor="white",
                linewidth=2, height=0.6, label=band)
        left += table[band].to_numpy()
    for i, total in enumerate(left):
        ax.text(total + 1, i, f"{int(total)}", va="center", fontsize=9, color=MUTED)
    ax.set_xlabel("Number of features (missing = NaN, or -1 in integer columns)")
    ax.grid(axis="y", visible=False)
    ax.legend(title="Share of statements missing", ncols=4, loc="lower right",
              bbox_to_anchor=(1, 1.02), fontsize=8, title_fontsize=8)
    ax.set_title("Missing values by feature family", pad=34)
    save(fig, "missing_by_family.png")


def trajectories(labels: pd.DataFrame) -> None:
    st = pd.read_parquet(TRAIN_PARQUET, columns=[ID, DATE, "P_2", "B_9"])
    st = st.sort_values([ID, DATE], kind="stable")
    st["n"] = st.groupby(ID)[DATE].transform("size")
    st = st[st["n"] == 13]  # full histories only, so every month is comparable
    st["month"] = st.groupby(ID).cumcount() - 12  # -12 ... 0 (latest)
    st[TARGET] = st[ID].map(labels.set_index(ID)[TARGET])
    mean = st.groupby(["month", TARGET])[["P_2", "B_9"]].mean().unstack(TARGET)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(axes[0], "P_2", "P_2 (payment)"), (axes[1], "B_9", "B_9 (balance)")]:
        for t, color, name in [(0, BLUE, "Did not default"), (1, ORANGE, "Defaulted")]:
            ax.plot(mean.index, mean[(col, t)], color=color, linewidth=2, marker="o", markersize=4,
                    markeredgecolor="white", label=name)
        ax.set_title(title)
        ax.set_xlabel("Months before the latest statement")
        ax.set_xticks(range(-12, 1, 2))
    axes[0].set_ylabel("Mean value")
    axes[0].legend(loc="center left")
    fig.suptitle("Defaulters drift away from non-defaulters over the 13 months "
                 "(customers with full histories)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    save(fig, "trajectories.png")


def model_scores() -> None:
    def load(name):
        return pd.read_parquet(PREDS / f"{name}_valid.parquet").set_index(ID).sort_index()

    lr, lgbm, gru = load("logreg_none"), load("lightgbm_none"), load("gru")
    y = lgbm[TARGET].to_numpy()
    rank = lambda p: pd.Series(p).rank(pct=True).to_numpy()  # noqa: E731
    models = {
        "Logistic regression": lr["pred"].to_numpy(),
        "LightGBM": lgbm["pred"].to_numpy(),
        "GRU": gru["pred"].to_numpy(),
        "GRU + LightGBM blend": (rank(gru["pred"].to_numpy()) + rank(lgbm["pred"].to_numpy())) / 2,
    }
    rows = []
    for name, p in models.items():
        lo, hi = np.percentile(bootstrap(y, p), [2.5, 97.5])
        rows.append((name, amex_components(y, p)["score"], lo, hi))

    fig, ax = plt.subplots(figsize=(8, 3.2))
    for i, (name, s, lo, hi) in enumerate(rows):
        kind = "Baseline" if i < 2 else "Sequence model"
        color = BLUE if i < 2 else ORANGE
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(s, i, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2,
                label=kind if i in (0, 2) else None)
        ax.text(hi + 0.0008, i, f"{s:.4f}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Competition metric on 68,837 validation customers (dot = score, line = 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.768, 0.806)
    ax.legend(loc="lower left")
    ax.set_title("Blending the GRU with LightGBM beats either model alone")
    save(fig, "model_scores.png")


def gru_learning_curve() -> None:
    text = (RESULTS / "gru-output.md").read_text()
    rows = re.findall(r"^\| (\d+) \| ([\d.]+) \| ([\d.]+) \|", text, flags=re.M)
    ep = [int(r[0]) for r in rows]
    loss = [float(r[1]) for r in rows]
    score = [float(r[2]) for r in rows]
    best = ep[int(np.argmax(score))]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(ep, loss, color=BLUE, linewidth=2, marker="o", markersize=4, markeredgecolor="white")
    axes[0].set_title("Training loss keeps falling")
    axes[0].set_ylabel("Binary cross-entropy")
    axes[1].plot(ep, score, color=BLUE, linewidth=2, marker="o", markersize=4, markeredgecolor="white")
    axes[1].axvline(best, color=MUTED, linestyle="--", linewidth=1)
    axes[1].text(best + 0.15, min(score), f"best epoch {best}\nweights kept", color=MUTED, fontsize=9)
    axes[1].axhline(0.7907, color=ORANGE, linewidth=1)
    axes[1].text(1, 0.7907 + 0.0003, "LightGBM 0.7907", color=TEXT, fontsize=9)
    axes[1].set_ylim(min(score) - 0.001, 0.7925)
    axes[1].set_title("Validation score peaks, then the GRU overfits")
    axes[1].set_ylabel("Competition metric")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xticks(ep)
    fig.tight_layout()
    save(fig, "gru_learning_curve.png")


def importance_by_family() -> None:
    model = lgb.Booster(model_file=str(RESULTS / "lightgbm_none.txt"))
    gain = pd.Series(model.feature_importance("gain"), index=model.feature_name())
    fam = gain.index.map(lambda c: "History length" if c == "n_statements" else GROUPS.get(c.split("_")[0], "?"))
    share = (100 * gain.groupby(fam).sum() / gain.sum()).sort_values()
    share = share[share > 0.05]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(share.index, share.values, color=BLUE, height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(share.values):
        ax.text(v + 0.5, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlabel("Share of LightGBM's total split gain (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Payment and balance features carry most of the signal")
    save(fig, "importance_by_family.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(TRAIN_LABELS)
    counts = pd.read_parquet(TRAIN_PARQUET, columns=[ID])[ID].value_counts()
    print(f"Writing figures to {OUT}")
    default_by_history(labels, counts)
    missing_by_family()
    trajectories(labels)
    importance_by_family()
    model_scores()
    gru_learning_curve()


if __name__ == "__main__":
    main()
