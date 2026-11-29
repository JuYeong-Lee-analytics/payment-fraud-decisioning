"""README figures from the committed experiment JSONs (no training, no database).

Run: uv run python -m fraud.eval.figures   -> reports/figures/*.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fraud.db import ROOT

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # validated categorical slots 1-3
NEUTRAL = "#b9b8b2"
OUT = ROOT / "reports" / "figures"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
})


def _load(name: str) -> dict:
    return json.loads((ROOT / "experiments" / f"{name}.json").read_text(encoding="utf-8"))


def policy_costs() -> None:
    """Test cost saving vs approve-all, per decision policy on the same model score."""
    pol = _load("final")["policies"]
    rows = [("Fixed alert rate\n(top 1% decline, next 4% step-up)", "placeholder_bands"),
            ("Two cost-tuned thresholds", "two_thresholds"),
            ("Per-transaction expected cost", "expected_cost")]
    vals = [pol[k]["cost_saving_vs_approve_all"] * 100 for _, k in rows]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    colors = [NEUTRAL, NEUTRAL, SERIES[0]]
    bars = ax.barh([r for r, _ in rows], vals, color=colors, height=0.55)
    for b, v in zip(bars, vals, strict=True):
        ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color=INK)
    ax.set_xlim(0, 65)
    ax.set_xlabel("Cost saving vs approving everything (test, days 146-182)")
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("Same model score, different decision policy", loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "policy_costs.png", dpi=160)


def label_delay() -> None:
    """Valid PR-AUC per week for label gaps of 0 / 14 / 28 days."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for color, gap in zip(SERIES, (0, 14, 28), strict=True):
        r = _load(f"exp-07_gap{gap}")
        weeks = sorted(r["by_week"], key=int)
        y = [r["by_week"][w] for w in weeks]
        x = [int(w) + 1 for w in weeks]
        label = {0: "0 days (labels instant, unrealistic)", 14: "14 days (main setup)",
                 28: "28 days"}[gap]
        ax.plot(x, y, color=color, lw=2, marker="o", ms=5, label=f"Label gap {label}")
    ax.set_xlabel("Week of the validation period (week 6 has 5 days)")
    ax.set_ylabel("PR-AUC")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("Each extra fortnight of label delay costs PR-AUC; every model decays",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "label_delay.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    policy_costs()
    label_delay()
    print(f"saved {OUT.relative_to(ROOT)}")
