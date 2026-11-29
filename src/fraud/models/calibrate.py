"""exp-06: calibrate the tuned model's scores (Platt vs isotonic) and draw a reliability curve.

Why: class weight sqrt(28) inflates scores (Brier 0.0247 -> 0.0261), and the decision step sets cost
thresholds on probabilities, so the score must mean P(fraud).
No retraining: uses experiments/scores/<model_exp>.parquet (valid scores).
Fit on early valid (days up to calibration.fit_end_day), evaluate on late valid, so isotonic
cannot just memorize the evaluation rows. (The model itself was tuned/early-stopped on all of
valid, so late-valid numbers are still slightly optimistic.)

Run: uv run python -m fraud.models.calibrate
"""

import json
from datetime import date

import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from fraud.config import load_config
from fraud.db import ROOT, query
from fraud.eval.metrics import model_metrics


def _logit(s) -> np.ndarray:
    # clip only at float64 limits: the tuned model gives ~68% of rows scores < 1e-7, and a wider
    # clip would turn them into ties (ranking lost)
    s = np.clip(np.asarray(s, dtype=float), 1e-300, np.nextafter(1.0, 0.0))
    return np.log(s / (1 - s))[:, None]


def fit_calibrator(method: str, score, y):
    """Fit on (score, y); return f(score) -> calibrated probability."""
    if method == "platt":
        # logistic regression on logit(score): monotone, 2 parameters, ranking unchanged
        lr = LogisticRegression(C=1e6).fit(_logit(score), y)  # C large = no penalty
        return lambda s: lr.predict_proba(_logit(s))[:, 1]
    if method == "isotonic":
        # any monotone step function; flexible but can overfit sparse high-score regions
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(score, y)
        return lambda s: iso.predict(np.asarray(s, dtype=float))
    raise ValueError(f"unknown method {method}")


def main() -> None:
    cfg = load_config()
    c = cfg["calibration"]
    scores = pl.read_parquet(ROOT / "experiments" / "scores" / f"{c['model_exp']}.parquet")
    d = scores.join(query("select transactionid, day from staging.stg_transactions"),
                    on="transactionid")
    assert d.height == scores.height
    fit = d.filter(pl.col("day") <= c["fit_end_day"])
    ev = d.filter(pl.col("day") > c["fit_end_day"])
    print(f"fit: {fit.height} rows (days {fit['day'].min()}-{fit['day'].max()}), "
          f"evaluate: {ev.height} rows (days {ev['day'].min()}-{ev['day'].max()})")

    y = ev["isfraud"].to_numpy()
    probs = {"raw": ev["score"].to_numpy()}
    for m in ("platt", "isotonic"):
        probs[m] = fit_calibrator(m, fit["score"], fit["isfraud"])(ev["score"])

    results = {}
    for name, p in probs.items():
        m = model_metrics(y, p, ev["transactionamt"], cfg["eval"]["fpr_target"])
        results[name] = {**m, "log_loss": float(log_loss(y, p)), "mean_prob": float(p.mean())}
    print(f"actual fraud rate (late valid): {y.mean():.4f}")
    print(f"{'method':9s} {'brier':>8s} {'log_loss':>9s} {'mean_prob':>10s} {'pr_auc':>7s}")
    for name, r in results.items():
        print(f"{name:9s} {r['brier']:8.5f} {r['log_loss']:9.5f} {r['mean_prob']:10.4f} "
              f"{r['pr_auc']:7.4f}")

    # reliability curve: equal-count bins, log axes because most scores are tiny
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for name, p in probs.items():
        frac, mean_pred = calibration_curve(y, p, n_bins=c["n_bins"], strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", ms=3, label=name)
    ax.plot([1e-4, 1], [1e-4, 1], "k--", lw=1, label="perfect")
    ax.set(xscale="log", yscale="log", xlabel="mean predicted probability",
           ylabel="actual fraud rate",
           title=f"exp-06 reliability ({c['model_exp']}, late valid)")
    ax.legend()
    fig.tight_layout()
    png = ROOT / "experiments" / "exp-06_reliability.png"
    fig.savefig(png, dpi=120)
    print(f"saved {png.relative_to(ROOT)}")

    out = {
        "exp_id": "exp-06",
        "date": date.today().isoformat(),
        "description": f"calibration of {c['model_exp']} scores: fit on valid days "
                       f"<= {c['fit_end_day']}, evaluate on later valid days",
        "split": "valid (late)",
        "n_fit": fit.height,
        "results": results,
        "config": c,
    }
    (ROOT / "experiments" / "exp-06.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
