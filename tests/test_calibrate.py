import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss

from fraud.models.calibrate import fit_calibrator

rng = np.random.default_rng(0)
P = rng.beta(1, 30, 50_000)                 # true fraud probability, mean ~3%
Y = (rng.random(P.size) < P).astype(int)
INFLATED = np.sqrt(P)                       # same ranking, overconfident (like class weights)


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_fixes_inflated_scores(method):
    cal = fit_calibrator(method, INFLATED, Y)(INFLATED)
    assert brier_score_loss(Y, cal) < brier_score_loss(Y, INFLATED)
    assert cal.mean() == pytest.approx(Y.mean(), abs=0.005)


def test_platt_keeps_ranking():
    # p**3 puts ~13% of scores below 1e-7, like the overfit tuned model (a 1e-7 clip would tie them)
    extreme = INFLATED ** 6
    cal = fit_calibrator("platt", extreme, Y)(extreme)
    assert average_precision_score(Y, cal) == pytest.approx(average_precision_score(Y, extreme))
