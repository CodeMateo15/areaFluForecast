import numpy as np
import pandas as pd
from scipy.stats import norm

from areafluforecast.intervals import QUANTILE_COLUMNS, QUANTILE_LEVELS, fit_intervals
from areafluforecast.scoring import (
    add_cell_scores,
    compare_to_reference,
    diebold_mariano,
    holm,
    interval_score,
    wis_from_quantiles,
)


def test_wis_equals_interval_form():
    """2 x mean pinball == the Bracher et al. interval form with the same levels."""
    rng = np.random.default_rng(1)
    actual = rng.uniform(0, 50, 200)
    q = np.sort(rng.uniform(0, 60, (200, len(QUANTILE_LEVELS))), axis=1)
    levels = np.asarray(QUANTILE_LEVELS)
    median = q[:, levels.tolist().index(0.5)]
    k = (len(levels) - 1) // 2
    total = 0.5 * np.abs(actual - median)
    for i in range(k):
        alpha = 2 * levels[i]
        total += alpha / 2 * interval_score(actual, q[:, i], q[:, -1 - i], alpha)
    interval_form = total / (k + 0.5)
    np.testing.assert_allclose(wis_from_quantiles(actual, q), interval_form, rtol=1e-12)


def test_perfect_forecast_scores_zero():
    actual = np.array([3.0, 7.0])
    q = np.repeat(actual[:, None], len(QUANTILE_LEVELS), axis=1)
    np.testing.assert_allclose(wis_from_quantiles(actual, q), 0.0)


def test_diebold_mariano_and_holm():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.1, 60)
    b = a + 0.5
    result = diebold_mariano(a, b, horizon=1)
    assert result.mean_difference < 0 and result.p_value < 1e-6
    same = diebold_mariano(a, a, horizon=2)
    assert same.p_value == 1.0
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_intervals_cover_95_on_validation():
    rng = np.random.default_rng(3)
    predicted = rng.uniform(1, 60, 2000)
    actual = predicted + rng.normal(0, 1 + 0.1 * predicted)
    model = fit_intervals(predicted, actual, np.ones(2000, int))
    lower, upper = model.bounds(predicted, np.ones(2000, int))
    coverage = ((actual >= lower) & (actual <= upper)).mean()
    assert abs(coverage - 0.95) < 0.01
    q = model.quantiles(predicted, np.ones(2000, int))
    assert np.all(np.diff(q, axis=1) >= 0)


def test_interval_quantiles_ignore_nonfinite_epistemic_rows():
    """NaN epistemic variance on some validation rows must not turn every quantile into NaN."""
    rng = np.random.default_rng(7)
    predicted = rng.uniform(5.0, 50.0, 120)
    actual = predicted + rng.normal(0.0, 4.0, 120)
    horizon = np.ones(120, dtype=int)
    epistemic = np.full(120, 4.0)
    epistemic[[3, 17, 42]] = np.nan

    model = fit_intervals(predicted, actual, horizon, epistemic=epistemic)
    keep = np.isfinite(epistemic)
    variance = model.alpha[1] + model.beta[1] * predicted[keep] + epistemic[keep]
    scale = np.maximum(np.sqrt(np.maximum(variance, 1e-12)), model.scale_floor[1])
    expected_z = np.quantile((actual[keep] - predicted[keep]) / scale, QUANTILE_LEVELS)

    test_pred = np.array([10.0, 25.0, 40.0])
    test_h = np.ones(3, dtype=int)
    test_epi = np.full(3, 4.0)
    q = model.quantiles(test_pred, test_h, epistemic=test_epi)
    t_var = model.alpha[1] + model.beta[1] * test_pred + test_epi
    t_scale = np.maximum(np.sqrt(np.maximum(t_var, 1e-12)), model.scale_floor[1])
    expected = test_pred[:, None] + t_scale[:, None] * expected_z[None, :]
    np.testing.assert_allclose(q, np.maximum(expected, 0.0), rtol=1e-12, atol=1e-12)


def test_interval_quantiles_fall_back_when_horizon_epistemic_all_nan():
    """A horizon with no finite epistemic variance uses its Gaussian fallback, not NaNs."""
    rng = np.random.default_rng(11)
    predicted = rng.uniform(5.0, 50.0, 200)
    actual = predicted + rng.normal(0.0, 4.0, 200)
    horizon = np.repeat([1, 2], 100)
    epistemic = np.full(200, 4.0)
    epistemic[horizon == 1] = np.nan

    model = fit_intervals(predicted, actual, horizon, epistemic=epistemic)
    test_pred = np.array([10.0, 25.0])
    test_h = np.array([1, 2], dtype=int)
    test_epi = np.full(2, 4.0)
    q = model.quantiles(test_pred, test_h, epistemic=test_epi)
    assert np.isfinite(q).all()
    assert np.all(np.diff(q, axis=1) >= 0)

    # Horizon 1 has no empirical z quantiles, so it falls back to kappa-scaled Gaussian z.
    t_var = model.alpha[1] + model.beta[1] * test_pred[0] + test_epi[0]
    t_scale = max(np.sqrt(max(t_var, 1e-12)), model.scale_floor[1])
    expected_first = test_pred[0] + t_scale * model.kappa[1] * norm.ppf(QUANTILE_LEVELS)
    np.testing.assert_allclose(q[0], np.maximum(expected_first, 0.0), rtol=1e-12, atol=1e-12)


def _frame(model, offset, weeks=40):
    dates = pd.date_range("2023-01-01", periods=weeks, freq="7D")
    rows = []
    for d in dates:
        for area in "ab":
            actual = 10.0
            row = {"model": model, "season": "s", "target_date": d, "area": area, "horizon": 1,
                   "actual": actual, "predicted": actual + offset, "lower": actual + offset - 2,
                   "upper": actual + offset + 2}
            row.update({c: actual + offset for c in QUANTILE_COLUMNS})
            rows.append(row)
    return pd.DataFrame(rows)


def test_compare_to_reference():
    rng = np.random.default_rng(0)
    frames = [_frame("persistence", 3.0), _frame("good", 0.5)]
    scored = add_cell_scores(pd.concat(frames, ignore_index=True))
    scored.loc[scored["model"] == "good", "wis"] += rng.normal(0, 0.05, 80)
    table = compare_to_reference(scored)
    row = table.iloc[0]
    assert row["model"] == "good" and row["relative_wis"] < 0.3 and row["p_holm"] < 0.001
