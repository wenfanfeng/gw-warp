import numpy as np

from gw_warp_nnods.native_vertical_mixture_diagnostics import (
    _cross_validated_log_scores,
    _fit_vertical_model,
    _hot_membership_probability,
    _model_survival,
)
def _sech2_sample(scale, probability):
    return float(scale) * np.arctanh(2.0 * probability - 1.0)


def test_double_sech2_fit_recovers_ordered_mixture_and_membership():
    generator = np.random.default_rng(8123)
    count = 12000
    hot_fraction = 0.22
    is_hot = generator.random(count) < hot_fraction
    probability = np.clip(generator.random(count), 1.0e-8, 1.0 - 1.0e-8)
    values = np.where(
        is_hot,
        _sech2_sample(3.0, probability),
        _sech2_sample(0.75, probability),
    )
    fitted = _fit_vertical_model(values, "double_sech2")
    assert fitted["converged"]
    assert 3.0 < fitted["scale_ratio"] < 5.5
    assert 0.15 < fitted["hot_fraction"] < 0.30
    membership = _hot_membership_probability(values, fitted)
    assert np.mean(membership[np.abs(values) > 5.0]) > 0.85
    assert np.all((membership > 0.0) & (membership < 1.0))


def test_cross_validated_double_mixture_beats_single_for_clear_mixture():
    generator = np.random.default_rng(911)
    count = 4000
    is_hot = generator.random(count) < 0.25
    probability = np.clip(generator.random(count), 1.0e-8, 1.0 - 1.0e-8)
    values = np.where(
        is_hot,
        _sech2_sample(3.5, probability),
        _sech2_sample(0.7, probability),
    )
    single = _cross_validated_log_scores(values, "single_sech2", 4, 17)
    mixture = _cross_validated_log_scores(values, "double_sech2", 4, 17)
    assert np.mean(mixture - single) > 0.03


def test_model_survival_is_normalised_and_monotonic():
    grid = np.linspace(0.0, 8.0, 101)
    fitted = {
        "cold_scale": 0.7,
        "hot_scale": 2.8,
        "hot_fraction": 0.2,
    }
    survival = _model_survival(grid, "double_sech2", fitted)
    assert np.isclose(survival[0], 1.0)
    assert np.all(np.diff(survival) <= 0.0)
    assert survival[-1] < 0.01
