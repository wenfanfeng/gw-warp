import numpy as np
import pandas as pd

from gw_warp_nnods.likelihood import LikelihoodPayload, log_population_density_Z
from gw_warp_nnods.model_registry import NATIVE_RECOVERY_MODEL
from gw_warp_nnods.native_flare_diagnostics import (
    _conditional_binwise_sech2_scale,
    _coordinate_flare_mode,
    _joint_binwise_sech2_mode,
    _joint_native_mode,
    _native_theta_to_unit,
    _profile_grid,
    _radial_masks,
    _source_subset,
    _truth_loglike,
    _weighted_exponential_height_fit,
)
def test_source_subset_requires_exact_unique_join():
    parent = pd.DataFrame({"source_id": [1, 2, 3], "Z_original_kpc": [0.1, 0.2, 0.3]})
    detected = pd.DataFrame({"source_id": [3, 1]})
    subset = _source_subset(parent, detected, "test")
    assert set(subset.source_id) == {1, 3}


def test_truth_event_loglike_matches_population_density_sum():
    theta = np.asarray([0.0, 1.0, 7.0, 1.2, 0.1, 0.02, 0.4, 9.0])
    R = np.asarray([8.0, 10.0, 12.0])
    phi = np.asarray([0.2, 1.1, 2.0])
    Z = np.asarray([0.1, -0.2, 0.4])
    payload = LikelihoodPayload(
        R=R,
        phi=phi,
        Z=Z,
        sigma_Z=np.full(len(R), 0.1),
    )
    expected = np.sum(
        log_population_density_Z(theta, NATIVE_RECOVERY_MODEL, R, phi, Z)
    )
    assert np.isclose(
        _truth_loglike(theta, R, phi, Z, payload, use_selection=False),
        expected,
    )


def test_profile_grid_contains_modes_and_respects_prior_bounds():
    grid = _profile_grid(
        values=[2.2, 2.4],
        references=[1.9, 2.3, 2.7],
        bounds=(0.03, 5.0),
        points=21,
    )
    assert np.all(np.diff(grid) > 0.0)
    assert grid[0] >= 0.03
    assert grid[-1] <= 5.0
    assert 2.2 in grid
    assert 2.4 in grid


def test_coordinate_flare_mode_iterates_correlated_coordinates(monkeypatch):
    target = np.log(np.asarray([2.0, 10.0]))
    correlation = 0.8

    def correlated_loglike(theta, R, phi, Z, payload, use_selection):
        delta = np.log(np.asarray(theta[6:8], dtype=float)) - target
        return -len(R) * (
            delta[0] ** 2
            + delta[1] ** 2
            + 2.0 * correlation * delta[0] * delta[1]
        )

    monkeypatch.setattr(
        "gw_warp_nnods.native_flare_diagnostics._truth_loglike",
        correlated_loglike,
    )
    initial = np.asarray([0.0, 1.0, 7.0, 1.2, 0.1, 0.02, 0.5, 25.0])
    coordinates = np.ones(5)
    payload = LikelihoodPayload(
        R=coordinates,
        phi=coordinates,
        Z=coordinates,
        sigma_Z=np.full(len(coordinates), 0.1),
    )
    mode, metadata = _coordinate_flare_mode(
        initial,
        coordinates,
        coordinates,
        coordinates,
        payload,
        label="correlated test",
        use_selection=False,
        maxiter=80,
        max_sweeps=80,
        log_tolerance=1.0e-5,
        scalar_xatol=1.0e-8,
    )
    assert metadata["converged"]
    assert metadata["sweeps"] > 1
    assert np.allclose(mode[6:8], [2.0, 10.0], rtol=2.0e-4)


def test_coordinate_flare_mode_uses_joint_refinement_when_sweeps_are_slow(monkeypatch):
    target = np.log(np.asarray([2.0, 10.0]))
    correlation = 0.97

    def correlated_loglike(theta, R, phi, Z, payload, use_selection):
        delta = np.log(np.asarray(theta[6:8], dtype=float)) - target
        return -len(R) * (
            delta[0] ** 2
            + delta[1] ** 2
            + 2.0 * correlation * delta[0] * delta[1]
        )

    monkeypatch.setattr(
        "gw_warp_nnods.native_flare_diagnostics._truth_loglike",
        correlated_loglike,
    )
    coordinates = np.ones(5)
    payload = LikelihoodPayload(
        R=coordinates,
        phi=coordinates,
        Z=coordinates,
        sigma_Z=np.full(len(coordinates), 0.1),
    )
    mode, metadata = _coordinate_flare_mode(
        np.asarray([0.0, 1.0, 7.0, 1.2, 0.1, 0.02, 0.5, 25.0]),
        coordinates,
        coordinates,
        coordinates,
        payload,
        label="slow correlated test",
        use_selection=False,
        maxiter=80,
        max_sweeps=2,
        log_tolerance=1.0e-5,
        scalar_xatol=1.0e-8,
    )
    assert metadata["converged"]
    assert metadata["joint_refinement"]["used"]
    assert metadata["joint_refinement"]["converged"]
    assert metadata["maximum_log_coordinate_step"] <= 1.0e-5
    assert np.allclose(mode[6:8], [2.0, 10.0], rtol=2.0e-4)


def test_native_unit_transform_and_radial_masks():
    theta = np.asarray([0.1, 1.2, 7.1, 1.4, -0.2, 0.03, 1.8, 11.0])
    unit = _native_theta_to_unit(theta)
    from gw_warp_nnods.likelihood import prior_transform

    recovered = prior_transform(unit, NATIVE_RECOVERY_MODEL)
    assert np.allclose(recovered, theta)
    masks = _radial_masks(np.asarray([0.5, 7.39, 7.4, 15.9]), 7.4)
    assert masks["full"].tolist() == [True, True, True, True]
    assert masks["inner"].tolist() == [True, True, False, False]
    assert masks["outer"].tolist() == [False, False, True, True]


def test_joint_native_mode_recovers_eight_parameter_quadratic(monkeypatch):
    target = np.asarray([0.1, 1.4, 7.2, 1.3, -0.25, 0.04, 1.7, 10.0])
    scale = np.asarray([1.0, 8.0, 8.0, 3.3, 2.0 * np.pi, 0.4, 5.0, 39.0])

    def quadratic_loglike(theta, R, phi, Z, payload, use_selection):
        delta = (np.asarray(theta, dtype=float) - target) / scale
        return -len(R) * np.sum(delta**2)

    monkeypatch.setattr(
        "gw_warp_nnods.native_flare_diagnostics._truth_loglike",
        quadratic_loglike,
    )
    coordinates = np.ones(5)
    payload = LikelihoodPayload(
        R=coordinates,
        phi=coordinates,
        Z=coordinates,
        sigma_Z=np.full(len(coordinates), 0.1),
    )
    mode, metadata = _joint_native_mode(
        [
            np.asarray([0.0, 1.0, 7.0, 1.2, 0.0, 0.0, 1.0, 8.0]),
            np.asarray([0.2, 1.8, 8.0, 1.8, -0.5, 0.08, 2.2, 14.0]),
        ],
        coordinates,
        coordinates,
        coordinates,
        payload,
        label="joint quadratic test",
        maxiter=120,
        xtol=1.0e-7,
        ftol=1.0e-12,
    )
    assert metadata["converged"]
    assert np.allclose(mode, target, rtol=2.0e-4, atol=2.0e-4)


def test_binwise_sech2_modes_recover_synthetic_local_warp_and_height():
    rng = np.random.default_rng(13017)
    count = 12000
    phi = rng.uniform(0.0, 2.0 * np.pi, count)
    truth = np.asarray([0.12, -0.28, 0.43, 1.15])
    probability = rng.uniform(1.0e-6, 1.0 - 1.0e-6, count)
    residual = truth[3] * np.arctanh(2.0 * probability - 1.0)
    Z = truth[0] + truth[1] * np.cos(phi) + truth[2] * np.sin(phi) + residual

    conditional_height, _ = _conditional_binwise_sech2_scale(
        truth[0],
        truth[1],
        truth[2],
        phi,
        Z,
        height_bounds=(0.01, 50.0),
        maxiter=500,
    )
    joint_mode, metadata = _joint_binwise_sech2_mode(
        np.asarray([0.0, -0.1, 0.2, conditional_height]),
        phi,
        Z,
        height_bounds=(0.01, 50.0),
        coefficient_abs_max=50.0,
        maxiter=500,
    )
    assert np.isclose(conditional_height, truth[3], rtol=0.035)
    assert metadata["converged"]
    assert not metadata["height_at_lower_bound"]
    assert not metadata["height_at_upper_bound"]
    assert np.allclose(joint_mode[:3], truth[:3], atol=0.035)
    assert np.isclose(joint_mode[3], truth[3], rtol=0.035)


def test_weighted_exponential_height_fit_recovers_exact_curve():
    R = np.asarray([7.8, 9.2, 11.7, 14.4])
    expected_h0 = 1.7
    expected_Rf = 10.5
    height = expected_h0 * np.exp((R - 8.178) / expected_Rf)
    fit = _weighted_exponential_height_fit(R, height, [50, 100, 75, 60])
    assert np.isclose(fit["h0"], expected_h0)
    assert np.isclose(fit["Rf"], expected_Rf)
    assert fit["n_bins"] == 4
    assert fit["n_sources"] == 285
