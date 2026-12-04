import numpy as np
import pandas as pd

from gw_warp_nnods.native_age_provenance_diagnostics import (
    _age_lookup,
    _quantile_age_edges,
    _role_age_summary,
    _warp_age_cv_one,
)
def test_age_lookup_rejects_absent_or_constant_truth_age():
    parent = pd.DataFrame({"source_id": ["a", "b", "c"]})
    try:
        _age_lookup(parent)
    except KeyError:
        pass
    else:
        raise AssertionError("Absent truth age must fail.")
    parent["age_Gyr"] = 0.0
    try:
        _age_lookup(parent)
    except ValueError:
        pass
    else:
        raise AssertionError("Constant truth age must fail.")


def test_age_summary_recovers_monotonic_hot_membership_and_selection():
    count = 1000
    age = np.linspace(0.1, 12.0, count)
    base = pd.DataFrame(
        {
            "source_id": np.arange(count).astype(str),
            "simulation_truth_age_gyr": age,
            "signed_standardized_residual": age / 4.0,
            "hot_component_probability": 1.0 / (1.0 + np.exp(-(age - 6.0))),
        }
    )
    frames = {
        "full_parent": base,
        "snr_detected_truth": base.iloc[::2].reset_index(drop=True),
        "quality_selected_truth": base.iloc[::4].reset_index(drop=True),
    }
    edges = _quantile_age_edges(age, [0.0, 0.25, 0.5, 0.75, 1.0])
    summary, association = _role_age_summary(frames, edges)
    assert association["quality_selected_truth"][
        "spearman_rho_age_vs_hot_probability"
    ] > 0.99
    selected = summary.loc[summary.sample_role == "quality_selected_truth"]
    assert np.allclose(selected["retention_fraction_vs_full_parent"], 0.25, atol=0.01)


def test_age_dependent_warp_cross_validation_detects_phase_interaction():
    generator = np.random.default_rng(9917)
    count = 900
    phi = generator.uniform(0.0, 2.0 * np.pi, count)
    age = generator.uniform(1.0, 11.0, count)
    age_standard = (age - np.mean(age)) / np.std(age)
    Z = (
        0.25 * np.sin(phi)
        + 0.35 * age_standard * np.cos(phi)
        + generator.normal(0.0, 0.12, count)
    )
    population = pd.DataFrame(
        {
            "source_id": np.arange(count).astype(str),
            "R_original_kpc": np.full(count, 10.0),
            "phi_rad": phi,
            "Z_original_kpc": Z,
            "age_Gyr": age,
        }
    )
    lookup = _age_lookup(population)
    mode = pd.Series(
        {
            "R_low_kpc": 9.0,
            "R_high_kpc": 11.0,
            "R_kpc": 10.0,
            "n_parent": count,
            "joint_sech2_height_kpc": 0.2,
        }
    )
    result = _warp_age_cv_one(
        "full_parent", population, mode, lookup, folds=4, seed=18
    )
    assert result["age_m1_amplitude_kpc_per_age_sd"] > 0.25
    assert result["paired_lower95_per_source"] > 0.05
