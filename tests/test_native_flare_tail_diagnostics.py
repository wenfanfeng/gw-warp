import numpy as np
import pandas as pd

from gw_warp_nnods.native_flare_tail_diagnostics import (
    _native_residual_tail_tables,
    _sech2_absolute_survival,
    _tail_curve,
    _tail_summary,
)
def test_sech2_absolute_tail_functions_match_quantile_grid():
    count = 20000
    probability = (np.arange(count, dtype=float) + 0.5) / count
    standardized_absolute_residual = np.arctanh(probability)
    thresholds = np.asarray([1.0, 2.0, 3.0, 4.0])
    quantiles = np.asarray([0.9, 0.95, 0.99])
    summary = _tail_summary(
        standardized_absolute_residual,
        thresholds,
        quantiles,
    )
    assert summary["ks_absolute_residual_cdf"] <= 0.51 / count
    for threshold in thresholds:
        label = f"x{threshold:g}".replace(".", "p")
        assert np.isclose(
            summary[f"empirical_survival_{label}"],
            summary[f"sech2_survival_{label}"],
            atol=1.0 / count,
        )
        assert np.isclose(summary[f"tail_ratio_{label}"], 1.0, atol=0.08)
    for probability_value in quantiles:
        label = f"q{100.0 * probability_value:g}".replace(".", "p")
        assert np.isclose(summary[f"quantile_ratio_{label}"], 1.0, atol=1.0e-3)

    grid = np.linspace(0.0, 4.0, 41)
    tail_count, empirical, expected, ratio = _tail_curve(
        standardized_absolute_residual,
        grid,
    )
    assert tail_count.shape == grid.shape
    assert np.allclose(expected, _sech2_absolute_survival(grid))
    assert np.max(np.abs(empirical - expected)) <= 1.0 / count
    well_populated = expected >= _sech2_absolute_survival(3.0)
    assert np.allclose(ratio[well_populated], 1.0, atol=0.015)
def test_native_residual_tail_tables_preserve_bin_and_pooled_counts():
    rows = []
    mode_rows = []
    for low, high, height in ((7.4, 8.9, 1.2), (8.9, 10.4, 1.6)):
        count = 200
        probability = (np.arange(count, dtype=float) + 0.5) / count
        absolute = np.arctanh(probability)
        sign = np.where(np.arange(count) % 2 == 0, -1.0, 1.0)
        phi = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        z0, cosine, sine = 0.1, -0.2, 0.3
        Z = z0 + cosine * np.cos(phi) + sine * np.sin(phi) + sign * height * absolute
        R = np.linspace(low + 0.01, high - 0.01, count)
        rows.extend(zip(R, phi, Z))
        mode_rows.append(
            {
                "sample_role": "full_parent",
                "R_low_kpc": low,
                "R_high_kpc": high,
                "R_kpc": 0.5 * (low + high),
                "n_parent": count,
                "joint_z0_kpc": z0,
                "joint_a1_cos_kpc": cosine,
                "joint_b1_sin_kpc": sine,
                "joint_sech2_height_kpc": height,
            }
        )
    population = pd.DataFrame(
        rows,
        columns=["R_original_kpc", "phi_rad", "Z_original_kpc"],
    )
    summary, curves, standardized = _native_residual_tail_tables(
        {"full_parent": population},
        pd.DataFrame(mode_rows),
        curve_grid=np.linspace(0.0, 4.0, 41),
        thresholds=np.asarray([1.0, 2.0, 3.0, 4.0]),
        quantiles=np.asarray([0.9, 0.95, 0.99]),
    )
    assert len(summary) == 3
    assert summary.loc[summary["radial_scope"] == "radial_bin", "n_sources"].tolist() == [
        200,
        200,
    ]
    assert int(summary.loc[summary["radial_scope"] == "pooled", "n_sources"].iloc[0]) == 400
    assert len(standardized["full_parent"]) == 400
    assert set(curves["radial_scope"]) == {"radial_bin", "pooled"}
