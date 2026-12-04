from __future__ import annotations

import numpy as np

from gw_warp_nnods.fisher import fisher_config_fingerprint
from gw_warp_nnods.likelihood import (
    LikelihoodPayload,
    likelihood_config_fingerprint,
    load_likelihood_payload,
    save_likelihood_payload,
)


def test_likelihood_fingerprint_tracks_measurement_fisher_configuration():
    base = {
        "fisher": {
            "covariance_semantics": "measurement_likelihood",
            "prior_precision_scale": 0.0,
            "n_time_samples": 1024,
        }
    }
    changed = {
        "fisher": {
            "covariance_semantics": "measurement_likelihood",
            "prior_precision_scale": 0.0,
            "n_time_samples": 2048,
        }
    }
    assert fisher_config_fingerprint(base) != fisher_config_fingerprint(changed)
    assert likelihood_config_fingerprint(base) != likelihood_config_fingerprint(
        changed
    )


def test_likelihood_payload_round_trip_records_covariance_semantics(tmp_path):
    payload = LikelihoodPayload(
        R=np.asarray([8.0]),
        phi=np.asarray([0.2]),
        Z=np.asarray([0.01]),
        sigma_Z=np.asarray([0.1]),
        coordinate_covariance_semantics="measurement_likelihood",
    )
    path = tmp_path / "payload.npz"
    save_likelihood_payload(payload, path)
    restored = load_likelihood_payload(path)
    assert restored.coordinate_covariance_semantics == "measurement_likelihood"
