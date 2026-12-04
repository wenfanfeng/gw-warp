from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
from scipy.special import logsumexp

from ..likelihood import log_sech2_pdf


NAMES8 = ("z0", "A0", "Rw", "beta", "phi0", "k_phi", "h0", "Rf")
PROFILES = ("single", "double")
DEFAULT_PRIORS = {
    "z0": [-1., 1.], "A0": [0., 8.], "Rw": [4., 12.],
    "beta": [.2, 3.5], "phi0": [-np.pi, np.pi],
    "k_phi": [-np.deg2rad(20.), np.deg2rad(20.)],
    "h0": [.03, 5.], "Rf": [1., 40.],
    "epsilon": [.001, .95], "kappa": [1.01, 20.],
}


def names(profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}")
    return NAMES8 + (("epsilon", "kappa") if profile == "double" else ())


def transform(u, profile, priors):
    u = np.asarray(u, dtype=float)
    if u.shape != (len(names(profile)),) or np.any((u < 0) | (u > 1)):
        raise ValueError("Prior cube has incorrect dimension or bounds")
    result = []
    for x, name in zip(u, names(profile)):
        low, high = priors[name]
        if name in {"h0", "Rf", "kappa"}:
            result.append(np.exp(np.log(low) + x * np.log(high / low)))
        else:
            result.append(low + x * (high - low))
    return np.asarray(result)


def inverse(theta, profile, priors):
    out = []
    for value, name in zip(theta, names(profile)):
        low, high = priors[name]
        if name in {"h0", "Rf", "kappa"}:
            out.append(np.log(value / low) / np.log(high / low))
        else:
            out.append((value - low) / (high - low))
    return np.clip(out, 1e-8, 1 - 1e-8)


def components(theta, R, phi, reference=8.178):
    z0, amplitude, onset, beta, phase, twist, height, flare = theta[:8]
    R, phi = np.asarray(R), np.asarray(phi)
    A = amplitude * (np.maximum(R - onset, 0) / reference) ** beta
    phase_R = phase + twist * (R - reference)
    h = height * np.exp(np.clip((R - reference) / flare, -50., 50.))
    return z0 + A * np.sin(phi - phase_R), h


def density(theta, profile, R, phi, Z, reference=8.178):
    mu, h = components(theta, R, phi, reference)
    return density_at(theta, profile, Z, mu, h)


def density_at(theta, profile, Z, mu, h):
    cold = log_sech2_pdf(Z, mu, h)
    if profile == "single":
        return cold
    if profile != "double":
        raise ValueError(profile)
    epsilon, kappa = theta[8:10]
    if not 0 <= epsilon <= 1 or kappa < 1:
        raise ValueError("Invalid ordered mixture")
    if epsilon == 0:
        return cold
    hot = log_sech2_pdf(Z, mu, h * kappa)
    if epsilon == 1:
        return hot
    return np.logaddexp(np.log1p(-epsilon) + cold, np.log(epsilon) + hot)


def survival(theta, profile, threshold, h):
    def sech_tail(scale):
        # Avoid cancellation in 1-tanh(x).
        x = np.exp(-2 * np.asarray(threshold) / scale)
        return 2 * x / (1 + x)
    out = sech_tail(h)
    if profile == "double":
        out = (1 - theta[8]) * out + theta[8] * sech_tail(h * theta[9])
    return out


def loo_logsum(values):
    """Stable log sums excluding each column, without total-minus-own loss."""
    left = np.full_like(values, -np.inf)
    right = np.full_like(values, -np.inf)
    left[:, 1:] = np.logaddexp.accumulate(values[:, :-1], axis=1)
    right[:, :-1] = np.logaddexp.accumulate(values[:, :0:-1], axis=1)[:, ::-1]
    return np.logaddexp(left, right)


def controls(logw, detected):
    logW = logsumexp(logw, axis=2)
    logD = logsumexp(np.where(detected, logw, -np.inf), axis=2)
    denom, numerator = loo_logsum(logW), loo_logsum(logD)
    if np.any(~np.isfinite(denom)):
        raise FloatingPointError("Parent has no finite training weight")
    c = np.exp(np.minimum(numerator - denom, 0.))
    return c


def control_sum(logw, detected):
    if np.any(~np.isfinite(logw)) or np.max(logw) > 700:
        raise FloatingPointError("Selection importance weights are invalid")
    c = controls(logw, detected)
    w = np.exp(logw)
    return float(np.sum(c[:, :, None] + (detected - c[:, :, None]) * w,
                        dtype=np.float64))


def weighted_quantile(x, weights, q):
    x, weights = np.asarray(x), np.asarray(weights)
    order = np.argsort(x, kind="mergesort")
    x, weights = x[order], weights[order]
    cdf = (np.cumsum(weights) - .5 * weights) / np.sum(weights)
    return np.interp(q, cdf, x, left=x[0], right=x[-1])


def normalized_weights(logw):
    logw = np.asarray(logw, dtype=float)
    out = np.exp(logw - logsumexp(logw))
    if not np.all(np.isfinite(out)) or not np.isclose(out.sum(), 1):
        raise ValueError("Invalid posterior weights")
    return out


@dataclass
class Prepared:
    root: Path
    metadata: dict
    event_R: np.ndarray
    event_phi: np.ndarray
    event_Z: np.ndarray
    event_logw: np.ndarray
    truth_R: np.ndarray
    truth_phi: np.ndarray
    truth_Z: np.ndarray
    parent_R: np.ndarray
    parent_phi: np.ndarray
    parent_Z: np.ndarray
    active_parent: np.ndarray
    selection_R: np.ndarray
    selection_phi: np.ndarray
    selection_Z: np.ndarray
    selection_logq: np.ndarray
    selection_full: np.ndarray
    selection_coarse: np.ndarray
    stable_full: np.ndarray
    stable_coarse: np.ndarray
    chunk: int = 128
    reference: float = 8.178

    @classmethod
    def load(cls, root, *, chunk=128):
        root = Path(root)
        meta = json.loads((root / "prepared.json").read_text())
        if not meta.get("complete"):
            raise ValueError("Preparation incomplete")
        arrays = {}
        for key, info in meta["arrays"].items():
            path = root / info["path"]
            if path.stat().st_size != info["bytes"]:
                raise ValueError(f"Truncated prepared array {path}")
            arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
        return cls(root, meta, **arrays, chunk=chunk,
                   reference=float(meta["reference_radius_kpc"]))

    @property
    def n(self):
        return len(self.truth_R)

    def event(self, theta, profile, kind="gw", half=None):
        if kind in {"truth", "parent"}:
            prefix = "truth" if kind == "truth" else "parent"
            return float(np.sum(density(theta, profile,
                getattr(self, prefix + "_R"), getattr(self, prefix + "_phi"),
                getattr(self, prefix + "_Z"), self.reference)))
        if kind != "gw":
            raise ValueError(kind)
        design = self.metadata["event_design"]
        S, K = design["scrambles"], design["nodes_per_scramble"]
        result = 0.
        for start in range(0, self.n, 128):
            sl = slice(start, min(start + 128, self.n))
            R, phi, Z, lw = (x[sl] for x in (
                self.event_R, self.event_phi, self.event_Z, self.event_logw))
            if half is not None:
                node = slice(0, K // 2) if half == 0 else slice(K // 2, K)
                R, phi, Z, lw = (x.reshape(len(x), S, K)[:, :, node].reshape(len(x), -1)
                                 for x in (R, phi, Z, lw))
                lw = lw - logsumexp(lw, axis=1, keepdims=True)
            result += float(np.sum(logsumexp(
                density(theta, profile, R, phi, Z, self.reference) + lw, axis=1)))
        return result

    def alpha(self, theta, profile, *, audit=False):
        """Same parent cross-fit estimator as the frozen production kernel.

        Regular parent/scramble groups are certified during preparation.
        Sorting/group labels are unnecessary inside each likelihood call.
        Each parent has all scrambles, so separate parent chunks are exact.
        """
        S, K = self.selection_Z.shape[1:]
        counts = {"full": S * K, "low": S * (K // 2),
                  "high": S * (K // 2), "coarse": S * K}
        sums = {key: float(np.count_nonzero(
                    self.stable_coarse if key == "coarse" else self.stable_full)
                    * size) for key, size in counts.items()}
        deletes = np.full(S, np.count_nonzero(self.stable_full) * (S - 1) * K,
                          dtype=float)
        maximum_logw = -np.inf
        for start in range(0, len(self.active_parent), self.chunk):
            sl = slice(start, start + self.chunk)
            mu, h = components(theta, self.selection_R[sl], self.selection_phi[sl], self.reference)
            logw = density_at(theta, profile, self.selection_Z[sl],
                              mu[:, None, None], h[:, None, None]) - self.selection_logq[sl]
            maximum_logw = max(maximum_logw, float(np.max(logw)))
            d = self.selection_full[sl]
            sums["full"] += control_sum(logw, d)
            if audit:
                sums["low"] += control_sum(logw[:, :, :K // 2], d[:, :, :K // 2])
                sums["high"] += control_sum(logw[:, :, K // 2:], d[:, :, K // 2:])
                sums["coarse"] += control_sum(logw, self.selection_coarse[sl])
                for k in range(S):
                    keep = np.arange(S) != k
                    deletes[k] += control_sum(logw[:, keep], d[:, keep])
        parents = self.metadata["selection_parent_count"]
        output = {key: np.log(value / (parents * counts[key]))
                  if value > 0 and np.isfinite(value) else -np.inf
                  for key, value in sums.items() if audit or key == "full"}
        if audit:
            output["delete_one"] = np.where(deletes > 0,
                np.log(np.maximum(deletes, np.finfo(float).tiny) / (parents * (S - 1) * K)), -np.inf)
            output["max_log_importance_weight"] = maximum_logw
        return output

    def loglike(self, theta, profile, kind):
        value = self.event(theta, profile, kind)
        if kind != "parent":
            alpha = self.alpha(theta, profile)["full"]
            if not np.isfinite(alpha):
                return -np.inf
            value -= self.n * alpha
        return float(value) if np.isfinite(value) else -np.inf


def implementation_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
