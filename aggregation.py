from __future__ import annotations

import numpy as np
import torch


import osqp
from scipy import sparse


def coverage_zscore(weights, distributions, sample_counts, target):
    achieved = sum(
        float(weights[client_id]) * np.asarray(distributions[client_id])
        for client_id in weights
    )
    residual = np.maximum(np.asarray(target) - achieved, 0.0)
    variance = np.asarray(target) * (1.0 - np.asarray(target)) / max(sum(sample_counts.values()), 1)
    for client_id, weight in weights.items():
        distribution = np.asarray(distributions[client_id])
        variance += weight**2 * distribution * (1.0 - distribution) / max(sample_counts[client_id], 1)
    zscore = residual / np.sqrt(np.maximum(variance, 1e-12))
    return residual, zscore


def _solve(matrix, target, prior, upper, regularization):
    n = len(prior)
    hessian = matrix.T @ matrix + regularization*np.eye(n)
    linear = matrix.T @ target + regularization*prior
    solver = osqp.OSQP()
    solver.setup(P=sparse.csc_matrix(np.triu(2*hessian)), q=-2*linear,
                 A=sparse.csc_matrix(np.vstack([np.ones(n), np.eye(n)])),
                 l=np.r_[1., np.zeros(n)], u=np.r_[1., upper],
                 eps_abs=1e-6, eps_rel=1e-6, max_iter=10000,
                 polishing=True, verbose=False)
    result = solver.solve(raise_error=True)
    if result.info.status != "solved" or not np.isfinite(result.x).all():
        raise RuntimeError(f"coverage optimization failed: {result.info.status}")
    x = result.x
    if abs(x.sum()-1)>3e-6 or x.min() < -3e-6 or np.max(x-upper)>3e-6:
        raise RuntimeError("infeasible OSQP solution")
    # Repair only numerical round-off, never relax a client's cap.
    x = np.clip(x, 0, upper)
    if x.sum() > 1:
        x /= x.sum()
    elif x.sum() < 1:
        slack = upper-x
        x += (1-x.sum()) * slack/slack.sum()
    if abs(x.sum()-1)>1e-10 or np.any(x>upper+1e-10):
        raise RuntimeError("invalid repaired allocation")
    return x


class TrustConstrainedAggregator:
    """Return effective coefficients gamma*v before reference validation."""
    def __init__(self, config):
        self.config = dict(config)

    def weights(self, sample_counts, trust_records, distributions, target_distribution,
                semantic_probabilities=None, updates=None):
        ids = sorted(sample_counts)
        mode = self.config.get("mode", "full")
        if mode not in {"sample_size", "trust_only", "trust_coverage", "full"}:
            raise ValueError(f"unsupported aggregation mode: {mode}")
        count = np.array([sample_counts[i] for i in ids], dtype=float)
        trust = (np.ones(len(ids)) if mode == "sample_size" else
                 np.array([trust_records[i]["trust"] for i in ids], dtype=float))
        if not ids or not np.all(count>0) or not np.all((trust>=0)&(trust<=1)):
            raise ValueError("invalid enrollment or trust")
        mass = float(count @ trust)
        cov = self.config.get("coverage", {})
        active = mode in {"full", "trust_coverage"} and cov.get("enabled", True)
        reg = float(cov.get("regularization", 1.))
        cap = float(self.config.get("max_weight", .20))
        kappa = float(self.config.get("kappa_w", 2.))
        if not (cap >= 0 and kappa >= 1 and reg >= 0):
            raise ValueError("invalid aggregation constraints")
        prior = count*trust/mass if mass > 1e-12 else np.zeros(len(ids))
        upper = (np.minimum(cap, kappa*prior) if mode == "full" else np.ones(len(ids)))
        gamma = min(1., float(upper.sum())) if mass > 1e-12 else 0.
        target = np.asarray(target_distribution, dtype=float)
        matrix = np.column_stack([distributions[i] for i in ids])
        if gamma == 0:
            v = np.zeros(len(ids))
        elif upper.sum() <= 1:
            v = upper / gamma
        elif mode in {"sample_size", "trust_only"}:
            v = prior
        else:
            # The no-coverage ablation retains the trust prior and both caps.
            v = _solve(matrix if active else np.zeros_like(matrix), target,
                       prior, upper/gamma, reg if active else 1.)
        def mapping(values):
            return dict(zip(ids, values.tolist()))
        residual, zscore = coverage_zscore(mapping(v), distributions, sample_counts, target)
        return mapping(gamma*v), {
            "aggregation_scale": gamma, "trust_mass": mass, "prior_weights": mapping(prior),
            "weight_caps": mapping(upper), "relative_weights": mapping(v),
            "dropped_clients": [], "guarded_clients": [], "direction_cosine": {},
            "coverage_active": bool(active and gamma and upper.sum()>1),
            "coverage_residual": float(residual.sum()),
            "coverage_max_zscore": float(zscore.max(initial=0.)),
        }

    @staticmethod
    def aggregate(updates, weights):
        reference = next(iter(updates.values()))
        return sum(
            (float(weights[client_id]) * update for client_id, update in updates.items()),
            torch.zeros_like(reference),
        )


def effective_client_count(weights):
    squares = sum(float(value)**2 for value in weights.values())
    return sum(weights.values())**2 / squares if squares else 0.0


PosteriorConstrainedAggregator = TrustConstrainedAggregator
