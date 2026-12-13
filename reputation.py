from __future__ import annotations

import math

import numpy as np


from scipy.stats import beta as beta_distribution
from sklearn.cluster import KMeans


def _clip_probability(value):
    if not 0 <= float(value) <= 1:
        raise ValueError("score outside [0, 1]")
    return float(value)


def _entropy_certainty(probability):
    p = _clip_probability(probability)
    if p in (0, 1):
        return 1.0
    return 1 + (p * math.log(p) + (1-p) * math.log1p(-p)) / math.log(2)


def _beta_lower_bound(alpha, beta, confidence):
    return float(beta_distribution.ppf(confidence, alpha, beta))


class JointStudentMixtureCalibrator:
    """Input: unstandardized risk coordinates ((1-a)/2, log1p(d_geo))."""

    def __init__(self, **config):
        self.config = dict(config)
        self.nu = float(config.get("nu", 5))
        self.reg = float(config.get("regularization", 1e-4))
        self.eps = float(config.get("epsilon_z", 1e-8))
        self.tol = float(config.get("tol", 1e-5))
        self.max_iter = int(config.get("max_iter", 100))
        if min(self.nu, self.reg, self.eps, self.tol) <= 0:
            raise ValueError("mixture parameters must be positive")

    def _fit(self, x, k):
        n, d = x.shape
        labels = (np.zeros(n, dtype=int) if k == 1 else
                  KMeans(n_clusters=k, init="k-means++", n_init=1,
                         random_state=self.config.get("seed", 42)).fit_predict(x))
        resp = np.eye(k)[labels]
        precision = np.ones((n, k))
        prev = None
        # Initial M step gives cluster proportions, centroids and ML covariances.
        for iteration in range(self.max_iter + 1):
            mass = resp.sum(axis=0)
            weighted = resp * precision
            if np.any(mass <= 1e-12) or np.any(weighted.sum(axis=0) <= 0):
                return None
            means = weighted.T @ x / weighted.sum(axis=0)[:, None]
            logp = np.empty_like(resp)
            for j in range(k):
                diff = x - means[j]
                scale = (diff.T * weighted[:, j]) @ diff / mass[j] + self.reg * np.eye(d)
                chol = np.linalg.cholesky(scale)
                dist = (np.linalg.solve(chol, diff.T)**2).sum(axis=0)
                precision[:, j] = (self.nu + d) / (self.nu + dist)
                logp[:, j] = (math.log(mass[j]/n) - np.log(chol.diagonal()).sum()
                              - .5*(self.nu+d)*np.log1p(dist/self.nu)
                              + math.lgamma((self.nu+d)/2) - math.lgamma(self.nu/2)
                              - .5*d*math.log(self.nu*math.pi))
            lognorm = np.logaddexp.reduce(logp, axis=1)
            ll = lognorm.sum()
            if not np.isfinite(ll):
                return None
            resp = np.exp(logp - lognorm[:, None])
            if prev is not None and abs(ll-prev) <= self.tol * max(abs(prev), 1.0):
                params = k*(d + d*(d+1)//2) + k-1
                return params * math.log(n) - 2*ll, means, resp
            prev = ll
        return None

    def posterior(self, observations):
        ids = list(observations)
        neutral = dict.fromkeys(ids, .5)
        self.bic = {}
        if not ids:
            return neutral
        x = np.asarray([observations[i] for i in ids], dtype=float)
        if x.shape != (len(ids), 2) or not np.isfinite(x).all():
            raise ValueError("expected finite two-dimensional risks")
        x -= np.median(x, axis=0)
        x /= 1.4826*np.median(abs(x), axis=0) + self.eps
        if np.unique(x, axis=0).shape[0] < 2:
            return neutral
        try:
            one, two = self._fit(x, 1), self._fit(x, 2)
        except np.linalg.LinAlgError:
            return neutral
        if one is None or two is None:
            return neutral
        self.bic = {1: float(one[0]), 2: float(two[0])}
        scores = two[1].sum(axis=1)
        if two[0] >= one[0] or scores[0] == scores[1]:
            return neutral
        return dict(zip(ids, two[2][:, scores.argmax()].tolist()))


class ChangePointReputation:
    """Two-time-scale generalized reputation with online changepoint evidence."""

    def __init__(self, client_ids, config):
        self.config = dict(config)
        self.alpha0 = float(self.config.get("alpha0", 4.0))
        self.beta0 = float(self.config.get("beta0", 1.0))
        self.anomaly_alpha0 = float(self.config.get("anomaly_alpha0", 1.0))
        self.anomaly_beta0 = float(self.config.get("anomaly_beta0", 1.0))
        self.max_run_length = int(self.config.get("max_run_length", 20))
        self.clients = {
            client_id: self._new_state()
            for client_id in client_ids
        }
        self.rounds = 0
        if self.max_run_length < 0 or min(self.alpha0, self.beta0, self.anomaly_alpha0, self.anomaly_beta0) <= 0:
            raise ValueError("invalid run length or Beta prior")
        if not 0 < float(self.config.get("hazard", .10)) < 1:
            raise ValueError("hazard must be in (0,1)")

    def _new_state(self):
        return {
            "alpha": self.alpha0,
            "beta": self.beta0,
            "run_probs": np.asarray([1.0], dtype=np.float64),
            "run_alpha": np.asarray([self.anomaly_alpha0], dtype=np.float64),
            "run_beta": np.asarray([self.anomaly_beta0], dtype=np.float64),
            "anomaly_window": [],
        }

    def update(self, anomaly_probabilities):
        self.rounds += 1
        if not self.config.get("enabled", True):
            return {
                client_id: self._neutral_record(0.0)
                for client_id in anomaly_probabilities
            }
        records = {}
        for client_id in anomaly_probabilities:
            state = self.clients[client_id]
            anomaly = _clip_probability(anomaly_probabilities[client_id])
            certainty = _entropy_certainty(anomaly)
            changepoint = (self._update_changepoint(state, anomaly)
                           if self.config.get("changepoint", True) and self.config.get("trust_mode") != "slow_beta" else 0.0)
            retention = self._history_retention(changepoint)
            state["alpha"] = self.alpha0 + retention * (state["alpha"] - self.alpha0)
            state["beta"] = self.beta0 + retention * (state["beta"] - self.beta0)
            evidence_strength = float(self.config.get("evidence_strength", 1.0))
            state["alpha"] += evidence_strength * certainty * (1.0 - anomaly)
            state["beta"] += evidence_strength * certainty * anomaly
            slow = _beta_lower_bound(
                state["alpha"],
                state["beta"],
                float(self.config.get("confidence", 1.0 - self.config.get("tau_rep", 0.90))),
            )
            event = changepoint * anomaly
            trust = self._select_trust(anomaly, slow, event, state)
            if self.rounds <= int(self.config.get("warmup_rounds", 0)):
                trust = 1.0
            records[client_id] = {
                "anomaly_probability": anomaly,
                "evidence_certainty": certainty,
                "changepoint_probability": changepoint,
                "event_probability": event,
                "history_retention": retention,
                "slow_trust": slow,
                "trust": float(min(max(trust, 0.0), 1.0)),
                "risk": float(1.0 - min(max(trust, 0.0), 1.0)),
                "reputation_alpha": float(state["alpha"]),
                "reputation_beta": float(state["beta"]),
            }
        return records

    def _select_trust(self, anomaly, slow, event, state):
        mode = str(self.config.get("trust_mode", "dual_timescale"))
        if mode == "current_posterior":
            return 1.0 - anomaly
        if mode == "sliding_window":
            window = state["anomaly_window"]
            window.append(anomaly)
            size = max(int(self.config.get("window_size", 5)), 1)
            del window[:-size]
            return 1.0 - float(np.mean(window))
        if mode == "slow_beta":
            return slow
        if mode == "fast_changepoint":
            return 1.0 - event
        if mode != "dual_timescale":
            raise ValueError(f"unsupported trust_mode: {mode}")
        return slow * (1.0 - float(self.config.get("event_penalty", 1.0)) * event)

    def _neutral_record(self, changepoint):
        return {
            "anomaly_probability": 0.5,
            "evidence_certainty": 0.0,
            "changepoint_probability": changepoint,
            "event_probability": 0.0,
            "history_retention": 1.0,
            "slow_trust": 1.0,
            "trust": 1.0,
            "risk": 0.0,
            "reputation_alpha": self.alpha0,
            "reputation_beta": self.beta0,
        }

    def _history_retention(self, changepoint):
        minimum = float(self.config.get("min_retention", 0.0))
        strength = float(self.config.get("change_forgetting", 1.0))
        return float(min(max(1.0 - strength * changepoint, minimum), 1.0))

    def _update_changepoint(self, state, anomaly):
        hazard = float(self.config.get("hazard", 0.10))
        run_probs = state["run_probs"]
        run_alpha = state["run_alpha"]
        run_beta = state["run_beta"]
        predictive = run_alpha / np.maximum(run_alpha + run_beta, 1e-12)
        likelihood = np.exp(
            anomaly * np.log(np.clip(predictive, 1e-12, 1.0))
            + (1.0 - anomaly) * np.log(np.clip(1.0 - predictive, 1e-12, 1.0))
        )

        growth = run_probs * (1.0 - hazard) * likelihood
        reset_predictive = self.anomaly_alpha0 / max(self.anomaly_alpha0 + self.anomaly_beta0, 1e-12)
        reset_likelihood = math.exp(
            anomaly * math.log(_clip_probability(reset_predictive))
            + (1.0 - anomaly) * math.log(_clip_probability(1.0 - reset_predictive))
        )
        reset = float(run_probs.sum()) * hazard * reset_likelihood
        new_probs = np.concatenate([[reset], growth])
        new_alpha = np.concatenate([[self.anomaly_alpha0 + anomaly], run_alpha + anomaly])
        new_beta = np.concatenate([[self.anomaly_beta0 + 1.0 - anomaly], run_beta + 1.0 - anomaly])

        if len(new_probs) > self.max_run_length + 1:
            tail = self.max_run_length + 1
            new_probs = new_probs[:tail]
            new_alpha = new_alpha[:tail]
            new_beta = new_beta[:tail]
        total = float(new_probs.sum())
        new_probs = new_probs / total
        state["run_probs"] = new_probs
        state["run_alpha"] = new_alpha
        state["run_beta"] = new_beta
        return float(new_probs[0])


class TwoTimeScaleTrustModel:
    def __init__(self, client_ids, config):
        self.calibrator = JointStudentMixtureCalibrator(**config.get("mixture", {}))
        self.reputation = ChangePointReputation(client_ids, config.get("reputation", config))

    def posterior(self, semantic_abnormality, geometry_abnormality):
        observations = {
            client_id: (
                float(semantic_abnormality.get(client_id, 0.5)),
                float(geometry_abnormality.get(client_id, 0.5)),
            )
            for client_id in sorted(set(semantic_abnormality) | set(geometry_abnormality))
        }
        return self.calibrator.posterior(observations)

    def update_reputation(self, anomaly):
        return self.reputation.update(anomaly)

    def update(self, semantic_abnormality, geometry_abnormality):
        return self.update_reputation(self.posterior(semantic_abnormality, geometry_abnormality))
