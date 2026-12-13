from __future__ import annotations

import copy
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .aggregation import TrustConstrainedAggregator, effective_client_count
from .attacks import apply_lie, clip_updates, resolve_attack
from .client import TraceClient
from .data import TLS13Dataset, dataset_labels, label_distribution, load_federated_data
from .geometry import combine_geometry, geometric_deviation_components, parameter_layout
from .metrics import classification_metrics, detection_metrics
from .models import build_model
from .reputation import TwoTimeScaleTrustModel
from .reference import (
    class_descent_directions,
    classifier_slice,
    compute_prototypes,
    conditioned_semantic_evidence,
    robust_tail_probability,
)


def resolve_device(device_cfg="auto"):
    """Resolve the runtime device and fall back to CPU when CUDA is unusable."""
    cfg = (device_cfg or "auto").strip().lower()
    if cfg in ("auto", "gpu"):
        if not torch.cuda.is_available():
            print("[device] auto -> cpu (cuda unavailable)")
            return "cpu"
        try:
            x = torch.zeros(1, device="cuda")
            y = x + 1
            del x, y
            torch.cuda.synchronize()
            name = torch.cuda.get_device_name(0)
            print(f"[device] auto -> cuda:0 ({name})")
            return "cuda"
        except Exception as exc:
            print(
                f"[device] auto cuda probe failed "
                f"({type(exc).__name__}: {exc}); fallback cpu"
            )
            return "cpu"
    if cfg.startswith("cuda"):
        if not torch.cuda.is_available():
            print(f"[device] requested {cfg} but cuda unavailable -> cpu")
            return "cpu"
        try:
            torch.zeros(1, device=cfg)
            torch.cuda.synchronize()
            print(f"[device] using {cfg} ({torch.cuda.get_device_name(0)})")
            return cfg
        except Exception as exc:
            print(
                f"[device] {cfg} unusable "
                f"({type(exc).__name__}: {exc}); fallback cpu"
            )
            return "cpu"
    print(f"[device] using {cfg}")
    return cfg


def choose_backtracking_scale(
    reference_loss, candidate_losses, relative_tolerance=0., absolute_tolerance=1e-4
):
    limit = float(reference_loss) * (1.0 + max(float(relative_tolerance), 0.0)) + max(
        float(absolute_tolerance), 0.0
    )
    for scale in sorted(candidate_losses, reverse=True):
        if float(candidate_losses[scale]) <= limit:
            return float(scale)
    return 0.0


class TraceServer:
    def __init__(self, config):
        self.config = copy.deepcopy(config)
        config = self.config
        data = config.setdefault("data", {})
        data.setdefault("input_size", 1024)
        data.setdefault("num_clients", 30)
        config.setdefault("model", {})
        training = config.setdefault("training", {})
        for k, v in dict(rounds=50, local_epochs=5, batch_size=128).items():
            training.setdefault(k, v)
        for name in ("aggregation", "clipping", "geometry", "semantic"):
            config.setdefault("robustness", {}).setdefault(name, {})
        self.seed = int(config.get("seed", 42))
        attack = config.get("attack", {})
        if attack.get("enabled") and "client_ids" not in attack:
            n = int(data["num_clients"])
            m = round(n * float(attack.get("fraction", .30)))
            if not 0 < m < n/2:
                raise ValueError("set explicit client_ids for this attack population")
            attack["client_ids"] = sorted(np.random.default_rng(self.seed+701).choice(
                n, m, replace=False).tolist())
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.device = resolve_device(config.get("device", "auto"))
        self.datasets, self.reference, self.test, self.label_map = load_federated_data(
            config["data"], self.seed
        )
        self.num_classes = len(self.label_map)
        if not self.reference:
            raise ValueError("empty reference set")
        self.model = build_model(
            config["model"], config["data"]["input_size"], self.num_classes
        ).cpu()
        self.clients = [
            TraceClient(i, dataset, self.device, config["training"], self.num_classes)
            for i, dataset in enumerate(self.datasets)
        ]
        self.distributions = {
            client.id: label_distribution(client.dataset, self.num_classes)
            for client in self.clients
        }
        self.sample_counts = {c.id: len(c.dataset) for c in self.clients}
        for key, record in config.get("enrollment", {}).items():
            client_id = int(key)
            if client_id not in self.sample_counts:
                raise ValueError("unknown client in enrollment")
            count = int(record.get("n", self.sample_counts[client_id]))
            rho = np.asarray(record.get("rho", self.distributions[client_id]), dtype=float)
            if (count <= 0 or rho.shape != (self.num_classes,) or np.any(rho<0)
                    or not np.isclose(rho.sum(), 1.)):
                raise ValueError("invalid enrollment metadata")
            self.sample_counts[client_id] = count
            self.distributions[client_id] = rho.copy()
        self.target_distribution = label_distribution(self.reference, self.num_classes)
        reference_config = config.get("reference", {})
        self.reference_loader = DataLoader(
            self.reference,
            batch_size=int(reference_config.get("batch_size", 128)),
            shuffle=False,
            num_workers=0,
        )
        self.acceptance_loader = self.reference_loader
        if data.get("acceptance_file"):
            acceptance = TLS13Dataset(Path(data["root"]) / data["acceptance_file"],
                                      data["input_size"], label_map=self.label_map)
            self.acceptance_loader = DataLoader(acceptance, batch_size=self.reference_loader.batch_size)
        self.test_loader = DataLoader(
            self.test,
            batch_size=int(config["training"]["batch_size"]),
            shuffle=False,
            num_workers=0,
        )
        robustness = config["robustness"]
        reputation_config = robustness.get("reputation", robustness.get("posterior", {}))
        reputation_config.setdefault("mixture", {}).setdefault("seed", self.seed)
        self.reputation = TwoTimeScaleTrustModel(range(len(self.clients)), reputation_config)
        self.aggregator = TrustConstrainedAggregator(robustness["aggregation"])
        self.layout = parameter_layout(self.model)
        self.head_slice = classifier_slice(self.model)
        self.latest_trust = {}
        self.results = []
        self.final_report = None
        self._reference_timing = {"prototype_computation_time": 0.0, "task_directions_time": 0.0}
        self.reference_class_counts = []
        self.reference_missing_classes = []

    def _selected_clients(self, round_index):
        schedule = self.config["training"].get("client_schedule")
        if schedule is not None:
            ids = list(schedule[round_index])
            if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(self.sample_counts):
                raise ValueError("invalid client schedule")
            return sorted(ids)
        fraction = float(self.config["training"].get("client_fraction", 1.0))
        count = int(self.config["training"].get("active_clients", np.ceil(fraction*len(self.clients))))
        if not 1 <= count <= len(self.clients):
            raise ValueError("invalid active_clients")
        rng = np.random.default_rng(self.seed + round_index)
        if not 0 < fraction <= 1:
            raise ValueError("invalid client_fraction")
        attackers = sorted(set(self.config.get("attack", {}).get("client_ids", [])))
        if not set(attackers).issubset(self.sample_counts):
            raise ValueError("unknown Byzantine client")
        if attackers and self.config["training"].get("stratified", True):
            honest = sorted(set(self.sample_counts)-set(attackers))
            m = round(count*len(attackers)/len(self.clients))
            return sorted(rng.choice(attackers, m, replace=False).tolist() +
                          rng.choice(honest, count-m, replace=False).tolist())
        return sorted(rng.choice(len(self.clients), count, replace=False).tolist())

    def _reference_state(self):
        reference_config = self.config.get("reference", {})
        maximum = int(reference_config.get("max_batches", 0))
        started = time.perf_counter()
        prototypes = None
        if self.config["training"].get("prototype_loss", {}).get("enabled", False):
            prototypes, _ = compute_prototypes(
                self.model, self.reference_loader, self.num_classes, self.device, maximum
            )
        self.reference_class_counts = np.bincount(
            dataset_labels(self.reference), minlength=self.num_classes
        ).astype(int).tolist()
        self.reference_missing_classes = [
            index for index, value in enumerate(self.reference_class_counts) if value == 0
        ]
        if self.reference_missing_classes:
            print(
                f"[reference] WARNING: classes without reference samples: {self.reference_missing_classes}",
                flush=True,
            )
        prototype_computation_time = time.perf_counter() - started
        started = time.perf_counter()
        directions = class_descent_directions(
            self.model, self.reference_loader, self.num_classes, self.device, maximum
        )
        self._reference_timing = {
            "prototype_computation_time": prototype_computation_time,
            "task_directions_time": time.perf_counter() - started,
        }
        return prototypes, directions

    def evaluate(self):
        self.model.to(self.device).eval()
        targets, predictions = [], []
        loss_sum = 0.0
        with torch.no_grad():
            for data, labels in self.test_loader:
                data, labels = data.to(self.device), labels.long().to(self.device)
                logits = self.model(data)
                loss_sum += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item())
                targets.extend(labels.cpu().tolist())
                predictions.extend(logits.argmax(dim=1).cpu().tolist())
        self.model.cpu()
        report = classification_metrics(targets, predictions, self.num_classes)
        report["test_loss"] = loss_sum / max(len(targets), 1)
        return report

    def _loader_loss(self, loader):
        self.model.to(self.device).eval()
        loss_sum = 0.0
        count = 0
        with torch.no_grad():
            for data, labels in loader:
                data, labels = data.to(self.device), labels.long().to(self.device)
                logits = self.model(data)
                loss_sum += float(
                    torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
                )
                count += len(labels)
        self.model.cpu()
        return loss_sum / max(count, 1)

    def _apply_validated_update(self, vector, global_update, guard_triggered=False):
        validation = self.config["robustness"].get("validation", {})
        global_lr = float(self.config["training"].get("global_lr", 1.0))
        if not validation.get("enabled", True):
            torch.nn.utils.vector_to_parameters(
                vector + global_lr * global_update, self.model.parameters()
            )
            return 1.0, 0.0, 0.0

        reference_loss = self._loader_loss(self.acceptance_loader)
        scales = [float(value) for value in validation.get("scales", [1.0, 0.5, 0.25, 0.0])]
        relative = float(validation.get("relative_tolerance", 0.))
        absolute = float(validation.get("absolute_tolerance", 1e-4))
        candidate_losses = {0.: reference_loss}
        if any(not 0 <= v <= 1 for v in scales):
            raise ValueError("invalid validation scale")
        for scale in sorted(set(scales) - {0.}, reverse=True):
            torch.nn.utils.vector_to_parameters(
                vector + scale * global_lr * global_update, self.model.parameters()
            )
            candidate_losses[scale] = self._loader_loss(self.acceptance_loader)
            if choose_backtracking_scale(reference_loss, candidate_losses, relative, absolute):
                break
        scale = choose_backtracking_scale(reference_loss, candidate_losses, relative, absolute)
        torch.nn.utils.vector_to_parameters(
            vector + scale * global_lr * global_update, self.model.parameters()
        )
        return scale, reference_loss, candidate_losses.get(scale, reference_loss)

    def fit(self):
        rounds = int(self.config["training"]["rounds"])
        refresh = int(self.config.get("reference", {}).get("refresh_every", 1))
        prototypes = directions = None
        for round_index in range(rounds):
            started = time.perf_counter()
            reference_computation_time = 0.0
            client_training_time = 0.0
            detection_reputation_time = 0.0
            aggregation_validation_time = 0.0
            evaluation_time = 0.0
            prototype_computation_time = 0.0
            task_directions_time = 0.0
            semantic_residual_time = 0.0
            log_spd_time = 0.0
            student_t_posterior_time = 0.0
            beta_bocpd_time = 0.0
            coverage_optimization_time = 0.0
            reference_check_time = 0.0
            if directions is None or round_index % max(refresh, 1) == 0:
                phase_started = time.perf_counter()
                prototypes, directions = self._reference_state()
                reference_computation_time = time.perf_counter() - phase_started
                prototype_computation_time = self._reference_timing["prototype_computation_time"]
                task_directions_time = self._reference_timing["task_directions_time"]
            selected = self._selected_clients(round_index)
            resolved = resolve_attack(self.config.get("attack", {}), round_index, rounds)
            malicious = sorted(
                set(selected) & set(self.config.get("attack", {}).get("client_ids", []))
            ) if resolved else []
            phase_started = time.perf_counter()
            workers = int(self.config["training"].get("client_workers", 1))
            def train_client(client_id):
                return client_id, self.clients[client_id].train(
                    self.model,
                    prototypes,
                    {**resolved, "num_classes": self.num_classes}
                    if resolved and client_id in malicious
                    else None,
                )
            if workers > 1 and len(selected) > 1:
                with ThreadPoolExecutor(max_workers=min(workers, len(selected))) as pool:
                    outputs = dict(pool.map(train_client, selected))
            else:
                outputs = dict(train_client(client_id) for client_id in selected)
            client_training_time = time.perf_counter() - phase_started
            updates = {client_id: result[0] for client_id, result in outputs.items()}
            if resolved and resolved["name"] == "lie":
                updates = apply_lie(updates, malicious, resolved.get("z", 1.5))
            clipping = self.config["robustness"]["clipping"]
            updates, clipping_metrics = clip_updates(updates, **clipping)

            detection_started = time.perf_counter()
            semantic_config = self.config["robustness"]["semantic"]
            shared = dict.fromkeys(selected, self.target_distribution)
            if semantic_config.get("enabled", True):
                personalized = semantic_config.get("task_conditioning", True)
                alignments, residuals = conditioned_semantic_evidence(
                    updates, self.distributions if personalized else shared, directions,
                    self.head_slice, self.target_distribution
                )
                semantic_residual_time = time.perf_counter() - detection_started
                phase_started = time.perf_counter()
                semantic_probability, semantic_median, semantic_scale = robust_tail_probability(
                    alignments,
                    True,
                    float(semantic_config.get("tail_z", 1.35)),
                    float(semantic_config.get("temperature", 0.5)),
                    float(semantic_config.get("min_scale", 0.05)),
                )
            else:
                alignments = {client_id: 0.0 for client_id in selected}
                residuals = updates
                semantic_probability = {client_id: 0.5 for client_id in selected}
                semantic_median = semantic_scale = 0.0
                semantic_residual_time = time.perf_counter() - detection_started

            phase_started = time.perf_counter()

            geometry_config = self.config["robustness"]["geometry"]
            if geometry_config.get("enabled", True):
                geometry_components = geometric_deviation_components(
                    updates, residuals, self.layout, geometry_config
                )
                geometry_scores = combine_geometry(geometry_components, geometry_config)
                geometry_probability, geometry_median, geometry_scale = robust_tail_probability(
                    geometry_scores,
                    False,
                    float(geometry_config.get("tail_z", 1.5)),
                    float(geometry_config.get("temperature", 0.5)),
                    float(geometry_config.get("min_scale", 0.05)),
                )
            else:
                geometry_scores = {client_id: 0.0 for client_id in selected}
                geometry_probability = {client_id: 0.5 for client_id in selected}
                geometry_median = geometry_scale = 0.0
                geometry_components = {"full": {}, "residual": {}}

            full_geometry_probability, _, _ = robust_tail_probability(
                geometry_components["full"], False,
                float(geometry_config.get("tail_z", 1.5)),
                float(geometry_config.get("temperature", 0.5)),
                float(geometry_config.get("min_scale", 0.05)),
            ) if geometry_components["full"] else ({client_id: 0.5 for client_id in selected}, 0.0, 0.0)
            residual_geometry_probability, _, _ = robust_tail_probability(
                geometry_components["residual"], False,
                float(geometry_config.get("tail_z", 1.5)),
                float(geometry_config.get("temperature", 0.5)),
                float(geometry_config.get("min_scale", 0.05)),
            ) if geometry_components["residual"] else ({client_id: 0.5 for client_id in selected}, 0.0, 0.0)

            log_spd_time = time.perf_counter() - phase_started

            phase_started = time.perf_counter()
            # Diagnostic tail scores never enter the main Student-t fit.
            semantic_risk = {i: (1-alignments[i])/2 for i in selected}
            geometric_risk = {i: float(np.log1p(geometry_scores[i])) for i in selected}
            anomaly_posterior = self.reputation.posterior(semantic_risk, geometric_risk)
            unified_alignment, _ = conditioned_semantic_evidence(
                updates, shared, directions, self.head_slice, self.target_distribution)
            unified_probability, _, _ = robust_tail_probability(
                unified_alignment, True, float(semantic_config.get("tail_z", 1.35)),
                float(semantic_config.get("temperature", .5)), float(semantic_config.get("min_scale", .05)))
            evidence_scores = {
                "unified_direction": unified_probability,
                "class_semantic": semantic_probability,
                "full_geometry": full_geometry_probability,
                "residual_geometry": residual_geometry_probability,
                "joint_geometry": geometry_probability,
                "semantic_geometric_posterior": anomaly_posterior,
            }
            evidence_mode = str(self.config.get("evidence_ablation", "semantic_geometric_posterior"))
            if evidence_mode not in evidence_scores:
                raise ValueError(f"unsupported evidence_ablation: {evidence_mode}")
            if evidence_mode != "semantic_geometric_posterior":
                anomaly_posterior = evidence_scores[evidence_mode]
            student_t_posterior_time = time.perf_counter() - phase_started
            phase_started = time.perf_counter()
            trust_records = self.reputation.update_reputation(anomaly_posterior)
            self.latest_trust.update({i: row["trust"] for i, row in trust_records.items()})
            beta_bocpd_time = time.perf_counter() - phase_started
            detection_reputation_time = time.perf_counter() - detection_started
            sample_counts = {i: self.sample_counts[i] for i in selected}
            phase_started = time.perf_counter()
            weights, aggregation_metrics = self.aggregator.weights(
                sample_counts,
                trust_records,
                self.distributions,
                self.target_distribution,
                semantic_probability,
                updates,
            )
            global_update = self.aggregator.aggregate(updates, weights)
            coverage_optimization_time = time.perf_counter() - phase_started
            vector = torch.nn.utils.parameters_to_vector(self.model.parameters()).detach().cpu()
            phase_started = time.perf_counter()
            if aggregation_metrics["aggregation_scale"] > 0:
                update_scale, reference_loss_before, reference_loss_after = self._apply_validated_update(
                    vector, global_update
                )
            else:
                update_scale, reference_loss_before, reference_loss_after = 0., None, None
            reference_check_time = time.perf_counter() - phase_started
            aggregation_validation_time = coverage_optimization_time + reference_check_time

            predicted = [
                client_id
                for client_id in selected
                if trust_records.get(client_id, {}).get("risk", 0.0) >= float(
                    self.config["robustness"]["aggregation"].get("risk_threshold", 0.6)
                )
            ]
            phase_started = time.perf_counter()
            task = self.evaluate()
            evaluation_time = time.perf_counter() - phase_started
            detection = detection_metrics(predicted, malicious, selected)
            malicious_mass = sum(weights.get(client_id, 0.0) for client_id in malicious)
            row = {
                "malicious_weight_before_acceptance": float(malicious_mass),
                "accepted_weights": {i: update_scale*w for i, w in weights.items()},
                "server_processing_time": (reference_computation_time + detection_reputation_time
                                           + aggregation_validation_time),
                "mixture_bic": self.reputation.calibrator.bic,
                "semantic_risk": semantic_risk,
                "geometric_risk": geometric_risk,
                "round": round_index + 1,
                "selected_clients": selected,
                "true_malicious_clients": malicious,
                "predicted_malicious_clients": predicted,
                "attack_strategy": resolved["strategy"] if resolved else "none",
                "attack_name": resolved["name"] if resolved else "none",
                "attack_params": {k: v for k, v in (resolved or {}).items() if k not in {"strategy", "name"}},
                **task,
                **detection,
                **clipping_metrics,
                **aggregation_metrics,
                "local_loss_mean": float(np.mean([result[1]["local_loss"] for result in outputs.values()])),
                "update_norm_mean": float(np.mean([torch.linalg.vector_norm(x).item() for x in updates.values()])),
                "global_update_norm": float(torch.linalg.vector_norm(global_update).item()),
                "global_update_scale": update_scale,
                "reference_loss_before": reference_loss_before,
                "reference_loss_after": reference_loss_after,
                "effective_client_count": effective_client_count(weights),
                "malicious_weight_mass": float(malicious_mass * update_scale),
                "aggregation_weights": weights,
                "risk_posterior": {
                    client_id: record["risk"] for client_id, record in trust_records.items()
                },
                "trust": {
                    client_id: record["trust"] for client_id, record in trust_records.items()
                },
                "slow_trust": {
                    client_id: record["slow_trust"] for client_id, record in trust_records.items()
                },
                "changepoint_probability": {
                    client_id: record["changepoint_probability"] for client_id, record in trust_records.items()
                },
                "joint_anomaly_probability": {
                    client_id: record["anomaly_probability"] for client_id, record in trust_records.items()
                },
                "evidence_certainty": {
                    client_id: record["evidence_certainty"] for client_id, record in trust_records.items()
                },
                "semantic_alignment": alignments,
                "semantic_probability": semantic_probability,
                "semantic_median": semantic_median,
                "semantic_scale": semantic_scale,
                "geometry_score": geometry_scores,
                "geometry_probability": geometry_probability,
                "full_geometry_probability": full_geometry_probability,
                "residual_geometry_probability": residual_geometry_probability,
                "evidence_ablation": evidence_mode,
                "evidence_ablation_scores": evidence_scores,
                "geometry_median": geometry_median,
                "geometry_scale": geometry_scale,
                "client_training_time": client_training_time,
                "reference_computation_time": reference_computation_time,
                "detection_reputation_time": detection_reputation_time,
                "aggregation_validation_time": aggregation_validation_time,
                "evaluation_time": evaluation_time,
                "prototype_computation_time": prototype_computation_time,
                "task_directions_time": task_directions_time,
                "semantic_residual_time": semantic_residual_time,
                "log_spd_time": log_spd_time,
                "student_t_posterior_time": student_t_posterior_time,
                "beta_bocpd_time": beta_bocpd_time,
                "coverage_optimization_time": coverage_optimization_time,
                "reference_check_time": reference_check_time,
                "round_time": time.perf_counter() - started,
            }
            self.results.append(row)
            print(
                f"[TRACE round {round_index + 1:03d}] acc={task['accuracy']:.4f} "
                f"macro_f1={task['macro_f1']:.4f} dacc={detection['dacc']:.3f} "
                f"fpr={detection['fpr']:.3f} fnr={detection['fnr']:.3f} "
                f"mal_mass={malicious_mass:.4f} time={row['round_time']:.2f}s"
            )
        self.final_report = self.results[-1].copy()
        totals = {key: sum(row[key] for row in self.results[-10:]) for key in ("tp","fp","tn","fn")}
        tp, fp, tn, fn = (totals[k] for k in ("tp","fp","tn","fn"))
        self.final_report.update(totals, dacc=(tp+tn)/sum(totals.values()),
                                 fpr=fp/max(fp+tn, 1), fnr=fn/max(tp+fn, 1),
                                 detection_precision=tp/max(tp+fp, 1),
                                 detection_recall=tp/max(tp+fn, 1),
                                 detection_f1=2*tp/max(2*tp+fp+fn, 1))
        return self.results

    def save(self, output):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "run_config.json").open("w", encoding="utf-8") as handle:
            json.dump(self.config, handle, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))
        with (output / "latest_trust.json").open("w", encoding="utf-8") as handle:
            json.dump(self.latest_trust, handle, indent=2)
        with (output / "detection_last10.json").open("w", encoding="utf-8") as handle:
            json.dump({k: self.final_report[k] for k in ("tp","fp","tn","fn","dacc","fpr","fnr")},
                      handle, indent=2)
        torch.save(self.model.state_dict(), output / "model.pt")
        with (output / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(self.results, handle, ensure_ascii=False, indent=2)
        with (output / "reference_coverage.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "class_counts": self.reference_class_counts,
                    "missing_classes": self.reference_missing_classes,
                    "total": int(sum(self.reference_class_counts)),
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        with (output / "classification_report.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    key: self.final_report[key]
                    for key in (
                        "accuracy", "balanced_accuracy", "macro_f1", "micro_f1", "weighted_f1",
                        "worst_class_recall", "per_class_precision", "per_class_recall",
                        "per_class_f1", "per_class_support", "confusion_matrix", "test_loss",
                    )
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        with (output / "label_map.json").open("w", encoding="utf-8") as handle:
            json.dump(self.label_map, handle, ensure_ascii=False, indent=2)
