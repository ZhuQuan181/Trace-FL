from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def classifier_slice(model):
    offset = 0
    start = end = None
    for name, parameter in model.named_parameters():
        next_offset = offset + parameter.numel()
        if name.startswith("classifier."):
            start = offset if start is None else start
            end = next_offset
        offset = next_offset
    if start is None:
        raise ValueError("model must expose a classifier module")
    return slice(start, end)


@torch.no_grad()
def compute_prototypes(model, loader, num_classes, device, max_batches=0):
    model.to(device).eval()
    sums = None
    counts = torch.zeros(num_classes, device=device)
    for batch_index, (data, labels) in enumerate(loader):
        if max_batches and batch_index >= int(max_batches):
            break
        data, labels = data.to(device), labels.long().to(device)
        features = model.forward_features(data)
        if sums is None:
            sums = torch.zeros(num_classes, features.shape[1], device=device)
        sums.index_add_(0, labels, features)
        counts.index_add_(0, labels, torch.ones_like(labels, dtype=torch.float32))
    if sums is None:
        raise ValueError("reference loader is empty")
    prototypes = sums / counts.clamp_min(1.0).unsqueeze(1)
    prototypes = F.normalize(prototypes, dim=1)
    model.cpu()
    return prototypes.cpu(), counts.cpu()


@torch.no_grad()
def class_descent_directions(model, loader, num_classes, device, max_batches=0):
    model.to(device).eval()
    classifier = model.classifier
    feature_dim = classifier.in_features
    weight = torch.zeros(num_classes, num_classes, feature_dim, device=device)
    bias = torch.zeros(num_classes, num_classes, device=device)
    counts = torch.zeros(num_classes, device=device)
    for batch_index, (data, labels) in enumerate(loader):
        if max_batches and batch_index >= int(max_batches):
            break
        data, labels = data.to(device), labels.long().to(device)
        features = model.forward_features(data)
        logits = classifier(features)
        descent_bias = F.one_hot(labels, num_classes).float() - F.softmax(logits, dim=1)
        for class_index in labels.unique().tolist():
            mask = labels == class_index
            weight[class_index] += descent_bias[mask].T @ features[mask]
            bias[class_index] += descent_bias[mask].sum(dim=0)
            counts[class_index] += int(mask.sum())
    directions = []
    for class_index in range(num_classes):
        if counts[class_index] <= 0:
            directions.append(None)
        else:
            directions.append(
                torch.cat(
                    [
                        (weight[class_index] / counts[class_index]).reshape(-1),
                        bias[class_index] / counts[class_index],
                    ]
                ).cpu()
            )
    model.cpu()
    return directions


def conditioned_semantic_evidence(updates, distributions, directions, head_slice, reference_distribution=None):
    alignments, residuals = {}, {}
    available = [index for index, direction in enumerate(directions) if direction is not None]
    for client_id, update in updates.items():
        probabilities = np.asarray(distributions[client_id], dtype=np.float64)
        mass = sum(probabilities[index] for index in available)
        if mass <= 0 and reference_distribution is not None:
            probabilities = np.asarray(reference_distribution, dtype=float)
            mass = sum(probabilities[index] for index in available)
        if mass <= 0:
            alignments[client_id] = 0.0
            residuals[client_id] = update.clone()
            continue
        expected = sum(
            (float(probabilities[index]) / mass) * directions[index]
            for index in available
        )
        head = update[head_slice]
        expected_norm_sq = float(torch.dot(expected, expected).item())
        if expected_norm_sq == 0 or torch.linalg.vector_norm(head) == 0:
            alignment = 0.0
            coefficient = 0.0
        else:
            alignment = float(F.cosine_similarity(head[None], expected[None], eps=1e-30).clamp(-1, 1).item())
            coefficient = max(float(torch.dot(head, expected).item()) / expected_norm_sq, 0.0)
        residual = update.clone()
        residual[head_slice] = head - coefficient * expected
        alignments[client_id] = alignment
        residuals[client_id] = residual
    return alignments, residuals


def robust_tail_probability(values, harmful_low, tail_z, temperature, min_scale):
    ids = list(values)
    array = np.asarray([values[x] for x in ids], dtype=np.float64)
    median = float(np.median(array))
    scale = max(1.4826 * float(np.median(np.abs(array - median))), float(min_scale))
    result = {}
    for client_id, value in values.items():
        zscore = (median - value) / scale if harmful_low else (value - median) / scale
        result[client_id] = float(1.0 / (1.0 + np.exp(-(zscore - tail_z) / max(temperature, 1e-6))))
    return result, median, scale


def evidence_score_variants(
    unified_direction,
    class_semantic,
    full_geometry,
    residual_geometry,
    joint_geometry,
    posterior,
):
    """Return named client anomaly scores required by Table 5-7."""
    return {
        "unified_direction": dict(unified_direction),
        "class_semantic": dict(class_semantic),
        "full_geometry": dict(full_geometry),
        "residual_geometry": dict(residual_geometry),
        "joint_geometry": dict(joint_geometry),
        "semantic_geometric_posterior": dict(posterior),
    }
