from __future__ import annotations

import hashlib

import numpy as np
import torch


def parameter_layout(model):
    layout = []
    offset = 0
    for name, parameter in model.named_parameters():
        layout.append((name, slice(offset, offset + parameter.numel()), tuple(parameter.shape)))
        offset += parameter.numel()
    return layout


def _seed(name):
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little")


from functools import lru_cache


@lru_cache(maxsize=64)
def _projections(name, rows, cols, dim):
    generator = torch.Generator(device="cpu").manual_seed(_seed(name))
    return (torch.randn(dim, rows, generator=generator, dtype=torch.double)/rows**.5,
            torch.randn(cols, dim, generator=generator, dtype=torch.double)/cols**.5)


def log_spd_signatures(update, layout, signature_dim=8, epsilon=1e-3):
    dim = int(signature_dim)
    params = {name: update[section].reshape(shape).double().cpu()
              for name, section, shape in layout}
    signatures = {}
    for name, w in params.items():
        if not name.endswith(".weight") or w.ndim < 2:
            continue
        layer = name[:-7]
        matrix = w.reshape(w.shape[0], -1)
        bias = params.get(layer + ".bias")
        if bias is not None:
            matrix = torch.cat([matrix, bias[:, None]], dim=1)
        left, right = _projections(layer, *matrix.shape, dim)
        projected = left @ matrix @ right
        gram = projected @ projected.T
        gram /= torch.linalg.matrix_norm(gram).clamp_min(1e-12)
        gram += float(epsilon)*torch.eye(dim, dtype=torch.double)
        values, vectors = torch.linalg.eigh(gram)
        signatures[layer] = (vectors * values.clamp_min(epsilon).log()) @ vectors.T
    if not signatures:
        raise ValueError("no layer matrices found")
    return signatures


def geometric_deviation(updates, residuals, layout, config):
    parts = geometric_deviation_components(updates, residuals, layout, config)
    return combine_geometry(parts, config)


def combine_geometry(parts, config):
    return {i: score + float(config.get("residual_weight", .25))*parts["residual"][i]
            for i, score in parts["full"].items()}


def geometric_deviation_components(updates, residuals, layout, config):
    """Return full-update and residual-only Log-SPD deviations separately."""
    full = {
        client_id: log_spd_signatures(update, layout, config.get("signature_dim", 8), config.get("epsilon", 1e-3))
        for client_id, update in updates.items()
    }
    residual = {
        client_id: log_spd_signatures(update, layout, config.get("signature_dim", 8), config.get("epsilon", 1e-3))
        for client_id, update in residuals.items()
    }
    centers = {
        name: torch.quantile(torch.stack([row[name] for row in full.values()]), .5, dim=0)
        for name in next(iter(full.values()))
    }
    residual_centers = {
        name: torch.quantile(torch.stack([row[name] for row in residual.values()]), .5, dim=0)
        for name in next(iter(full.values()))
    }
    components = {"full": {}, "residual": {}}
    for client_id in updates:
        components["full"][client_id] = float(np.mean([
            float(torch.linalg.matrix_norm(full[client_id][name] - centers[name]).item())
            for name in next(iter(full.values()))
        ]))
        components["residual"][client_id] = float(np.mean([
            float(torch.linalg.matrix_norm(residual[client_id][name] - residual_centers[name]).item())
            for name in next(iter(full.values()))
        ]))
    return components
