from __future__ import annotations

import copy

import torch


ALIASES = {
    "lf": "label_flipping",
    "label_flipping": "label_flipping",
    "gaussian": "gaussian",
    "gaussian_attack": "gaussian",
    "sf": "sign_flipping",
    "sign_flipping": "sign_flipping",
    "lie": "lie",
    "none": "none",
}


def normalize_attack(name):
    key = str(name).strip().lower()
    if key not in ALIASES:
        raise ValueError(f"unsupported attack: {name}")
    return ALIASES[key]


def _schedule(value, round_index, rounds):
    start, end = map(float, value)
    ratio = round_index / max(int(rounds) - 1, 1)
    return start + ratio * (end - start)


def resolve_attack(config, round_index, rounds):
    if not config.get("enabled", False):
        return None
    strategy = str(config.get("strategy", "Static"))
    profile = copy.deepcopy(config.get("profile", {}))
    active_windows = profile.get("active_windows")
    interval = (0, rounds-1)
    if active_windows is not None:
        windows = []
        for window in active_windows:
            if len(window) != 2:
                raise ValueError("profile.active_windows entries must be [start_round, end_round]")
            start, end = (int(value) for value in window)
            if start > end:
                raise ValueError("profile.active_windows start must not exceed end")
            windows.append((start, end))
        interval = next(((a,b) for a,b in windows if a <= round_index <= b), None)
        if interval is None:
            return None
    active_rounds = profile.get("active_rounds")
    if active_rounds is not None:
        if len(active_rounds) != 2:
            raise ValueError("profile.active_rounds must be [start_round, end_round]")
        start, end = (int(value) for value in active_rounds)
        if start > end:
            raise ValueError("profile.active_rounds start must not exceed end")
        if int(round_index) < start or int(round_index) > end:
            return None
        interval = (start, end)
    if "active_start" in profile and int(round_index) < int(profile["active_start"]):
        return None
    if "active_end" in profile and int(round_index) > int(profile["active_end"]):
        return None
    if strategy in {"Alternating", "Hybrid"}:
        names = profile.get("attacks", [profile.get("base_attack", "label_flipping")])
        name = normalize_attack(names[round_index % len(names)])
    else:
        name = normalize_attack(profile.get("base_attack", "label_flipping"))
    values = dict(profile.get("fixed", {}))
    values.update((profile.get("attack_params", {}) or {}).get(name, {}))
    if strategy in {"Adaptive", "Hybrid"}:
        values.update(
            {key: _schedule(value, round_index, rounds) for key, value in profile.get("schedules", {}).items()}
        )
    if name == "none":
        return None
    if name == "lie":
        values.setdefault("z", 1.5)
        if strategy.lower() == "gradual":
            a, b = max(interval[0], int(profile.get("active_start", 0))), min(interval[1], int(profile.get("active_end", rounds-1)))
            values["z"] *= (round_index-a+1)/(b-a+1)
    return {"strategy": strategy, "name": name, **values}


def flip_labels(labels, num_classes, probability):
    probability = min(max(float(probability), 0.0), 1.0)
    flipped = (labels + torch.randint_like(labels, 1, int(num_classes))) % int(num_classes)
    if probability >= 1.0:
        return flipped
    mask = torch.rand(labels.shape, device=labels.device) < probability
    return torch.where(mask, flipped, labels)


def apply_lie(updates, malicious_ids, z=1.5):
    result = {client_id: update.clone() for client_id, update in updates.items()}
    malicious = set(malicious_ids) & set(updates)
    benign = [update for client_id, update in updates.items() if client_id not in malicious]
    if not malicious or not benign:
        return result
    matrix = torch.stack(benign)
    forged = matrix.mean(dim=0) + float(z) * matrix.std(dim=0, unbiased=False)
    for client_id in malicious:
        result[client_id] = forged.clone()
    return result


def clip_updates(updates, enabled=True, multiplier=5.0, max_norm=None, epsilon=1e-12):
    if not updates:
        return updates, {"update_clip_threshold": 0.0, "clipped_update_count": 0}
    for client_id, update in updates.items():
        if not torch.isfinite(update).all():
            raise ValueError(f"client {client_id} returned a non-finite update")
    norms = torch.tensor([torch.linalg.vector_norm(x.float()) for x in updates.values()])
    if not enabled:
        return updates, {"update_clip_threshold": 0.0, "clipped_update_count": 0}
    median = torch.quantile(norms, .5)
    mad = torch.quantile((norms - median).abs(), .5)
    threshold = float(median + max(float(multiplier), 0.) * mad)
    if max_norm is not None:
        threshold = min(threshold, max(float(max_norm), 0.0))
    result, clipped = {}, 0
    for client_id, update in updates.items():
        norm = float(torch.linalg.vector_norm(update.float()).item())
        if max(norm, epsilon) > threshold:
            result[client_id] = update * (threshold / max(norm, epsilon))
            clipped += 1
        else:
            result[client_id] = update
    return result, {"update_clip_threshold": threshold, "clipped_update_count": clipped}
