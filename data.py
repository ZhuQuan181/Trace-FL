from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class TLS13Dataset(Dataset):
    """Dataset for rows stored as [payload bytes, original length, label]."""

    def __init__(self, path, input_size, label_map=None):
        self.path = Path(path)
        with self.path.open("rb") as handle:
            self.rows = pickle.load(handle)
        if not isinstance(self.rows, list) or not self.rows:
            raise ValueError(f"{self.path} must contain a non-empty list")

        raw_labels = np.asarray([int(row[2]) for row in self.rows], dtype=np.int64)
        if label_map is None:
            label_map = {
                label: index
                for index, label in enumerate(sorted(set(raw_labels.tolist())))
            }
        missing = sorted(set(raw_labels.tolist()) - set(label_map))
        if missing:
            raise ValueError(f"labels {missing} are absent from the training label map")

        self.input_size = int(input_size)
        self.label_map = dict(label_map)
        self.labels = np.asarray([label_map[int(x)] for x in raw_labels], dtype=np.int64)
        self.lengths = np.asarray([int(row[1]) for row in self.rows], dtype=np.int64)
        self.sessions = None
        if any(len(row) >= 4 for row in self.rows) and not all(len(row) >= 4 for row in self.rows):
            raise ValueError("inconsistent session identifiers")
        if all(len(row) >= 4 for row in self.rows):
            self.sessions = {row[3] for row in self.rows}
        self.values = np.zeros((len(self.rows), self.input_size), dtype=np.float32)
        for index, row in enumerate(self.rows):
            payload = (np.frombuffer(row[0], dtype=np.uint8) if isinstance(row[0], bytes)
                       else np.asarray(row[0], dtype=np.uint8).reshape(-1))
            # A padded 8x128 burst can contain real bytes after internal zeros.
            valid = (self.input_size if len(payload) == self.input_size else
                     min(len(payload), max(int(self.lengths[index]), 0), self.input_size))
            if valid:
                self.values[index, :valid] = payload[:valid].astype(np.float32) / 255.0
        del self.rows

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        return torch.from_numpy(self.values[index]), int(self.labels[index])


def _base_indices(dataset):
    indices = None
    while isinstance(dataset, Subset):
        current = np.asarray(dataset.indices, dtype=np.int64)
        indices = current if indices is None else current[indices]
        dataset = dataset.dataset
    if indices is None:
        indices = np.arange(len(dataset), dtype=np.int64)
    return dataset, indices


def dataset_labels(dataset):
    base, indices = _base_indices(dataset)
    return base.labels[indices]


def label_distribution(dataset, num_classes):
    counts = np.bincount(dataset_labels(dataset), minlength=int(num_classes)).astype(np.float64)
    return counts / max(counts.sum(), 1.0)


def _subset(dataset, max_samples, seed):
    if not max_samples or int(max_samples) >= len(dataset):
        return dataset
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(dataset), int(max_samples), replace=False))
    return Subset(dataset, indices.tolist())


def _stratified_train_validation_split(dataset, fraction, seed):
    labels = dataset_labels(dataset)
    rng = np.random.default_rng(int(seed))
    validation_indices = []
    for label in np.unique(labels):
        class_indices = np.flatnonzero(labels == label)
        rng.shuffle(class_indices)
        count = min(len(class_indices), max(1, round(len(class_indices) * float(fraction))))
        validation_indices.extend(class_indices[:count].tolist())
    validation_indices = np.asarray(sorted(validation_indices), dtype=np.int64)
    validation_mask = np.ones(len(dataset), dtype=bool)
    validation_mask[validation_indices] = False
    train_indices = np.flatnonzero(validation_mask).astype(np.int64)
    return Subset(dataset, train_indices.tolist()), Subset(dataset, validation_indices.tolist())


def _ensure_class_coverage(reference, pool, num_classes, seed):
    """Backfill one record per class that is absent from the reference set.

    Records are drawn from the dedicated reference pool only, so they cannot
    overlap with client-training samples.  At most one record is added per
    missing class, which bounds the budget overrun by the number of classes.
    """
    counts = np.bincount(dataset_labels(reference), minlength=int(num_classes))
    missing = np.flatnonzero(counts == 0)
    if missing.size == 0:
        return reference
    pool_labels = dataset_labels(pool)
    rng = np.random.default_rng(int(seed))
    extra = []
    for class_index in missing:
        candidates = np.flatnonzero(pool_labels == class_index)
        if candidates.size:
            extra.append(int(rng.choice(candidates)))
    if not extra:
        return reference
    base, indices = _base_indices(reference)
    pool_base, pool_indices = _base_indices(pool)
    if base is not pool_base:
        raise ValueError("reference must be drawn from the dedicated pool")
    return Subset(base, np.concatenate([indices, pool_indices[extra]]).tolist())


def dirichlet_partition(labels, num_clients, alpha, seed, attempts=100):
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for _ in range(int(attempts)):
        parts = [[] for _ in range(int(num_clients))]
        for label in np.unique(labels):
            indices = np.flatnonzero(labels == label)
            rng.shuffle(indices)
            proportions = rng.dirichlet(np.full(int(num_clients), float(alpha)))
            cuts = (np.cumsum(proportions)[:-1] * len(indices)).astype(int)
            for client_id, chunk in enumerate(np.split(indices, cuts)):
                parts[client_id].extend(chunk.tolist())
        if min(map(len, parts)) > 0:
            return [np.asarray(rng.permutation(part), dtype=np.int64) for part in parts]
    raise ValueError("Dirichlet partition left empty clients; increase attempts or data size")


def load_federated_data(config, seed):
    root = Path(config["root"])
    input_size = int(config["input_size"])
    train = TLS13Dataset(root / config["train_file"], input_size)
    label_map = train.label_map
    valid_file = config.get("reference_file", config.get("valid_file"))
    paths = [(root / name).resolve() for name in
             (config["train_file"], valid_file, config.get("validation_file"), config.get("acceptance_file"), config["test_file"]) if name]
    if len(set(paths)) != len(paths):
        raise ValueError("training, reference, validation and test files must be distinct")
    sessions = set()
    def check_split(part):
        if (part.sessions is None) != (train.sessions is None):
            raise ValueError("inconsistent session identifiers across splits")
        if part.sessions is not None:
            if sessions.intersection(part.sessions):
                raise ValueError("session overlap between data partitions")
            sessions.update(part.sessions)
        return part
    check_split(train)
    if config.get("validation_file"):
        # Validate the held-out split's label map without using it for training.
        check_split(TLS13Dataset(root / config["validation_file"], input_size, label_map=label_map))
    if config.get("acceptance_file"):
        check_split(TLS13Dataset(root / config["acceptance_file"], input_size, label_map=label_map))
    if valid_file is None:
        if train.sessions is not None:
            raise ValueError("supply a session-disjoint reference_file for session-tagged data")
        train, reference = _stratified_train_validation_split(
            train,
            config.get("reference_fraction", config.get("validation_fraction", 5/85)),
            config.get("validation_seed", 42),
        )
        reference_pool = reference
    else:
        reference_pool = TLS13Dataset(root / valid_file, input_size, label_map=label_map)
        reference = check_split(reference_pool)
    test = TLS13Dataset(root / config["test_file"], input_size, label_map=label_map)
    check_split(test)
    train = _subset(train, config.get("max_train_samples"), seed)
    reference = _subset(reference, config.get("max_valid_samples"), seed + 1)
    if config.get("ensure_class_coverage", True):
        reference = _ensure_class_coverage(reference, reference_pool, len(label_map), seed + 1)
        if len(np.unique(dataset_labels(reference))) != len(label_map):
            raise ValueError("reference pool lacks a class; set ensure_class_coverage=False only for incomplete coverage")
    test = _subset(test, config.get("max_test_samples"), seed + 2)

    labels = dataset_labels(train)
    clients = int(config["num_clients"])
    if config.get("iid", False):
        rng = np.random.default_rng(seed)
        parts = np.array_split(rng.permutation(len(train)), clients)
    else:
        parts = dirichlet_partition(labels, clients, config.get("alpha", 0.1), seed, config.get("partition_attempts", 100))
    if not all(len(part) for part in parts):
        raise ValueError("empty client dataset")
    datasets = [Subset(train, part.tolist()) for part in parts]
    return datasets, reference, test, label_map
