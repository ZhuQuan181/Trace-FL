from __future__ import annotations

import copy

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .attacks import flip_labels


class _Relabeled(Dataset):
    def __init__(self, data, labels):
        self.data, self.labels = data, labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index][0], self.labels[index]


class TraceClient:
    def __init__(self, client_id, dataset, device, training_config, num_classes):
        self.id = int(client_id)
        self.dataset = dataset
        self.device = device
        self.config = training_config
        self.num_classes = int(num_classes)
        self.flipped = {}

    def train(self, global_model, prototypes=None, attack=None):
        model = copy.deepcopy(global_model).to(self.device)
        model.train()
        options = dict(self.config.get("optimizer", {}))
        name = options.pop("name", "adam").lower()
        if name == "adam":
            options.setdefault("lr", 1e-3)
            options.setdefault("weight_decay", 1e-4)
            optimizer = torch.optim.Adam(model.parameters(), **options)
        elif name == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), **options)
        else:
            raise ValueError(f"unsupported optimizer: {name}")
        dataset = self.dataset
        if attack and attack["name"] == "label_flipping":
            probability = float(attack.get("p", 1.0))
            if probability not in self.flipped:
                labels = torch.tensor([int(dataset[j][1]) for j in range(len(dataset))])
                self.flipped[probability] = flip_labels(labels, self.num_classes, probability)
            dataset = _Relabeled(dataset, self.flipped[probability])
        loader = DataLoader(
            dataset,
            batch_size=int(self.config["batch_size"]),
            shuffle=True,
            num_workers=0,
            pin_memory=str(self.device).startswith("cuda"),
        )
        prototype_config = self.config.get("prototype_loss", {})
        prototype_weight = float(prototype_config.get("weight", 0.0))
        use_prototypes = prototype_config.get("enabled", False) and prototypes is not None
        if use_prototypes:
            prototypes = prototypes.to(self.device)
        prox_mu = float(self.config.get("prox_mu", 0.0))
        global_parameters = [parameter.detach().to(self.device) for parameter in global_model.parameters()]

        loss_total = 0.0
        sample_total = 0
        for _ in range(int(self.config["local_epochs"])):
            for data, labels in loader:
                data, labels = data.to(self.device), labels.long().to(self.device)
                optimizer.zero_grad(set_to_none=True)
                features = model.forward_features(data)
                logits = model.classifier(features)
                loss = F.cross_entropy(logits, labels)
                if use_prototypes:
                    targets = prototypes[labels]
                    loss = loss + prototype_weight * (
                        1.0 - F.cosine_similarity(features, targets, dim=1)
                    ).mean()
                if prox_mu > 0.0:
                    loss = loss + 0.5 * prox_mu * sum(
                        (parameter - reference).pow(2).sum()
                        for parameter, reference in zip(model.parameters(), global_parameters)
                    )
                loss.backward()
                optimizer.step()
                loss_total += float(loss.item()) * len(labels)
                sample_total += len(labels)

        global_vector = torch.nn.utils.parameters_to_vector(global_model.parameters()).detach().cpu()
        local_vector = torch.nn.utils.parameters_to_vector(model.parameters()).detach().cpu()
        update = local_vector - global_vector
        if attack and attack["name"] == "sign_flipping":
            update *= float(attack.get("scale", -5.0))
        elif attack and attack["name"] == "gaussian":
            # One scale per layer, including its bias.
            groups = {}
            for name, param in model.named_parameters():
                layer = name.rsplit(".", 1)[0]
                groups[layer] = groups.get(layer, 0) + param.numel()
            update = torch.cat([
                block + torch.randn_like(block)*block.std(unbiased=False)*float(attack.get("sigma", 1.0))
                for block in update.split(list(groups.values()))
            ])
        model.cpu()
        return update, {"local_loss": loss_total / max(sample_total, 1)}
