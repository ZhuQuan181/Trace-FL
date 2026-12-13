from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class TrafficTwoNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward_features(self, x):
        return self.encoder(x)

    def forward(self, x):
        return self.classifier(self.forward_features(x))


class ResidualByteBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2, bias=False)
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(1, channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class ByteResidualCNN(nn.Module):
    def __init__(self, embedding_dim, channels, blocks, hidden_size, num_classes, dropout):
        super().__init__()
        self.byte_embedding = nn.Embedding(256, embedding_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(embedding_dim, channels, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(1, channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(*[ResidualByteBlock(channels) for _ in range(blocks)])
        self.projector = nn.Sequential(
            nn.Linear(channels, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward_features(self, x):
        tokens = torch.clamp(torch.round(x * 255.0), 0, 255).long()
        x = self.byte_embedding(tokens).transpose(1, 2)
        x = self.blocks(self.stem(x)).mean(dim=2)
        return self.projector(x)

    def forward(self, x):
        return self.classifier(self.forward_features(x))


def build_model(config, input_size, num_classes):
    name = str(config.get("name", "two_nn")).lower()
    if name == "two_nn":
        model = TrafficTwoNN(input_size, int(config.get("hidden_size", 256)), num_classes)
    elif name == "byte_cnn":
        model = ByteResidualCNN(
            int(config.get("embedding_dim", 16)),
            int(config.get("channels", 64)),
            int(config.get("blocks", 3)),
            int(config.get("hidden_size", 256)),
            num_classes,
            float(config.get("dropout", 0.1)),
        )
    else:
        raise ValueError(f"unsupported traffic model: {name}")

    init_type = str(config.get("init_type", "xavier"))
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            if init_type == "xavier":
                nn.init.xavier_normal_(module.weight)
            elif init_type == "kaiming":
                nn.init.kaiming_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model
