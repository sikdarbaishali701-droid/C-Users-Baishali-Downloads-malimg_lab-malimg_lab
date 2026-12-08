"""Model registry. `malcnn` is the standardized backbone; add others to MODELS."""
from __future__ import annotations

import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class MalCNN(nn.Module):
    """4 x (conv-bn-relu x2 + maxpool) -> global avg pool -> dropout -> linear.
    Input-size agnostic (>=16 px), ~1.2M params at width=32."""

    def __init__(self, num_classes, in_ch=1, width=32, dropout=0.3):
        super().__init__()
        ws = [width, width * 2, width * 4, width * 8]
        layers, c = [], in_ch
        for w in ws:
            layers.append(_block(c, w)); c = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


def _resnet18(num_classes, in_ch=1, pretrained=False, **_):
    import torchvision
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    old = m.conv1
    m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
    if pretrained:  # collapse RGB filters to one channel
        m.conv1.weight.data = old.weight.data.sum(1, keepdim=True)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


MODELS = {
    "malcnn": lambda num_classes, in_ch=1, width=32, dropout=0.3, **_: MalCNN(num_classes, in_ch, width, dropout),
    "resnet18": _resnet18,
}


def build_model(name, num_classes, **kw):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {list(MODELS)}")
    return MODELS[name](num_classes, **kw)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
