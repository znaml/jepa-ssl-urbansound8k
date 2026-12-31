"""Supervised classifier = Backbone + global pooling + LayerNorm/Dropout/Linear head.

Subclassing Backbone keeps parameter names identical to the supervised checkpoint
(``stem.*``, ``stage1.*``, ... ``head.*``), so the saved file feeds
``load_pretrained_backbone`` directly.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from jepa_ssl.models.backbone import BACKBONE_DIM, Backbone, _remap_keys


class SupervisedClassifier(Backbone):
    def __init__(self, num_classes: int = 10, drop_path_rate: float = 0.2):
        super().__init__(drop_path_rate)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.LayerNorm(BACKBONE_DIM), nn.Dropout(0.3),
                                  nn.Linear(BACKBONE_DIM, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(super().forward(x)).flatten(1))


def load_supervised_classifier(ckpt_path: str | Path, num_classes: int = 10) -> SupervisedClassifier:
    """Load a checkpoint written by the supervised script (original or this repo's naming)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SupervisedClassifier(num_classes)
    model.load_state_dict(_remap_keys(ckpt["model_state_dict"]), strict=True)
    return model
