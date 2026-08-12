"""Reference-faithful feature-level MIL architectures.

Source provenance
-----------------
AbMIL gated attention:
  Ilse et al. official AttentionDeepMIL implementation,
  commit eb0434ba2795711a45d693d60120ae53532b1b93.
CLAM-SB:
  Mahmood Lab CLAM ``models/model_clam.py``,
  commit 53e2409d4a8189c682c173382964a85f114f923c.
TransMIL:
  Shao et al. TransMIL ``models/TransMIL.py``,
  commit 9d6aee57c7c72375fb9132dc58cd8c9b0f0a949c.

These are feature-level architectural reproductions, not copies of the
upstream training programs. AbMIL retains the official M=500, L=128 gated
pooling operator after replacing its image CNN with a 1536-to-500 projection
and uses no dropout. CLAM-SB changes its input projection from 1024 to 1536.
TransMIL changes its input projection to 1536 and places the class token on
``h.device`` instead of calling ``.cuda()``. TransMIL's PPEG acts on token
sequence order reshaped to a pseudo-grid; it does not consume physical WSI
coordinates and must not be described as explicit coordinate modeling.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


REFERENCE_COMMITS = {
    "AbMIL": "eb0434ba2795711a45d693d60120ae53532b1b93",
    "CLAM_SB": "53e2409d4a8189c682c173382964a85f114f923c",
    "TransMIL": "9d6aee57c7c72375fb9132dc58cd8c9b0f0a949c",
}
PORT_PROFILE = "prov-gigapath-1536-feature-ports-v2"


class GatedAttentionMIL(nn.Module):
    """Ilse et al. gated attention applied to precomputed tile features."""

    def __init__(
        self,
        input_dim: int = 1536,
        hidden_dim: int = 500,
        attention_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        projection: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        ]
        if dropout:
            projection.append(nn.Dropout(dropout))
        self.feature_projection = nn.Sequential(*projection)
        self.attention_v = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim), nn.Tanh()
        )
        self.attention_u = nn.Sequential(
            nn.Linear(hidden_dim, attention_dim), nn.Sigmoid()
        )
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.feature_projection(features)
        attention = self.attention_w(
            self.attention_v(hidden) * self.attention_u(hidden)
        ).transpose(1, 0)
        attention_raw = attention
        attention = F.softmax(attention, dim=1)
        pooled = torch.mm(attention, hidden)
        positive_logit = self.classifier(pooled)
        logits = torch.cat(
            [torch.zeros_like(positive_logit), positive_logit], dim=1
        )
        return {
            "logits": logits,
            "attention_raw": attention_raw,
            "attention": attention,
        }


class AttnNet(nn.Module):
    def __init__(
        self, input_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.0
    ):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
        ]
        if dropout:
            layers.append(nn.Dropout(0.25))
        layers.append(nn.Linear(hidden_dim, 1))
        self.module = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.module(x), x


class AttnNetGated(nn.Module):
    def __init__(
        self, input_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.0
    ):
        super().__init__()
        attention_a: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
        ]
        attention_b: list[nn.Module] = [
            nn.Linear(input_dim, hidden_dim),
            nn.Sigmoid(),
        ]
        if dropout:
            attention_a.append(nn.Dropout(0.25))
            attention_b.append(nn.Dropout(0.25))
        self.attention_a = nn.Sequential(*attention_a)
        self.attention_b = nn.Sequential(*attention_b)
        self.attention_c = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attention = self.attention_a(x) * self.attention_b(x)
        return self.attention_c(attention), x


class CLAMSingleBranch(nn.Module):
    """CLAM-SB port retaining upstream bag and instance objectives."""

    def __init__(
        self,
        *,
        gate: bool = True,
        size: str = "small",
        dropout: float = 0.25,
        k_sample: int = 8,
        n_classes: int = 2,
        subtyping: bool = False,
        input_dim: int = 1536,
    ):
        super().__init__()
        size_dict = {
            "small": [input_dim, 512, 256],
            "big": [input_dim, 512, 384],
        }
        if size not in size_dict:
            raise ValueError(f"Unknown CLAM size: {size}")
        dimensions = size_dict[size]
        layers: list[nn.Module] = [
            nn.Linear(dimensions[0], dimensions[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]
        attention: nn.Module
        if gate:
            attention = AttnNetGated(
                input_dim=dimensions[1],
                hidden_dim=dimensions[2],
                dropout=dropout,
            )
        else:
            attention = AttnNet(
                input_dim=dimensions[1],
                hidden_dim=dimensions[2],
                dropout=dropout,
            )
        layers.append(attention)
        self.attention_net = nn.Sequential(*layers)
        self.classifiers = nn.Linear(dimensions[1], n_classes)
        self.instance_classifiers = nn.ModuleList(
            nn.Linear(dimensions[1], 2) for _ in range(n_classes)
        )
        self.k_sample = k_sample
        self.instance_loss_fn = nn.CrossEntropyLoss()
        self.n_classes = n_classes
        self.subtyping = subtyping

    @staticmethod
    def positive_targets(length: int, device: torch.device) -> torch.Tensor:
        return torch.full((length,), 1, device=device).long()

    @staticmethod
    def negative_targets(length: int, device: torch.device) -> torch.Tensor:
        return torch.full((length,), 0, device=device).long()

    def instance_evaluation(
        self,
        attention: torch.Tensor,
        hidden: torch.Tensor,
        classifier: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if attention.ndim == 1:
            attention = attention.view(1, -1)
        if hidden.shape[0] < self.k_sample:
            raise ValueError(
                f"CLAM requires at least {self.k_sample} instances per bag"
            )
        top_positive_ids = torch.topk(attention, self.k_sample)[1][-1]
        top_negative_ids = torch.topk(
            -attention, self.k_sample, dim=1
        )[1][-1]
        top_positive = torch.index_select(
            hidden, dim=0, index=top_positive_ids
        )
        top_negative = torch.index_select(
            hidden, dim=0, index=top_negative_ids
        )
        targets = torch.cat(
            [
                self.positive_targets(self.k_sample, hidden.device),
                self.negative_targets(self.k_sample, hidden.device),
            ]
        )
        instances = torch.cat([top_positive, top_negative], dim=0)
        logits = classifier(instances)
        predictions = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        loss = self.instance_loss_fn(logits, targets)
        return loss, predictions, targets

    def instance_evaluation_out(
        self,
        attention: torch.Tensor,
        hidden: torch.Tensor,
        classifier: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if attention.ndim == 1:
            attention = attention.view(1, -1)
        top_ids = torch.topk(attention, self.k_sample)[1][-1]
        top_instances = torch.index_select(hidden, dim=0, index=top_ids)
        targets = self.negative_targets(self.k_sample, hidden.device)
        logits = classifier(top_instances)
        predictions = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        return self.instance_loss_fn(logits, targets), predictions, targets

    def forward(
        self,
        features: torch.Tensor,
        *,
        label: torch.Tensor | None = None,
        instance_eval: bool = False,
        return_features: bool = False,
        attention_only: bool = False,
    ) -> dict[str, Any]:
        attention, hidden = self.attention_net(features)
        attention = attention.transpose(1, 0)
        if attention_only:
            return {"attention_raw": attention}
        attention_raw = attention
        attention = F.softmax(attention, dim=1)
        instance_loss = torch.tensor(0.0, device=features.device)
        instance_predictions: list[np.ndarray] = []
        instance_targets: list[np.ndarray] = []
        if instance_eval:
            if label is None:
                raise ValueError("CLAM instance evaluation requires a label")
            one_hot = F.one_hot(label, num_classes=self.n_classes).squeeze()
            for index, classifier in enumerate(self.instance_classifiers):
                if int(one_hot[index].item()) == 1:
                    loss, predictions, targets = self.instance_evaluation(
                        attention, hidden, classifier
                    )
                elif self.subtyping:
                    loss, predictions, targets = self.instance_evaluation_out(
                        attention, hidden, classifier
                    )
                else:
                    continue
                instance_loss = instance_loss + loss
                instance_predictions.append(predictions.detach().cpu().numpy())
                instance_targets.append(targets.detach().cpu().numpy())
            if self.subtyping:
                instance_loss = instance_loss / len(self.instance_classifiers)
        pooled = torch.mm(attention, hidden)
        logits = self.classifiers(pooled)
        output: dict[str, Any] = {
            "logits": logits,
            "attention_raw": attention_raw,
            "attention": attention,
            "instance_loss": instance_loss,
            "instance_predictions": instance_predictions,
            "instance_targets": instance_targets,
        }
        if return_features:
            output["features"] = pooled
        return output


class TransLayer(nn.Module):
    def __init__(self, dimension: int = 512):
        super().__init__()
        try:
            from nystrom_attention import NystromAttention
        except ImportError as exc:
            raise ImportError(
                "TransMIL requires nystrom-attention==0.0.14"
            ) from exc
        self.norm = nn.LayerNorm(dimension)
        self.attention = NystromAttention(
            dim=dimension,
            dim_head=dimension // 8,
            heads=8,
            num_landmarks=dimension // 2,
            pinv_iterations=6,
            residual=True,
            dropout=0.1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attention(self.norm(x))


class PPEG(nn.Module):
    def __init__(self, dimension: int = 512):
        super().__init__()
        self.projection_7 = nn.Conv2d(
            dimension, dimension, 7, 1, 3, groups=dimension
        )
        self.projection_5 = nn.Conv2d(
            dimension, dimension, 5, 1, 2, groups=dimension
        )
        self.projection_3 = nn.Conv2d(
            dimension, dimension, 3, 1, 1, groups=dimension
        )

    def forward(
        self, x: torch.Tensor, height: int, width: int
    ) -> torch.Tensor:
        batch, _, channels = x.shape
        class_token, feature_tokens = x[:, 0], x[:, 1:]
        feature_map = feature_tokens.transpose(1, 2).view(
            batch, channels, height, width
        )
        feature_map = (
            self.projection_7(feature_map)
            + feature_map
            + self.projection_5(feature_map)
            + self.projection_3(feature_map)
        )
        tokens = feature_map.flatten(2).transpose(1, 2)
        return torch.cat((class_token.unsqueeze(1), tokens), dim=1)


class TransMILReference(nn.Module):
    def __init__(self, input_dim: int = 1536, n_classes: int = 2):
        super().__init__()
        self.position_layer = PPEG(dimension=512)
        self.input_projection = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU()
        )
        self.class_token = nn.Parameter(torch.randn(1, 1, 512))
        self.layer_1 = TransLayer(dimension=512)
        self.layer_2 = TransLayer(dimension=512)
        self.norm = nn.LayerNorm(512)
        self.classifier = nn.Linear(512, n_classes)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim == 2:
            features = features.unsqueeze(0)
        hidden = self.input_projection(features.float())
        n_instances = hidden.shape[1]
        height = width = int(math.ceil(math.sqrt(n_instances)))
        padding = height * width - n_instances
        if padding:
            hidden = torch.cat([hidden, hidden[:, :padding, :]], dim=1)
        class_tokens = self.class_token.expand(
            hidden.shape[0], -1, -1
        ).to(hidden.device)
        hidden = torch.cat((class_tokens, hidden), dim=1)
        hidden = self.layer_1(hidden)
        hidden = self.position_layer(hidden, height, width)
        hidden = self.layer_2(hidden)
        pooled = self.norm(hidden)[:, 0]
        return {"logits": self.classifier(pooled)}


def build_reference_model(
    name: str, *, input_dim: int = 1536, dropout: float | None = None
) -> nn.Module:
    if name == "AbMIL":
        if dropout not in (None, 0.0):
            raise ValueError(
                "Reference AbMIL does not use projection dropout"
            )
        return GatedAttentionMIL(input_dim=input_dim, dropout=0.0)
    if name == "CLAM_SB":
        return CLAMSingleBranch(
            input_dim=input_dim,
            dropout=0.25 if dropout is None else dropout,
            k_sample=8,
        )
    if name == "TransMIL":
        if dropout not in (None, 0.0):
            raise ValueError("Reference TransMIL dropout is architecture-fixed")
        return TransMILReference(input_dim=input_dim)
    raise ValueError(f"Unknown MIL model: {name}")
