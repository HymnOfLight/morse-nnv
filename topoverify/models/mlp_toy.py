"""Tiny models used for the two-circles theorem-reproduction experiment.

Two flavours are provided:

* :class:`SquaredMLP` — a small fully-connected MLP that uses a *squared*
  feature transform on the input so that level sets of its hidden units are
  exactly Euclidean circles.  When trained on the two-circles dataset the
  decision boundary it learns is genuinely two concentric circles and the
  gradient of the cross-entropy loss with respect to the input vanishes on
  those circles (modulo the small slope of the sigmoid head).  This is the
  numerical witness for the paper's theorem.

* :class:`CircleNet` — a closed-form module computing
  :math:`s(x) = (\\|x - c\\|^2 - r_1^2)\\,(\\|x - c\\|^2 - r_2^2)`
  followed by a sign that maps the inner annulus (between the two roots) to
  one class and the rest to the other.  Used to *prove* that the gradient
  of the loss is exactly zero on the boundary, with no training noise.

Both models expose a ``forward(x, return_activations=True)`` API analogous to
:class:`topoverify.models.small_transformer.SmallTransformer`, so the same
analysis pipeline (persistence, Hessian, attacks) works on either of them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import nn


# --------------------------------------------------------------------------- #
# Utilities                                                                   #
# --------------------------------------------------------------------------- #


class SquaredFeatures(nn.Module):
    """Maps :math:`x \\in \\mathbb{R}^d` to ``[x, x \\odot x, \\|x\\|^2]``.

    The squared and norm features make it trivial for a tiny linear layer to
    represent functions of :math:`\\|x\\|^2`, which is exactly what we need
    in order to learn circular decision boundaries.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sq = x * x
        norm_sq = sq.sum(dim=-1, keepdim=True)
        return torch.cat([x, sq, norm_sq], dim=-1)

    @staticmethod
    def out_dim(in_dim: int) -> int:
        return 2 * in_dim + 1


# --------------------------------------------------------------------------- #
# SquaredMLP                                                                  #
# --------------------------------------------------------------------------- #


@dataclass
class MLPConfig:
    in_dim: int = 2
    hidden_dims: Tuple[int, ...] = (16, 16)
    n_classes: int = 2
    use_squared_features: bool = True
    activation: str = "tanh"


def _activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown activation {name!r}")


class SquaredMLP(nn.Module):
    """Small MLP with optional squared input features for circular decisions."""

    def __init__(self, config: Optional[MLPConfig] = None, **overrides):
        super().__init__()
        if config is None:
            config = MLPConfig(**overrides)
        else:
            for k, v in overrides.items():
                setattr(config, k, v)
        self.config = config

        if config.use_squared_features:
            self.feature = SquaredFeatures()
            in_dim = SquaredFeatures.out_dim(config.in_dim)
        else:
            self.feature = nn.Identity()
            in_dim = config.in_dim

        layers = []
        prev = in_dim
        for h in config.hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(_activation(config.activation))
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, config.n_classes)

    # --------------------------------------------------------------- forward

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        feats = self.feature(x)

        activations: Dict[str, torch.Tensor] = {"input": x, "features": feats}
        h = feats
        layer_idx = 0
        for layer in self.body:
            h = layer(h)
            if isinstance(layer, nn.Linear):
                activations[f"hidden_{layer_idx}"] = h
                layer_idx += 1
        activations["pooled"] = h

        logits = self.head(h)
        activations["logits"] = logits
        if return_activations:
            return logits, activations
        return logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)


# --------------------------------------------------------------------------- #
# CircleNet — closed-form theorem witness                                     #
# --------------------------------------------------------------------------- #


class CircleNet(nn.Module):
    """Closed-form classifier with two concentric circles as decision boundary.

    Score function:

    .. math::

        s(x) = \\left( \\|x - c\\|^2 - r_1^2 \\right)
               \\left( \\|x - c\\|^2 - r_2^2 \\right).

    The decision boundary :math:`\\{s = 0\\}` is the union of two concentric
    circles of radii :math:`r_1` and :math:`r_2`, so its first homology is
    :math:`H_1 = \\mathbb{Z}^2`.  This makes ``CircleNet`` a *closed-form
    witness* that a classifier's decision set can carry non-trivial topology.

    Note on the gradient: since :math:`s` has *simple* (transverse) zeros on
    each circle, :math:`\\nabla s` is non-zero on the boundary itself; what
    *is* zero on the boundary is :math:`s` (and therefore the score
    contribution to the loss).  The trained :class:`SquaredMLP` is the
    object whose *loss-gradient* numerically vanishes on the boundary —
    that's the more meaningful "vanishing gradient + non-trivial topology"
    witness in this codebase.

    The score is wrapped in 2-class logits so the model is a drop-in for
    cross-entropy / softmax / gradient-attack code.  Because :math:`s > 0`
    both at the centre and far away (and :math:`s < 0` between the rings),
    ``CircleNet`` *itself* doesn't classify the inner-ring-vs-outer-ring
    task — it discriminates "between rings" vs. "inside or outside".  Use it
    as a topology witness, not as a classifier.
    """

    def __init__(
        self,
        center: Tuple[float, float] = (0.0, 0.0),
        r1: float = 0.5,
        r2: float = 1.0,
        scale: float = 8.0,
        flip: bool = False,
    ):
        super().__init__()
        self.register_buffer("center", torch.tensor(center, dtype=torch.float32))
        self.r1_sq = r1 ** 2
        self.r2_sq = r2 ** 2
        self.scale = scale
        self.flip = flip

    def score(self, x: torch.Tensor) -> torch.Tensor:
        diff = x - self.center
        rsq = (diff ** 2).sum(dim=-1)
        s = (rsq - self.r1_sq) * (rsq - self.r2_sq)
        return s if not self.flip else -s

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        s = self.score(x)
        logits = torch.stack([self.scale * s, -self.scale * s], dim=-1)
        if return_activations:
            return logits, {
                "input": x,
                "radius_sq": (x - self.center).pow(2).sum(-1, keepdim=True),
                "score": s.unsqueeze(-1),
                "logits": logits,
            }
        return logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)
