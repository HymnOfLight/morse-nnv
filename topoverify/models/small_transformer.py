"""A tiny Transformer encoder for binary classification.

The model is intentionally small so that

* persistent homology of activations is tractable, and
* the input-space Hessian can be probed cheaply with Hutchinson estimators.

Two input modes are supported:

* ``input_mode="sequence"`` — each input is a (T, D) sequence (e.g. an
  MNIST image flattened into 28 tokens of 28 dims).  Use ``seq_len=28`` and
  ``token_dim=28`` for that case.
* ``input_mode="point"`` — each input is a 2-D point.  We reshape it to a
  (1, 2) "single token sequence" so the same Transformer block can ingest it
  unchanged.  This is what the toy 2-D experiments use.

The forward pass exposes a dictionary of intermediate activations via
``forward(x, return_activations=True)`` so the topology code can run
persistent homology on each layer without registering hooks externally.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import nn


@dataclass
class TransformerConfig:
    input_mode: str = "point"        # "point" or "sequence"
    seq_len: int = 1                 # number of tokens per input
    token_dim: int = 2               # dimensionality of each token
    hidden_dim: int = 64
    n_heads: int = 2
    n_layers: int = 1
    n_classes: int = 2
    dropout: float = 0.0
    use_positional: bool = True


class _TransformerBlock(nn.Module):
    """A single pre-norm Transformer encoder block with GELU MLP."""

    def __init__(self, hidden_dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        acts: Dict[str, torch.Tensor] = {}
        h = self.norm1(x)
        # Force the math SDPA kernel so double-backward (needed for Hessian
        # analysis) is supported on every PyTorch backend.
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.MATH]):
                attn_out, _ = self.attn(h, h, h, need_weights=False)
        except Exception:
            attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        acts["after_attn"] = x
        h = self.norm2(x)
        mlp_out = self.mlp(h)
        x = x + mlp_out
        acts["after_mlp"] = x
        return x, acts


class SmallTransformer(nn.Module):
    """Tiny Transformer classifier with optional activation introspection."""

    def __init__(self, config: Optional[TransformerConfig] = None, **overrides):
        super().__init__()
        if config is None:
            config = TransformerConfig(**overrides)
        else:
            for k, v in overrides.items():
                setattr(config, k, v)
        self.config = config

        self.token_proj = nn.Linear(config.token_dim, config.hidden_dim)

        if config.use_positional and config.seq_len > 1:
            self.pos_embedding = nn.Parameter(
                torch.zeros(1, config.seq_len, config.hidden_dim)
            )
            nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        else:
            self.pos_embedding = None

        self.blocks = nn.ModuleList(
            [
                _TransformerBlock(
                    hidden_dim=config.hidden_dim,
                    n_heads=config.n_heads,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layers)
            ]
        )

        self.norm = nn.LayerNorm(config.hidden_dim)
        self.head = nn.Linear(config.hidden_dim, config.n_classes)

    # ------------------------------------------------------------------ utils

    def _to_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape raw input into (B, T, D) tokens."""
        if self.config.input_mode == "point":
            if x.dim() == 2:
                # (B, D) -> (B, 1, D)
                return x.unsqueeze(1)
            if x.dim() == 3:
                return x
            raise ValueError(f"Unsupported point input shape {x.shape}")
        # sequence mode
        if x.dim() == 2:
            # (B, T*D) -> (B, T, D)
            B = x.shape[0]
            return x.view(B, self.config.seq_len, self.config.token_dim)
        if x.dim() == 3:
            return x
        if x.dim() == 4:
            # (B, C, H, W) -> (B, H, W*C) sequence of rows
            B, C, H, W = x.shape
            return x.permute(0, 2, 1, 3).reshape(B, H, C * W)
        raise ValueError(f"Unsupported sequence input shape {x.shape}")

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        x: torch.Tensor,
        return_activations: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tokens = self._to_sequence(x)
        h = self.token_proj(tokens)
        if self.pos_embedding is not None:
            h = h + self.pos_embedding[:, : h.shape[1]]

        activations: Dict[str, torch.Tensor] = {"embedding": h}
        for i, block in enumerate(self.blocks):
            h, block_acts = block(h)
            for name, act in block_acts.items():
                activations[f"block{i}_{name}"] = act

        h = self.norm(h)
        # Global average over the sequence dimension is the "feature" vector.
        pooled = h.mean(dim=1)
        activations["pooled"] = pooled

        logits = self.head(pooled)
        activations["logits"] = logits

        if return_activations:
            return logits, activations
        return logits

    # --------------------------------------------------------------- helpers

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).argmax(dim=-1)
