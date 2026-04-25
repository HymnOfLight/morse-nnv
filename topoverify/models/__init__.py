from .small_transformer import SmallTransformer, TransformerConfig
from .mlp_toy import CircleNet, MLPConfig, SquaredFeatures, SquaredMLP

__all__ = [
    "SmallTransformer",
    "TransformerConfig",
    "SquaredMLP",
    "MLPConfig",
    "SquaredFeatures",
    "CircleNet",
]
from .small_transformer import SmallTransformer

__all__ = ["SmallTransformer"]
