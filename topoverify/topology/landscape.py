"""2-D visualizations of decision boundaries and loss landscapes.

For 2-D inputs we evaluate the model on a dense grid and produce contour
plots.  For higher-dimensional inputs we project onto the plane spanned by
two unit vectors (random by default, or supplied) anchored at a point.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def _evaluate_grid(
    model: nn.Module,
    grid: torch.Tensor,
    mode: str = "prob",
    target_class: int = 1,
) -> np.ndarray:
    logits = model(grid)
    if mode == "prob":
        probs = torch.softmax(logits, dim=-1)
        return probs[:, target_class].cpu().numpy()
    if mode == "logit_margin":
        # signed margin between target_class and the max of the others.
        target = logits[:, target_class]
        others = logits.clone()
        others[:, target_class] = -float("inf")
        return (target - others.max(dim=-1).values).cpu().numpy()
    raise ValueError(f"Unknown mode {mode!r}")


def plot_decision_landscape(
    model: nn.Module,
    points: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    extent: Tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
    resolution: int = 120,
    target_class: int = 1,
    mode: str = "prob",
    title: str = "Decision landscape",
    ax=None,
    overlay_paths: Optional[Sequence[np.ndarray]] = None,
):
    """Contour-plot the model's decision surface on a 2-D input domain.

    ``points`` / ``labels`` (optional) are scatter-plotted on top.  Any
    sequences of 2-D points in ``overlay_paths`` are drawn as polylines
    (useful for showing PGD or topology-guided attack trajectories).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    x_min, x_max, y_min, y_max = extent
    xs = np.linspace(x_min, x_max, resolution)
    ys = np.linspace(y_min, y_max, resolution)
    XX, YY = np.meshgrid(xs, ys)
    grid_np = np.stack([XX.ravel(), YY.ravel()], axis=-1).astype(np.float32)
    grid = torch.from_numpy(grid_np)
    try:
        param_device = next(model.parameters()).device
    except StopIteration:
        # Models with only buffers (e.g. CircleNet) — pick from buffers.
        try:
            param_device = next(model.buffers()).device
        except StopIteration:
            param_device = grid.device
    grid = grid.to(param_device)
    if next(model.parameters()).is_cuda:
        grid = grid.cuda()

    Z = _evaluate_grid(model, grid, mode=mode, target_class=target_class)
    Z = Z.reshape(XX.shape)

    cf = ax.contourf(XX, YY, Z, levels=20, cmap="RdBu", alpha=0.7)
    ax.contour(XX, YY, Z, levels=[0.5 if mode == "prob" else 0.0], colors="k", linewidths=1.0)

    if points is not None:
        pts = np.asarray(points)
        if labels is not None:
            for cls in np.unique(labels):
                mask = labels == cls
                ax.scatter(
                    pts[mask, 0],
                    pts[mask, 1],
                    s=18,
                    edgecolor="k",
                    linewidth=0.4,
                    label=f"class {int(cls)}",
                )
            ax.legend(loc="upper right", fontsize=8)
        else:
            ax.scatter(pts[:, 0], pts[:, 1], s=12, color="k")

    if overlay_paths:
        for path in overlay_paths:
            path = np.asarray(path)
            ax.plot(path[:, 0], path[:, 1], "-", color="lime", linewidth=1.5)
            ax.scatter(path[-1, 0], path[-1, 1], color="lime", edgecolor="k", s=40, zorder=5)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_title(title)
    return ax, cf
