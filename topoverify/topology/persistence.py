"""Persistent homology of layer activations.

We use the Vietoris–Rips complex on a (sub)sample of activation vectors to
compute a persistence diagram.  H0 captures the connected-component structure
(useful as a sanity check) and H1 captures the loops / holes that are the
main object of interest for "topological vulnerability" analysis.

If `gudhi` is installed we use its `RipsComplex` (recommended).  Otherwise we
fall back to a NumPy-only implementation that returns only the H0 part of the
diagram (computed from a Euclidean minimum spanning tree).  This keeps the
project usable on platforms where gudhi wheels are unavailable, at the cost of
not seeing H1 features.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import gudhi as _gudhi  # type: ignore

    _HAS_GUDHI = True
except Exception:  # pragma: no cover - import guard
    _gudhi = None
    _HAS_GUDHI = False


PersistencePoint = Tuple[int, Tuple[float, float]]
"""(homology dimension, (birth, death))"""


# --------------------------------------------------------------------------- #
# Core API                                                                    #
# --------------------------------------------------------------------------- #


def compute_persistence(
    activations: np.ndarray,
    max_dim: int = 1,
    max_edge_length: Optional[float] = None,
    max_points: int = 200,
    seed: int = 0,
) -> List[PersistencePoint]:
    """Compute the persistence diagram of an activation point cloud.

    Parameters
    ----------
    activations:
        Array of shape ``(n_samples, feature_dim)``.
    max_dim:
        Maximum homology dimension to compute.  ``1`` (default) gives H0+H1.
    max_edge_length:
        Maximum filtration value.  If ``None``, uses the median pairwise
        distance times 2 — large enough to see most cycles without exploding
        the simplex tree.
    max_points:
        Subsample the cloud to at most this many points before building the
        complex.  Vietoris–Rips complexes scale poorly with N, and 200 points
        is plenty for the toy datasets used in this project.
    seed:
        RNG seed used for subsampling.

    Returns
    -------
    list of ``(dim, (birth, death))`` tuples.  Infinite death values are
    truncated to ``max_edge_length`` so the diagram is plottable.
    """
    pts = _prepare_points(activations, max_points=max_points, seed=seed)
    if pts.shape[0] < 2:
        return []

    if max_edge_length is None:
        max_edge_length = float(_estimate_max_edge(pts))

    if _HAS_GUDHI:
        return _persistence_gudhi(pts, max_dim=max_dim, max_edge_length=max_edge_length)
    return _persistence_h0_fallback(pts, max_edge_length=max_edge_length)


def plot_persistence_diagram(
    diagram: Sequence[PersistencePoint],
    ax=None,
    title: str = "Persistence diagram",
):
    """Matplotlib scatter plot of a persistence diagram.

    Returns the Matplotlib axis so callers can compose multiple diagrams.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    if not diagram:
        ax.set_title(f"{title}\n(empty)")
        return ax

    by_dim: dict[int, list[Tuple[float, float]]] = {}
    for dim, (b, d) in diagram:
        by_dim.setdefault(dim, []).append((b, d))

    finite_max = 0.0
    for dim, pairs in by_dim.items():
        for b, d in pairs:
            if np.isfinite(d):
                finite_max = max(finite_max, d)
            finite_max = max(finite_max, b)
    finite_max = max(finite_max, 1e-3)

    colors = {0: "tab:blue", 1: "tab:orange", 2: "tab:green"}
    for dim, pairs in sorted(by_dim.items()):
        bs = [p[0] for p in pairs]
        ds = [finite_max * 1.1 if not np.isfinite(p[1]) else p[1] for p in pairs]
        ax.scatter(
            bs,
            ds,
            label=f"H{dim} ({len(pairs)})",
            color=colors.get(dim, "k"),
            alpha=0.7,
            edgecolor="k",
            linewidth=0.5,
        )

    ax.plot(
        [0, finite_max * 1.1],
        [0, finite_max * 1.1],
        color="grey",
        linestyle="--",
        linewidth=0.8,
    )
    ax.set_xlabel("birth")
    ax.set_ylabel("death")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, finite_max * 1.15)
    ax.set_ylim(0, finite_max * 1.15)
    return ax


# --------------------------------------------------------------------------- #
# Aggregate metrics                                                           #
# --------------------------------------------------------------------------- #


def local_persistence(
    model,
    base_point,
    radius: float,
    n_samples: int = 50,
    layer: str = "pooled",
    max_dim: int = 1,
    threshold: float = 0.05,
    seed: int = 0,
):
    """Local persistent homology around a single test input.

    Sample ``n_samples`` perturbations of ``base_point`` uniformly in an
    :math:`\\ell_\\infty` ball of side ``radius``, push them through ``model``
    (with ``return_activations=True``), and compute the Vietoris–Rips
    persistence of the chosen ``layer``'s activation cloud.

    The Rips threshold is set adaptively to the 15th percentile of the
    pairwise distance distribution so the complex actually connects up
    (otherwise the diagram is dominated by noise-level edges).

    Returns
    -------
    dict with keys

    * ``diagram``  — list of ``(dim, (birth, death))`` tuples,
    * ``n_h1_significant`` — count of H1 features with lifetime > ``threshold``,
    * ``max_h1_lifetime`` — longest H1 bar,
    * ``max_edge_length`` — Rips threshold actually used.
    """
    import torch as _torch

    base_point = _torch.as_tensor(base_point)
    if base_point.dim() == 1:
        base_point_b = base_point.unsqueeze(0)
    else:
        base_point_b = base_point
    rng = np.random.default_rng(seed)
    perturb = rng.uniform(-radius, radius, size=(n_samples,) + tuple(base_point_b.shape[1:]))
    perturb = perturb.astype(np.float32)
    perturb_t = _torch.from_numpy(perturb)
    pts = base_point_b.expand(n_samples, *base_point_b.shape[1:]).to(perturb_t.dtype) + perturb_t

    with _torch.no_grad():
        out = model(pts, return_activations=True)
        if isinstance(out, tuple):
            _, acts = out
        else:
            acts = {"pooled": out}
    if layer not in acts:
        # Best-effort fallback: pick the last available activation.
        layer = list(acts.keys())[-1]
    arr = acts[layer].detach().cpu().numpy()
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)

    # Pairwise distances → percentile threshold.
    if arr.shape[0] < 2:
        return {
            "diagram": [],
            "n_h1_significant": 0,
            "max_h1_lifetime": 0.0,
            "max_edge_length": 0.0,
            "layer": layer,
        }
    diffs = arr[:, None, :] - arr[None, :, :]
    dists = np.sqrt((diffs ** 2).sum(-1))
    iu = np.triu_indices_from(dists, k=1)
    d = dists[iu]
    if d.size == 0:
        thresh = 1.0
    else:
        thresh = float(np.percentile(d, 15))
        thresh = max(thresh, 1e-6)
        # Ensure the complex sees long enough edges to close cycles.
        thresh = max(thresh, float(np.percentile(d, 50)) * 1.1)

    diagram = compute_persistence(arr, max_dim=max_dim, max_edge_length=thresh)

    h1_lives = []
    for dim, (b, dth) in diagram:
        if dim != 1:
            continue
        if not np.isfinite(dth):
            continue
        h1_lives.append(max(0.0, dth - b))
    return {
        "diagram": diagram,
        "n_h1_significant": int(sum(1 for L in h1_lives if L > threshold)),
        "max_h1_lifetime": float(max(h1_lives) if h1_lives else 0.0),
        "max_edge_length": float(thresh),
        "layer": layer,
    }


def total_persistence(diagram: Sequence[PersistencePoint], dim: int = 1) -> float:
    """Sum of (death - birth) across features of a given dimension.

    Long-lived H1 features ⇒ stable loops in the activation manifold.
    """
    total = 0.0
    for d, (b, death) in diagram:
        if d != dim:
            continue
        if not np.isfinite(death):
            continue
        total += max(0.0, death - b)
    return total


def n_significant_features(
    diagram: Sequence[PersistencePoint],
    dim: int = 1,
    threshold: float = 0.0,
) -> int:
    """Count features of dimension ``dim`` with persistence above ``threshold``."""
    n = 0
    for d, (b, death) in diagram:
        if d != dim:
            continue
        life = (death if np.isfinite(death) else float("inf")) - b
        if life > threshold:
            n += 1
    return n


# --------------------------------------------------------------------------- #
# Internals                                                                   #
# --------------------------------------------------------------------------- #


def _prepare_points(
    activations: np.ndarray, max_points: int, seed: int
) -> np.ndarray:
    arr = np.asarray(activations, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(arr.shape[0], size=max_points, replace=False)
        arr = arr[idx]
    return arr


def _estimate_max_edge(pts: np.ndarray, sample: int = 200) -> float:
    n = pts.shape[0]
    if n < 2:
        return 1.0
    rng = np.random.default_rng(0)
    if n > sample:
        idx = rng.choice(n, size=sample, replace=False)
        pts = pts[idx]
    diffs = pts[:, None, :] - pts[None, :, :]
    dists = np.sqrt((diffs ** 2).sum(-1))
    iu = np.triu_indices_from(dists, k=1)
    if iu[0].size == 0:
        return 1.0
    return float(np.median(dists[iu]) * 2.0)


def _persistence_gudhi(
    pts: np.ndarray, max_dim: int, max_edge_length: float
) -> List[PersistencePoint]:
    rips = _gudhi.RipsComplex(points=pts, max_edge_length=max_edge_length)
    st = rips.create_simplex_tree(max_dimension=max_dim + 1)
    raw = st.persistence()
    out: List[PersistencePoint] = []
    for dim, (b, d) in raw:
        if dim > max_dim:
            continue
        if not np.isfinite(d):
            d = max_edge_length
        out.append((int(dim), (float(b), float(d))))
    return out


def _persistence_h0_fallback(
    pts: np.ndarray, max_edge_length: float
) -> List[PersistencePoint]:
    """Compute H0 persistence from the Euclidean MST.

    The bars of the H0 diagram are exactly the edge weights of the minimum
    spanning tree (births at 0, deaths at the merge weight), with one
    infinite bar for the surviving component.
    """
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial.distance import squareform, pdist

    n = pts.shape[0]
    if n < 2:
        return []
    dists = squareform(pdist(pts))
    mst = minimum_spanning_tree(dists).toarray()
    edge_weights = sorted(w for w in mst.ravel() if w > 0)
    out: List[PersistencePoint] = []
    for w in edge_weights:
        out.append((0, (0.0, float(min(w, max_edge_length)))))
    out.append((0, (0.0, float(max_edge_length))))  # surviving component
    return out
