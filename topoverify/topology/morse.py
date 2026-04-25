r"""Morse-theoretic stability analysis.

We treat the loss \(L(x)\) as a Morse function on input space.  Critical
points (\(\nabla L = 0\)) come in flavors indexed by the number of negative
eigenvalues of the Hessian — the *Morse index*.  An index-0 critical point is
a minimum, index ``dim`` is a maximum, and anything in between is a saddle.

Key tools provided here:

* :func:`gradient_norm` — \(\|\nabla_x L\|_2\), useful for locating critical
  points along a path.
* :func:`estimate_hessian_spectrum` — Hutchinson's stochastic Lanczos /
  Rayleigh-quotient estimator of the input Hessian's eigenvalue distribution.
* :func:`morse_index` — counts negative eigenvalues of the Hessian.
* :func:`find_saddle_between` — searches the line segment connecting two
  samples for a high-loss critical point (a 1-D minimum-energy-path proxy
  for the saddle separating two class basins).

All Hessian operations use Hessian-vector products via PyTorch autograd; the
full Hessian is never instantiated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn


LossFn = Callable[[torch.Tensor], torch.Tensor]


# --------------------------------------------------------------------------- #
# Loss helpers                                                                #
# --------------------------------------------------------------------------- #


def make_ce_loss(model: nn.Module, target: torch.Tensor) -> LossFn:
    """Cross-entropy loss as a function of the input only (target fixed)."""
    target = target.detach()

    def _loss(x: torch.Tensor) -> torch.Tensor:
        logits = model(x)
        if logits.dim() == 1:
            logits = logits.unsqueeze(0)
        if target.dim() == 0:
            t = target.unsqueeze(0)
        else:
            t = target
        return torch.nn.functional.cross_entropy(logits, t, reduction="sum")

    return _loss


# --------------------------------------------------------------------------- #
# Gradient                                                                    #
# --------------------------------------------------------------------------- #


def gradient_norm(loss_fn: LossFn, x: torch.Tensor) -> float:
    """\\|∇_x L(x)\\|_2 for a single input ``x``."""
    x = x.detach().clone().requires_grad_(True)
    L = loss_fn(x)
    grad = torch.autograd.grad(L, x, create_graph=False)[0]
    return float(grad.detach().norm().item())


# --------------------------------------------------------------------------- #
# Hessian–vector products                                                     #
# --------------------------------------------------------------------------- #


def hvp(loss_fn: LossFn, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Compute the Hessian–vector product \\(H v\\) at ``x``."""
    x = x.detach().clone().requires_grad_(True)
    L = loss_fn(x)
    grad = torch.autograd.grad(L, x, create_graph=True)[0]
    v_shaped = v.reshape(grad.shape).to(dtype=grad.dtype, device=grad.device)
    Hv = torch.autograd.grad(grad, x, grad_outputs=v_shaped, retain_graph=False)[0]
    return Hv.detach().reshape(x.shape)


# --------------------------------------------------------------------------- #
# Spectrum estimators                                                         #
# --------------------------------------------------------------------------- #


@dataclass
class HessianSpectrum:
    """Approximate Hessian spectral information at a point."""

    eigenvalues: np.ndarray = field(default_factory=lambda: np.array([]))
    eigenvectors: Optional[np.ndarray] = None  # columns are eigenvectors
    trace_estimate: float = 0.0
    n_negative: int = 0
    n_positive: int = 0
    n_zero: int = 0
    morse_index: int = 0

    def to_dict(self) -> dict:
        return {
            "eigenvalues": self.eigenvalues.tolist(),
            "trace_estimate": float(self.trace_estimate),
            "n_negative": int(self.n_negative),
            "n_positive": int(self.n_positive),
            "n_zero": int(self.n_zero),
            "morse_index": int(self.morse_index),
        }


def hutchinson_trace(
    loss_fn: LossFn,
    x: torch.Tensor,
    n_samples: int = 20,
    seed: int = 0,
) -> float:
    """Hutchinson's estimator of \\(\\operatorname{tr}(H)\\)."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    total = 0.0
    for _ in range(n_samples):
        v = torch.randint(0, 2, x.shape, generator=g, device=x.device).float()
        v = v * 2.0 - 1.0  # Rademacher
        Hv = hvp(loss_fn, x, v)
        total += float((v * Hv).sum().item())
    return total / max(n_samples, 1)


def lanczos_eigendecomp(
    loss_fn: LossFn,
    x: torch.Tensor,
    k: int = 8,
    seed: int = 0,
    eps: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate the top-``k`` (by magnitude) Hessian eigenpairs via Lanczos.

    Returns ``(eigenvalues, eigenvectors)`` where ``eigenvectors[:, i]`` is the
    eigenvector for ``eigenvalues[i]``.  Both are sorted in ascending order of
    eigenvalue (so negatives — saddle directions — come first).
    """
    n = int(np.prod(x.shape))
    k = min(k, n)
    g = torch.Generator(device=x.device).manual_seed(seed)

    alphas: List[float] = []
    betas: List[float] = []
    Vs: List[torch.Tensor] = []

    v = torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)
    v = v / (v.norm() + eps)
    Vs.append(v.reshape(-1))

    v_prev = torch.zeros_like(v)
    beta = 0.0

    for _ in range(k):
        Hv = hvp(loss_fn, x, v)
        alpha = float((v * Hv).sum().item())
        alphas.append(alpha)
        w = Hv - alpha * v - beta * v_prev
        # Full reorthogonalization for numerical stability on tiny problems.
        for vi in Vs:
            w_flat = w.reshape(-1)
            w_flat -= float(w_flat @ vi) * vi
            w = w_flat.view_as(w)
        beta = float(w.norm().item())
        if beta < eps:
            break
        betas.append(beta)
        v_prev = v
        v = w / beta
        Vs.append(v.reshape(-1))

    m = len(alphas)
    T = np.diag(alphas)
    for i, b in enumerate(betas[: m - 1]):
        T[i, i + 1] = b
        T[i + 1, i] = b
    eigvals, eigvecs_T = np.linalg.eigh(T)

    V_mat = torch.stack(Vs[:m], dim=1).cpu().numpy()  # (n, m)
    eigvecs = V_mat @ eigvecs_T  # (n, m)
    return eigvals, eigvecs


def estimate_hessian_spectrum(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    k: int = 8,
    n_trace_samples: int = 20,
    zero_tol: float = 1e-4,
    seed: int = 0,
) -> HessianSpectrum:
    """Estimate the input-Hessian spectrum at ``(x, target)``.

    Combines Lanczos (top-``k`` eigenvalues by magnitude) with Hutchinson's
    estimator of the trace.  ``morse_index`` is set to the number of negative
    eigenvalues found in the truncated spectrum.
    """
    model.eval()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if target.dim() == 0:
        target = target.unsqueeze(0)

    loss_fn = make_ce_loss(model, target)

    eigvals, eigvecs = lanczos_eigendecomp(loss_fn, x, k=k, seed=seed)
    trace = hutchinson_trace(loss_fn, x, n_samples=n_trace_samples, seed=seed)

    n_neg = int((eigvals < -zero_tol).sum())
    n_pos = int((eigvals > zero_tol).sum())
    n_zero = int(len(eigvals) - n_neg - n_pos)

    return HessianSpectrum(
        eigenvalues=eigvals,
        eigenvectors=eigvecs,
        trace_estimate=trace,
        n_negative=n_neg,
        n_positive=n_pos,
        n_zero=n_zero,
        morse_index=n_neg,
    )


def morse_index(spectrum: HessianSpectrum) -> int:
    """Number of negative eigenvalues — the Morse index."""
    return spectrum.morse_index


# --------------------------------------------------------------------------- #
# Saddle search                                                               #
# --------------------------------------------------------------------------- #


@dataclass
class SaddlePoint:
    x: torch.Tensor
    t: float
    loss: float
    grad_norm: float
    morse_index: int
    eigenvalues: np.ndarray

    def to_dict(self) -> dict:
        return {
            "t": float(self.t),
            "loss": float(self.loss),
            "grad_norm": float(self.grad_norm),
            "morse_index": int(self.morse_index),
            "eigenvalues": self.eigenvalues.tolist(),
        }


def _min_grad_norm_lbfgs(
    loss_fn: LossFn,
    x_init: torch.Tensor,
    n_iters: int = 30,
    lr: float = 0.05,
    line_search: str = "strong_wolfe",
) -> Tuple[torch.Tensor, float]:
    """L-BFGS on :math:`\\|\\nabla L(x)\\|^2` to converge onto a critical point.

    Following the standard "saddle search" trick, we minimize the *gradient
    norm squared* rather than the loss itself.  Stationary points of the
    loss are the global minima of :math:`g(x) = \\|\\nabla L(x)\\|^2`, so
    L-BFGS naturally drifts onto saddles, minima, or maxima nearby — no
    sign-flipping or eigen-following required.
    """
    x = x_init.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS(
        [x],
        lr=lr,
        max_iter=n_iters,
        line_search_fn=line_search,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure():
        opt.zero_grad()
        L = loss_fn(x)
        grad = torch.autograd.grad(L, x, create_graph=True)[0]
        g2 = (grad ** 2).sum()
        g2.backward()
        return g2

    try:
        opt.step(closure)
    except RuntimeError:
        # L-BFGS can fail on flat regions; just return the initial point.
        pass

    g_norm = gradient_norm(loss_fn, x.detach())
    return x.detach(), g_norm


def find_saddle_between(
    model: nn.Module,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    target_a: torch.Tensor,
    n_steps: int = 20,
    spectrum_k: int = 8,
    refine_iters: int = 30,
    bound_to_segment: bool = False,
) -> SaddlePoint:
    """Find a true critical point near the segment [x_a, x_b].

    The procedure is the standard two-stage minimum-energy-path proxy:

    1. **Coarse linear scan.** Interpolate ``x(t) = (1 - t) x_a + t x_b``
       for ``t ∈ [0, 1]`` and pick the ``t*`` that maximises the loss.  This
       gives a starting point near the inter-class ridge.
    2. **L-BFGS on gradient-norm.** Starting from ``x(t*)`` we minimise
       :math:`\\|\\nabla L(x)\\|^2` with L-BFGS (see :func:`_min_grad_norm_lbfgs`).
       This converges onto an actual critical point — gradient norm becomes
       (nearly) zero — so the Morse index is well-defined.

    The final Hessian spectrum (top-``k`` eigenpairs by Lanczos) tells us the
    Morse index: number of negative eigenvalues.
    n_steps: int = 64,
    refine: bool = True,
    spectrum_k: int = 8,
) -> SaddlePoint:
    """Find an approximate saddle between two samples on the segment [x_a, x_b].

    We sweep ``t ∈ [0, 1]``, evaluate the loss along the segment, and return
    the local maximum of the loss as a saddle candidate.  This is a 1-D
    minimum-energy-path proxy: the candidate's Hessian is then characterized
    so callers can inspect the Morse index.
    """
    model.eval()
    device = next(model.parameters()).device
    x_a = x_a.to(device)
    x_b = x_b.to(device)
    target_a = target_a.to(device)
    if x_a.dim() == 1:
        x_a = x_a.unsqueeze(0)
        x_b = x_b.unsqueeze(0)
    if target_a.dim() == 0:
        target_a = target_a.unsqueeze(0)

    loss_fn = make_ce_loss(model, target_a)

    ts = np.linspace(0.0, 1.0, n_steps)
    losses = np.zeros(n_steps)
    with torch.no_grad():
        for i, t in enumerate(ts):
            x = (1 - t) * x_a + t * x_b
            losses[i] = float(loss_fn(x).item())

    interior = losses[1:-1]
    best_idx = int(np.argmax(interior)) + 1 if interior.size else 0
    t_star = float(ts[best_idx])
    x_init = (1 - t_star) * x_a + t_star * x_b

    if bound_to_segment:
        # If the user wants the saddle to stay on the segment (1-D MEP),
        # do a fine search there instead of free L-BFGS.
        lo = float(ts[max(best_idx - 1, 0)])
        hi = float(ts[min(best_idx + 1, n_steps - 1)])
        fine = np.linspace(lo, hi, 65)
    if interior.size == 0:
        best_idx = 0
    else:
        best_idx = int(np.argmax(interior)) + 1
    t_star = float(ts[best_idx])

    if refine:
        lo = float(ts[max(best_idx - 1, 0)])
        hi = float(ts[min(best_idx + 1, n_steps - 1)])
        fine = np.linspace(lo, hi, 33)
        with torch.no_grad():
            fine_losses = np.array(
                [float(loss_fn((1 - t) * x_a + t * x_b).item()) for t in fine]
            )
        t_star = float(fine[int(np.argmax(fine_losses))])
        x_star = (1 - t_star) * x_a + t_star * x_b
        g_norm = gradient_norm(loss_fn, x_star)
    else:
        x_star, g_norm = _min_grad_norm_lbfgs(loss_fn, x_init, n_iters=refine_iters)

    spec = estimate_hessian_spectrum(
        model, x_star, target_a, k=min(spectrum_k, x_star.numel())
    )
    with torch.no_grad():
        L_star = float(loss_fn(x_star).item())

    # Estimate of the "fractional t" of the saddle along the segment, for
    # diagnostic purposes (only meaningful if it stayed close to the line).
    direction = (x_b - x_a).reshape(-1)
    norm_dir = direction.norm().item()
    if norm_dir > 1e-12:
        t_proj = float(((x_star - x_a).reshape(-1) @ direction).item() / (norm_dir ** 2))
    else:
        t_proj = t_star

    return SaddlePoint(
        x=x_star.detach(),
        t=t_proj,

    x_star = (1 - t_star) * x_a + t_star * x_b
    g_norm = gradient_norm(loss_fn, x_star)
    spec = estimate_hessian_spectrum(
        model, x_star, target_a, k=min(spectrum_k, x_star.numel())
    )
    L_star = float(loss_fn(x_star).item())

    return SaddlePoint(
        x=x_star.detach(),
        t=t_star,
        loss=L_star,
        grad_norm=g_norm,
        morse_index=spec.morse_index,
        eigenvalues=spec.eigenvalues,
    )


# --------------------------------------------------------------------------- #
# Bulk diagnostics                                                            #
# --------------------------------------------------------------------------- #


def per_sample_diagnostics(
    model: nn.Module,
    xs: torch.Tensor,
    ys: torch.Tensor,
    k: int = 8,
) -> List[Dict[str, float]]:
    """Run gradient-norm + Morse-index diagnostics on a batch of samples."""
    out: List[Dict[str, float]] = []
    for i in range(xs.shape[0]):
        x = xs[i : i + 1]
        y = ys[i : i + 1]
        loss_fn = make_ce_loss(model, y)
        g = gradient_norm(loss_fn, x)
        spec = estimate_hessian_spectrum(model, x, y, k=min(k, x.numel()))
        out.append(
            {
                "index": i,
                "gradient_norm": g,
                "morse_index": spec.morse_index,
                "trace_estimate": spec.trace_estimate,
                "min_eig": float(spec.eigenvalues.min()) if spec.eigenvalues.size else 0.0,
                "max_eig": float(spec.eigenvalues.max()) if spec.eigenvalues.size else 0.0,
            }
        )
    return out
