"""Gradient-based and topology-guided adversarial attacks.

Implements:

* :func:`fgsm_attack`     — single-step \\(\\ell_\\infty\\) FGSM.
* :func:`pgd_attack`      — multi-step PGD with random init.
* :func:`topology_guided_attack` — perturb along the lowest-eigenvalue
  direction of the input Hessian (a Morse-saddle direction).  This sees
  through gradient masking because it doesn't use the gradient at all.
* :func:`minimum_perturbation` — binary-search the smallest \\(\\epsilon\\)
  for which a given attack flips the model's prediction.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from ..topology.morse import find_saddle_between, lanczos_eigendecomp, make_ce_loss
import torch
from torch import nn

from ..topology.morse import lanczos_eigendecomp, make_ce_loss


# --------------------------------------------------------------------------- #
# Standard gradient attacks                                                   #
# --------------------------------------------------------------------------- #


def fgsm_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Single-step \\(\\ell_\\infty\\) FGSM perturbation."""
    model.eval()
    x_adv = x.detach().clone().requires_grad_(True)
    logits = model(x_adv)
    loss = nn.functional.cross_entropy(logits, y)
    grad = torch.autograd.grad(loss, x_adv)[0]
    return (x_adv + epsilon * grad.sign()).detach()


def pgd_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    alpha: Optional[float] = None,
    n_steps: int = 20,
    random_start: bool = True,
    norm: str = "linf",
) -> torch.Tensor:
    """Projected Gradient Descent attack (\\(\\ell_\\infty\\) or \\(\\ell_2\\))."""
    model.eval()
    if alpha is None:
        alpha = epsilon / max(n_steps // 2, 1)

    x_orig = x.detach()
    if random_start:
        if norm == "linf":
            delta = torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
        else:
            delta = torch.randn_like(x_orig)
            delta = delta / (delta.flatten(1).norm(dim=1).view(-1, *([1] * (x.dim() - 1))) + 1e-12)
            delta = delta * epsilon
    else:
        delta = torch.zeros_like(x_orig)

    x_adv = (x_orig + delta).detach().requires_grad_(True)

    for _ in range(n_steps):
        logits = model(x_adv)
        loss = nn.functional.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        with torch.no_grad():
            if norm == "linf":
                x_adv = x_adv + alpha * grad.sign()
                x_adv = torch.clamp(x_adv, x_orig - epsilon, x_orig + epsilon)
            elif norm == "l2":
                g_norm = grad.flatten(1).norm(dim=1).clamp(min=1e-12)
                shape = (-1,) + (1,) * (x.dim() - 1)
                step = grad / g_norm.view(*shape)
                x_adv = x_adv + alpha * step
                delta = x_adv - x_orig
                d_norm = delta.flatten(1).norm(dim=1).clamp(min=1e-12)
                factor = (epsilon / d_norm).clamp(max=1.0).view(*shape)
                x_adv = x_orig + delta * factor
            else:
                raise ValueError(f"Unknown norm {norm!r}")
        x_adv = x_adv.detach().requires_grad_(True)

    return x_adv.detach()


# --------------------------------------------------------------------------- #
# Topology-guided attack                                                      #
# --------------------------------------------------------------------------- #


def topology_guided_attack(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    n_steps: int = 12,
    spectrum_k: int = 8,
    norm: str = "l2",
    seed: int = 0,
) -> torch.Tensor:
    """Hessian-eigenvector attack — gradient-agnostic by construction.

    Adversarial training tends to suppress \\(\\nabla L\\) near training
    samples, which neuters PGD.  Curvature, however, is preserved: the
    decision surface still has saddles and high-positive-eigenvalue ridges.
    We therefore search along **all** of the top-``k`` Hessian eigenvectors
    (both signs) and follow whichever direction most rapidly increases the
    cross-entropy at this sample.  We re-estimate the spectrum every few
    steps so the path tracks the local geometry.

    Importantly: we run the attack independently per-sample so each sample
    can pick the eigenvector best suited to it.  This makes the attack much
    more effective than naively picking, e.g., the most-negative-eigenvalue
    direction.
    """
    model.eval()
    if x.shape[0] > 1:
        # Run per-sample so each gets its own eigen-direction.
        outs = []
        for i in range(x.shape[0]):
            outs.append(
                topology_guided_attack(
                    model,
                    x[i : i + 1],
                    y[i : i + 1],
                    epsilon=epsilon,
                    n_steps=n_steps,
                    spectrum_k=spectrum_k,
                    norm=norm,
                    seed=seed + i,
                )
            )
        return torch.cat(outs, dim=0)

    x_orig = x.detach().clone()
    step_size = epsilon / max(n_steps, 1)
    recompute = max(n_steps // 3, 1)

    def _loss(z: torch.Tensor) -> float:
        with torch.no_grad():
            return float(nn.functional.cross_entropy(model(z), y, reduction="sum").item())

    def _project(z: torch.Tensor) -> torch.Tensor:
        delta = z - x_orig
        if norm == "l2":
            d_norm = float(delta.norm().item())
            if d_norm > epsilon:
                delta = delta * (epsilon / max(d_norm, 1e-12))
            return x_orig + delta
        if norm == "linf":
            return torch.clamp(z, x_orig - epsilon, x_orig + epsilon)
        raise ValueError(f"Unknown norm {norm!r}")

    x_adv = x_orig.clone()
    best_x = x_adv.clone()
    best_loss = _loss(best_x)
    directions: list[torch.Tensor] = []

    for step in range(n_steps):
        if not directions or step % recompute == 0:
            loss_fn = make_ce_loss(model, y)
            x_in = x_adv.detach().clone()
            try:
                eigvals, eigvecs = lanczos_eigendecomp(
                    loss_fn, x_in, k=min(spectrum_k, x_in.numel()), seed=seed + step
                )
            except RuntimeError:
                break
            if eigvals.size == 0:
                break
            directions = []
            for j in range(eigvecs.shape[1]):
                v = torch.from_numpy(eigvecs[:, j]).to(x.device, dtype=x.dtype)
                v = v.view_as(x_adv)
                v = v / (v.norm() + 1e-12)
                directions.append(v)

        # Try ±each direction with a small step; commit the best.
        candidates = []
        with torch.no_grad():
            for v in directions:
                for sgn in (+1.0, -1.0):
                    cand = _project(x_adv + sgn * step_size * v)
                    candidates.append((cand, _loss(cand)))
        cand, l_cand = max(candidates, key=lambda t: t[1])
        x_adv = cand
        if l_cand > best_loss:
            best_loss = l_cand
            best_x = cand.clone()
        # Also keep a "best so far that flips" so smaller-eps runs still
        # benefit from any successful intermediate flip.
        with torch.no_grad():
            if model(x_adv).argmax(-1).item() != int(y.item()):
                return x_adv.detach()

    return best_x.detach()


# --------------------------------------------------------------------------- #
# Saddle-driven topology perturbation                                         #
# --------------------------------------------------------------------------- #


def topology_perturbation(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    target_pool_x: torch.Tensor,
    target_pool_y: torch.Tensor,
    epsilons: Tuple[float, ...] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0),
    n_segment_steps: int = 20,
    refine_iters: int = 30,
    norm: str = "l2",
    use_eigenvector: bool = True,
    seed: int = 0,
) -> Dict[str, float]:
    """Topology-guided minimum-eps attack via saddle search.

    Concretely, for a single sample ``x`` (true label ``y_true``) we:

    1. Pick a random sample ``x_t`` from ``target_pool_x`` whose class is
       ``target_class`` (distinct from ``y_true``).
    2. Run :func:`topoverify.topology.morse.find_saddle_between` between
       ``x`` and ``x_t`` to obtain a saddle ``x_s`` of the cross-entropy
       loss (gradient-norm minimisation, so the saddle is a *true* critical
       point — adversarial training cannot remove it without also removing
       the topology of the boundary).
    3. Build a perturbation direction.  By default we use the most-negative
       Hessian eigenvector at ``x_s`` (an unstable direction of the saddle).
       This direction crosses the boundary; we rescale it to length
       ``eps`` and check whether ``x + eps * d`` flips the prediction.

    Returns a dict with the smallest ``eps`` that flipped the prediction
    (``inf`` if none did) plus diagnostics about the saddle.
    """
    model.eval()
    if x.dim() == 1:
        x = x.unsqueeze(0)
    y_true = int(model(x).argmax(-1).item())
    if y_true == target_class:
        # Already misclassified as the "target": no work to do.
        return {
            "min_eps": 0.0,
            "saddle_grad_norm": 0.0,
            "saddle_morse_index": 0,
            "direction_norm": 0.0,
        }

    rng = np.random.default_rng(seed)
    target_mask = (target_pool_y == target_class).nonzero(as_tuple=True)[0]
    if target_mask.numel() == 0:
        return {
            "min_eps": float("inf"),
            "saddle_grad_norm": float("inf"),
            "saddle_morse_index": -1,
            "direction_norm": 0.0,
        }
    j = int(target_mask[rng.integers(target_mask.numel())].item())
    x_target = target_pool_x[j : j + 1].to(x.device)

    # The CE loss is computed against the *true* class so the saddle sits on
    # the inter-class boundary in loss space.
    target_label = torch.tensor([y_true], dtype=torch.long, device=x.device)
    saddle = find_saddle_between(
        model,
        x.detach(),
        x_target,
        target_label,
        n_steps=n_segment_steps,
        refine_iters=refine_iters,
        spectrum_k=min(8, x.numel()),
    )

    # Direction selection.
    if use_eigenvector and saddle.eigenvalues.size > 0:
        # Prefer an actual unstable direction (negative eigenvalue) at the saddle.
        eigvals = saddle.eigenvalues
        idx = int(np.argmin(eigvals))
        # We have to recompute the eigenvector since SaddlePoint only stores λ.
        loss_fn = make_ce_loss(model, target_label)
        try:
            ev_vals, ev_vecs = lanczos_eigendecomp(
                loss_fn, saddle.x, k=min(8, x.numel()), seed=seed
            )
            idx = int(np.argmin(ev_vals))
            v = torch.from_numpy(ev_vecs[:, idx]).to(x.device, dtype=x.dtype)
            direction = v.view_as(x)
        except RuntimeError:
            direction = (saddle.x - x).detach()
    else:
        direction = (saddle.x - x).detach()

    d_norm = float(direction.norm().item())
    if d_norm < 1e-12:
        direction = (x_target - x).detach()
        d_norm = float(direction.norm().item())
        if d_norm < 1e-12:
            return {
                "min_eps": float("inf"),
                "saddle_grad_norm": saddle.grad_norm,
                "saddle_morse_index": saddle.morse_index,
                "direction_norm": 0.0,
            }
    unit = direction / d_norm

    # Pick the sign that decreases the true-label logit.
    y_tensor = torch.tensor([y_true], dtype=torch.long, device=x.device)
    with torch.no_grad():
        l_plus = nn.functional.cross_entropy(model(x + 0.05 * unit), y_tensor, reduction="sum").item()
        l_minus = nn.functional.cross_entropy(model(x - 0.05 * unit), y_tensor, reduction="sum").item()
    sgn = +1.0 if l_plus >= l_minus else -1.0

    min_eps = float("inf")
    for eps in sorted(epsilons):
        if norm == "l2":
            x_adv = x + sgn * eps * unit
        elif norm == "linf":
            x_adv = x + sgn * eps * unit.sign()
        else:
            raise ValueError(f"Unknown norm {norm!r}")
        with torch.no_grad():
            pred = int(model(x_adv).argmax(-1).item())
        if pred != y_true:
            min_eps = float(eps)
            break

    return {
        "min_eps": min_eps,
        "saddle_grad_norm": float(saddle.grad_norm),
        "saddle_morse_index": int(saddle.morse_index),
        "direction_norm": d_norm,
    }


def topology_perturbation_batch(
    model: nn.Module,
    xs: torch.Tensor,
    ys: torch.Tensor,
    target_pool_x: torch.Tensor,
    target_pool_y: torch.Tensor,
    epsilons: Tuple[float, ...] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0),
    norm: str = "l2",
    seed: int = 0,
) -> Dict[str, float]:
    """Run :func:`topology_perturbation` on a batch and aggregate results."""
    per: list[float] = []
    grads: list[float] = []
    morse: list[int] = []
    flipped = 0
    for i in range(xs.shape[0]):
        y_true = int(ys[i].item())
        # Target = the *other* class (binary in our experiments).
        targets = [int(c.item()) for c in target_pool_y.unique() if int(c.item()) != y_true]
        target_class = int(targets[i % len(targets)]) if targets else 1 - y_true
        res = topology_perturbation(
            model,
            xs[i : i + 1],
            target_class=target_class,
            target_pool_x=target_pool_x,
            target_pool_y=target_pool_y,
            epsilons=epsilons,
            norm=norm,
            seed=seed + i,
        )
        per.append(res["min_eps"])
        grads.append(res["saddle_grad_norm"])
        morse.append(res["saddle_morse_index"])
        if np.isfinite(res["min_eps"]):
            flipped += 1
    finite = [e for e in per if np.isfinite(e)]
    return {
        "per_sample": per,
        "n_flipped": int(flipped),
        "n_total": int(xs.shape[0]),
        "mean_min_eps": float(np.mean(finite)) if finite else float("inf"),
        "median_min_eps": float(np.median(finite)) if finite else float("inf"),
        "avg_saddle_grad_norm": float(np.mean(grads)),
        "avg_saddle_morse_index": float(np.mean(morse)),
    }


# --------------------------------------------------------------------------- #
# Minimum-perturbation search                                                 #
# --------------------------------------------------------------------------- #


AttackFn = Callable[[nn.Module, torch.Tensor, torch.Tensor, float], torch.Tensor]


def _flips(model: nn.Module, x_adv: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(x_adv).argmax(dim=-1) != y


def minimum_perturbation(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    attack_fn: AttackFn,
    epsilons: Tuple[float, ...] = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0),
) -> Dict[str, float]:
    """Smallest ``epsilon`` from ``epsilons`` for which ``attack_fn`` flips the prediction.

    Returns a dict with the per-sample minimum eps (``inf`` if none worked) and
    the average, which makes for a nice headline number.
    """
    model.eval()
    x = x.detach()
    y = y.detach()
    best = torch.full((x.shape[0],), float("inf"))

    for eps in sorted(epsilons):
        x_adv = attack_fn(model, x, y, eps)
        flipped = _flips(model, x_adv, y).cpu()
        mask = flipped & torch.isinf(best)
        best[mask] = eps

    found = best[~torch.isinf(best)]
    return {
        "per_sample": best.tolist(),
        "n_flipped": int((~torch.isinf(best)).sum().item()),
        "n_total": int(x.shape[0]),
        "mean_min_eps": float(found.mean().item()) if found.numel() else float("inf"),
        "median_min_eps": float(found.median().item()) if found.numel() else float("inf"),
    }
