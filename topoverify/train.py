"""Train two tiny Transformers — standard and PGD-adversarially-trained.

Two datasets are supported:

* ``--dataset {ring,moons}`` — the original 2-D synthetic experiments.
* ``--dataset mnist``        — small binary MNIST (digits 3 vs 8 by default).

The adversarial training loop uses PGD with the canonical settings
``ε = 0.1``, step size ``α = 0.02``, ``7`` steps, with random :math:`\\ell_\\infty`
initialisation.  After training we explicitly **verify** that the average
input-gradient norm of the cross-entropy loss on correctly-classified test
samples is significantly smaller for the adversarially-trained model than for
the base model — that's the "gradient masking" signature we want to be able
to detect topologically later.

Checkpoints are saved as ``model_base.pt`` and ``model_adv.pt`` in
``--out`` (default ``checkpoints/``).
"""Train two tiny Transformers: standard and PGD-adversarially trained.

Saves checkpoints to ``--out`` (default ``checkpoints/``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn

import os
from pathlib import Path
from typing import Tuple

import torch
from torch import nn

# Allow `python train.py` from the project root or `python -m topoverify.train`.
if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from topoverify.attacks.gradient_attacks import pgd_attack
    from topoverify.data.mnist import load_mnist_binary
    from topoverify.data.synthetic import make_dataset, train_test_split
    from topoverify.models.small_transformer import SmallTransformer, TransformerConfig
else:
    from .attacks.gradient_attacks import pgd_attack
    from .data.mnist import load_mnist_binary
    from .data.synthetic import make_dataset, train_test_split
    from topoverify.data import make_dataset, train_test_split
    from topoverify.models.small_transformer import SmallTransformer, TransformerConfig
else:
    from .attacks.gradient_attacks import pgd_attack
    from .data import make_dataset, train_test_split
    from .models.small_transformer import SmallTransformer, TransformerConfig


# --------------------------------------------------------------------------- #
# Diagnostics                                                                 #
# --------------------------------------------------------------------------- #


def evaluate(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, epsilon: float = 0.0,
    pgd_norm: str = "linf",


def evaluate(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float = 0.0,
) -> Tuple[float, float]:
    """Return (clean_acc, robust_acc_under_pgd_eps)."""
    model.eval()
    with torch.no_grad():
        clean = (model(x).argmax(-1) == y).float().mean().item()
    if epsilon <= 0:
        return float(clean), float(clean)
    x_adv = pgd_attack(model, x, y, epsilon=epsilon, n_steps=20, norm=pgd_norm)
    x_adv = pgd_attack(model, x, y, epsilon=epsilon, n_steps=20)
    with torch.no_grad():
        robust = (model(x_adv).argmax(-1) == y).float().mean().item()
    return float(clean), float(robust)


def average_input_grad_norm(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, only_correct: bool = True
) -> float:
    """Average ‖∇_x CE(x, y)‖_2, optionally restricted to correctly-classified inputs."""
    model.eval()
    with torch.no_grad():
        preds = model(x).argmax(-1)
    mask = (preds == y) if only_correct else torch.ones_like(y, dtype=torch.bool)
    if mask.sum().item() == 0:
        return float("nan")
    xs = x[mask]
    ys = y[mask]
    norms = []
    for i in range(xs.shape[0]):
        xi = xs[i : i + 1].clone().detach().requires_grad_(True)
        loss = nn.functional.cross_entropy(model(xi), ys[i : i + 1])
        g = torch.autograd.grad(loss, xi)[0]
        norms.append(float(g.norm().item()))
    return float(np.mean(norms))


# --------------------------------------------------------------------------- #
# Training                                                                    #
# --------------------------------------------------------------------------- #


def train_one(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    adversarial_eps: float = 0.0,
    pgd_steps: int = 7,
    pgd_step_size: float = 0.02,
    pgd_norm: str = "linf",
    weight_decay: float = 1e-4,
    log_every: int = 10,
    early_stopping_patience: int = 0,
    eval_eps: float = 0.0,
    warmup_clean_epochs: int = 0,
    warmup_eps_epochs: int = 0,
) -> nn.Module:
    """Train ``model`` (standard or PGD-adversarial) with optional early stopping.

    For adversarial training we support two warmup schemes that make small
    Transformers actually converge to a useful solution:

    * ``warmup_clean_epochs`` — first do this many epochs of standard
      cross-entropy training (no PGD).  Helps the model reach a sensible
      classifier before being attacked.
    * ``warmup_eps_epochs`` — over this many epochs, linearly ramp the
      adversarial budget from 0 to ``adversarial_eps``.  Gradually exposing
      the model to perturbations is essential when ``adversarial_eps`` is
      large relative to the model's capacity.

    Early stopping monitors *robust* accuracy on the validation set when
    ``adversarial_eps > 0`` and ``eval_eps > 0``.  Otherwise it monitors
    clean accuracy.  Patience of ``0`` disables early stopping.
    """
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = x_train.shape[0]

    best_metric = -float("inf")
    best_state = None
    epochs_since_improve = 0

    weight_decay: float = 1e-4,
    log_every: int = 25,
) -> nn.Module:
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = x_train.shape[0]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0

        # Compute the *effective* adversarial epsilon for this epoch.
        if adversarial_eps <= 0 or epoch < warmup_clean_epochs:
            eff_eps = 0.0
        elif epoch < warmup_clean_epochs + warmup_eps_epochs and warmup_eps_epochs > 0:
            ramp = (epoch - warmup_clean_epochs + 1) / float(warmup_eps_epochs)
            eff_eps = adversarial_eps * min(1.0, max(ramp, 0.0))
        else:
            eff_eps = adversarial_eps

        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            if eff_eps > 0:
                model.eval()
                xb = pgd_attack(
                    model,
                    xb,
                    yb,
                    epsilon=eff_eps,
                    n_steps=pgd_steps,
                    alpha=pgd_step_size,
                    norm=pgd_norm,
                )
                model.train()
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = x_train[idx], y_train[idx]
            if adversarial_eps > 0:
                model.eval()
                xb_adv = pgd_attack(
                    model, xb, yb, epsilon=adversarial_eps, n_steps=pgd_steps
                )
                model.train()
                xb = xb_adv
            optim.zero_grad()
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            loss.backward()
            optim.step()
            total_loss += float(loss.item()) * xb.shape[0]

        clean, robust = evaluate(model, x_val, y_val, epsilon=eval_eps, pgd_norm=pgd_norm)
        metric = robust if (adversarial_eps > 0 and eval_eps > 0) else clean

        if (epoch + 1) % log_every == 0 or epoch == epochs - 1:
            tag = "adv" if adversarial_eps > 0 else "base"
            print(
                f"  [{tag}] epoch {epoch + 1:4d}/{epochs}  "
                f"eps={eff_eps:.3f}  loss={total_loss / n:.4f}  "
                f"val_clean={clean:.3f}  val_robust@{eval_eps}={robust:.3f}"
            )

        # Only count early-stopping improvements once warmup is over so the
        # patience clock doesn't run out before adversarial training kicks in.
        if early_stopping_patience > 0 and epoch >= warmup_clean_epochs + warmup_eps_epochs:
            if metric > best_metric + 1e-4:
                best_metric = metric
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1
                if epochs_since_improve >= early_stopping_patience:
                    print(f"  Early stopping at epoch {epoch + 1} (no improvement for {early_stopping_patience} epochs)")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
        if (epoch + 1) % log_every == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch + 1:4d}/{epochs}  loss={total_loss / n:.4f}")
    return model


# --------------------------------------------------------------------------- #
# Dataset / model wiring                                                      #
# --------------------------------------------------------------------------- #


def _build_dataset(args) -> Tuple[torch.Tensor, ...]:
    if args.dataset == "mnist":
        digits = tuple(args.mnist_digits)
        x_tr, y_tr, x_te, y_te = load_mnist_binary(
            digits=digits,
            n_train=args.n_train,
            n_test=args.n_test,
            seed=args.seed,
        )
        # Carve a validation split out of the training set.
        n_val = max(int(0.1 * len(x_tr)), 32)
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(x_tr))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]
        return x_tr[tr_idx], y_tr[tr_idx], x_tr[val_idx], y_tr[val_idx], x_te, y_te
    X, y = make_dataset(args.dataset, n_samples=args.n_samples, noise=args.noise, seed=args.seed)
    x_tr, y_tr, x_te, y_te = train_test_split(X, y, test_frac=0.25, seed=args.seed)
    n_val = max(int(0.1 * len(x_tr)), 16)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(x_tr))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]
    return x_tr[tr_idx], y_tr[tr_idx], x_tr[val_idx], y_tr[val_idx], x_te, y_te


def _build_config(args) -> TransformerConfig:
    if args.dataset == "mnist":
        return TransformerConfig(
            input_mode="sequence",
            seq_len=28,
            token_dim=28,
            hidden_dim=args.hidden_dim,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            n_classes=2,
            use_positional=True,
        )
    return TransformerConfig(
        input_mode="point",
        seq_len=1,
        token_dim=2,
        hidden_dim=args.hidden_dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        n_classes=2,
        use_positional=False,
    )


# --------------------------------------------------------------------------- #


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ring", "moons", "mnist"], default="ring")
    parser.add_argument("--n-samples", type=int, default=400)
    parser.add_argument("--noise", type=float, default=0.07)
    parser.add_argument("--mnist-digits", type=int, nargs=2, default=[3, 8])
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--dataset", choices=["ring", "moons"], default="ring")
    parser.add_argument("--n-samples", type=int, default=400)
    parser.add_argument("--noise", type=float, default=0.07)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pgd-eps", type=float, default=0.1)
    parser.add_argument("--pgd-steps", type=int, default=7)
    parser.add_argument("--pgd-step-size", type=float, default=0.02)
    parser.add_argument("--pgd-norm", choices=["linf", "l2"], default="linf")
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--warmup-clean-epochs", type=int, default=5)
    parser.add_argument("--warmup-eps-epochs", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="checkpoints")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building dataset: {args.dataset}")
    x_tr, y_tr, x_val, y_val, x_te, y_te = _build_dataset(args)
    print(
        f"  train={len(x_tr)}  val={len(x_val)}  test={len(x_te)}  "
        f"input shape={tuple(x_tr.shape[1:])}"
    )

    cfg = _build_config(args)
    print(
        f"  Transformer: hidden_dim={cfg.hidden_dim}  n_heads={cfg.n_heads}  "
        f"n_layers={cfg.n_layers}  input_mode={cfg.input_mode}"
    print(f"Building dataset: {args.dataset} (n={args.n_samples}, noise={args.noise})")
    X, y = make_dataset(args.dataset, n_samples=args.n_samples, noise=args.noise, seed=args.seed)
    x_tr, y_tr, x_te, y_te = train_test_split(X, y, test_frac=0.25, seed=args.seed)

    cfg = TransformerConfig(
        input_mode="point",
        seq_len=1,
        token_dim=2,
        hidden_dim=64,
        n_heads=2,
        n_layers=1,
        n_classes=2,
        use_positional=False,
    )

    print("\n=== Training base model ===")
    model_base = SmallTransformer(cfg)
    train_one(
        model_base,
        x_tr,
        y_tr,
        x_val,
        y_val,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        adversarial_eps=0.0,
        pgd_norm=args.pgd_norm,
        early_stopping_patience=args.early_stop_patience,
        eval_eps=args.pgd_eps,
    )
    base_clean, base_robust = evaluate(
        model_base, x_te, y_te, epsilon=args.pgd_eps, pgd_norm=args.pgd_norm
    )
    base_grad = average_input_grad_norm(model_base, x_te, y_te)
    print(
        f"Base model: clean={base_clean:.3f}  robust@{args.pgd_eps}={base_robust:.3f}  "
        f"avg ‖∇L‖={base_grad:.4e}"
    )
    )
    base_clean, base_robust = evaluate(model_base, x_te, y_te, epsilon=args.pgd_eps)
    print(f"Base model: clean={base_clean:.3f}  robust@{args.pgd_eps}={base_robust:.3f}")

    print("\n=== Training adversarially-trained model ===")
    model_adv = SmallTransformer(cfg)
    train_one(
        model_adv,
        x_tr,
        y_tr,
        x_val,
        y_val,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        adversarial_eps=args.pgd_eps,
        pgd_steps=args.pgd_steps,
        pgd_step_size=args.pgd_step_size,
        pgd_norm=args.pgd_norm,
        early_stopping_patience=args.early_stop_patience,
        eval_eps=args.pgd_eps,
        warmup_clean_epochs=args.warmup_clean_epochs,
        warmup_eps_epochs=args.warmup_eps_epochs,
    )
    adv_clean, adv_robust = evaluate(
        model_adv, x_te, y_te, epsilon=args.pgd_eps, pgd_norm=args.pgd_norm
    )
    adv_grad = average_input_grad_norm(model_adv, x_te, y_te)
    print(
        f"Adv model:  clean={adv_clean:.3f}  robust@{args.pgd_eps}={adv_robust:.3f}  "
        f"avg ‖∇L‖={adv_grad:.4e}"
    )

    grad_ratio = adv_grad / max(base_grad, 1e-12)
    print(
        f"\nGradient-norm ratio adv/base = {grad_ratio:.3f}  "
        f"(target: significantly < 1; ideally adv ≲ 5e-3)"
    )
    )
    adv_clean, adv_robust = evaluate(model_adv, x_te, y_te, epsilon=args.pgd_eps)
    print(f"Adv model:  clean={adv_clean:.3f}  robust@{args.pgd_eps}={adv_robust:.3f}")

    torch.save(
        {"state_dict": model_base.state_dict(), "config": cfg.__dict__},
        out_dir / "model_base.pt",
    )
    torch.save(
        {"state_dict": model_adv.state_dict(), "config": cfg.__dict__},
        out_dir / "model_adv.pt",
    )
    summary: Dict[str, object] = {
        "dataset": args.dataset,
        "n_train": int(len(x_tr)),
        "n_test": int(len(x_te)),
        "pgd_eps": args.pgd_eps,
        "pgd_step_size": args.pgd_step_size,
        "pgd_steps": args.pgd_steps,
        "pgd_norm": args.pgd_norm,
        "base": {
            "clean_acc": base_clean,
            "robust_acc": base_robust,
            "avg_input_grad_norm": base_grad,
        },
        "adv": {
            "clean_acc": adv_clean,
            "robust_acc": adv_robust,
            "avg_input_grad_norm": adv_grad,
        },
        "grad_norm_ratio_adv_over_base": grad_ratio,
    }
    with open(out_dir / "train_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    torch.save(
        {"x_train": x_tr, "y_train": y_tr, "x_val": x_val, "y_val": y_val, "x_test": x_te, "y_test": y_te},
        out_dir / "data.pt",
    )

    summary = {
        "dataset": args.dataset,
        "n_samples": args.n_samples,
        "noise": args.noise,
        "pgd_eps": args.pgd_eps,
        "base": {"clean_acc": base_clean, "robust_acc": base_robust},
        "adv": {"clean_acc": adv_clean, "robust_acc": adv_robust},
    }
    with open(out_dir / "train_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # Persist the held-out test split so analyze.py uses identical data.
    torch.save({"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te}, out_dir / "data.pt")

    print(f"\nSaved checkpoints + data + summary to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
