"""Train the *two-circles* proof-of-concept models.

Two checkpoints are produced:

* ``model_circle.pt`` — a closed-form :class:`CircleNet` (no training; saved
  for reproducibility and pipeline uniformity).  This model has provably zero
  gradient on the decision boundary.
* ``model_squared.pt`` — a tiny :class:`SquaredMLP` actually trained by
  gradient descent on the dataset.  It learns the same circular boundary up
  to numerical noise and is the natural object for the persistent-homology
  experiments (its hidden activations form a non-trivial manifold).

Both checkpoints embed the model config so :mod:`analyze` can rebuild them
without any extra metadata.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from topoverify.data.two_circles import boundary_points, two_circles_dataset
    from topoverify.data.synthetic import train_test_split
    from topoverify.models.mlp_toy import CircleNet, MLPConfig, SquaredMLP
else:
    from .data.two_circles import boundary_points, two_circles_dataset
    from .data.synthetic import train_test_split
    from .models.mlp_toy import CircleNet, MLPConfig, SquaredMLP


def gradient_norms_on_boundary(
    model: nn.Module, pts: np.ndarray
) -> np.ndarray:
    """Return ‖∇_x L(x; \\hat y(x))‖_2 for each boundary point.

    We label each boundary point with the *model's* prediction so the loss is
    well-defined; if the prediction wobbles between the two classes on the
    boundary that's perfectly fine — the loss is still small and the gradient
    norm is what we want to measure.
    """
    pts_t = torch.from_numpy(pts).float()
    grads = []
    for i in range(pts_t.shape[0]):
        x = pts_t[i : i + 1].clone().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x)
            y = logits.argmax(-1).detach()
            loss = nn.functional.cross_entropy(logits, y)
            g = torch.autograd.grad(loss, x)[0]
        grads.append(float(g.norm().item()))
    return np.array(grads)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=400)
    parser.add_argument("--r1", type=float, default=0.5)
    parser.add_argument("--r2", type=float, default=1.0)
    parser.add_argument("--delta", type=float, default=0.15)
    parser.add_argument("--noise", type=float, default=0.02)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, nargs="+", default=[16, 16])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="checkpoints_toy")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Building two-circles dataset: n={args.n_samples} "
        f"r1={args.r1} r2={args.r2} delta={args.delta} noise={args.noise}"
    )
    X, y = two_circles_dataset(
        n_samples=args.n_samples,
        r1=args.r1,
        r2=args.r2,
        delta=args.delta,
        noise=args.noise,
        seed=args.seed,
    )
    x_tr, y_tr, x_te, y_te = train_test_split(X, y, test_frac=0.25, seed=args.seed)

    # ---- closed-form CircleNet (theorem witness) -----------------------
    circle = CircleNet(r1=args.r1, r2=args.r2)
    with torch.no_grad():
        acc_circle = float((circle(x_te).argmax(-1) == y_te).float().mean())
    print(f"\nCircleNet closed-form accuracy on the held-out set: {acc_circle:.3f}")

    bpts = boundary_points(r1=args.r1, r2=args.r2, n_per_circle=200)
    g_circle = gradient_norms_on_boundary(circle, bpts)
    print(
        f"  CircleNet ‖∇L‖ on the ideal boundary: "
        f"mean={g_circle.mean():.3e}  max={g_circle.max():.3e}"
    )

    # ---- trained SquaredMLP -------------------------------------------
    cfg = MLPConfig(
        in_dim=2,
        hidden_dims=tuple(args.hidden),
        n_classes=2,
        use_squared_features=True,
        activation="tanh",
    )
    model = SquaredMLP(cfg)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n = x_tr.shape[0]
    print("\nTraining SquaredMLP...")
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb, yb = x_tr[idx], y_tr[idx]
            optim.zero_grad()
            logits = model(xb)
            loss = nn.functional.cross_entropy(logits, yb)
            loss.backward()
            optim.step()
            total += float(loss.item()) * xb.shape[0]
        if (epoch + 1) % 50 == 0 or epoch == args.epochs - 1:
            with torch.no_grad():
                acc = float((model(x_te).argmax(-1) == y_te).float().mean())
            print(
                f"  epoch {epoch + 1:4d}/{args.epochs}  loss={total / n:.4f}  "
                f"test_acc={acc:.3f}"
            )

    with torch.no_grad():
        acc_mlp = float((model(x_te).argmax(-1) == y_te).float().mean())
    g_mlp = gradient_norms_on_boundary(model, bpts)
    print(
        f"\nSquaredMLP test accuracy: {acc_mlp:.3f}    "
        f"‖∇L‖ on ideal boundary: mean={g_mlp.mean():.3e}  max={g_mlp.max():.3e}"
    )

    torch.save(
        {
            "kind": "circle_net",
            "config": {"r1": args.r1, "r2": args.r2, "scale": 8.0, "flip": False},
        },
        out_dir / "model_circle.pt",
    )
    torch.save(
        {
            "kind": "squared_mlp",
            "state_dict": model.state_dict(),
            "config": cfg.__dict__,
        },
        out_dir / "model_squared.pt",
    )
    torch.save(
        {"x_train": x_tr, "y_train": y_tr, "x_test": x_te, "y_test": y_te},
        out_dir / "data.pt",
    )

    summary = {
        "dataset": "two_circles",
        "n_samples": args.n_samples,
        "r1": args.r1,
        "r2": args.r2,
        "delta": args.delta,
        "circle_net": {
            "test_acc": acc_circle,
            "boundary_grad_norm_mean": float(g_circle.mean()),
            "boundary_grad_norm_max": float(g_circle.max()),
        },
        "squared_mlp": {
            "test_acc": acc_mlp,
            "boundary_grad_norm_mean": float(g_mlp.mean()),
            "boundary_grad_norm_max": float(g_mlp.max()),
        },
    }
    with open(out_dir / "train_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nSaved toy checkpoints + data + summary to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
