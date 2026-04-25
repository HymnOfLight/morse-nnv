"""Train two tiny Transformers: standard and PGD-adversarially trained.

Saves checkpoints to ``--out`` (default ``checkpoints/``).
"""
from __future__ import annotations

import argparse
import json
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
    from topoverify.data import make_dataset, train_test_split
    from topoverify.models.small_transformer import SmallTransformer, TransformerConfig
else:
    from .attacks.gradient_attacks import pgd_attack
    from .data import make_dataset, train_test_split
    from .models.small_transformer import SmallTransformer, TransformerConfig


# --------------------------------------------------------------------------- #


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
    x_adv = pgd_attack(model, x, y, epsilon=epsilon, n_steps=20)
    with torch.no_grad():
        robust = (model(x_adv).argmax(-1) == y).float().mean().item()
    return float(clean), float(robust)


def train_one(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    adversarial_eps: float = 0.0,
    pgd_steps: int = 7,
    weight_decay: float = 1e-4,
    log_every: int = 25,
) -> nn.Module:
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = x_train.shape[0]
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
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
        if (epoch + 1) % log_every == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch + 1:4d}/{epochs}  loss={total_loss / n:.4f}")
    return model


# --------------------------------------------------------------------------- #


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ring", "moons"], default="ring")
    parser.add_argument("--n-samples", type=int, default=400)
    parser.add_argument("--noise", type=float, default=0.07)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--pgd-eps", type=float, default=0.1)
    parser.add_argument("--pgd-steps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="checkpoints")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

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
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        adversarial_eps=0.0,
    )
    base_clean, base_robust = evaluate(model_base, x_te, y_te, epsilon=args.pgd_eps)
    print(f"Base model: clean={base_clean:.3f}  robust@{args.pgd_eps}={base_robust:.3f}")

    print("\n=== Training adversarially-trained model ===")
    model_adv = SmallTransformer(cfg)
    train_one(
        model_adv,
        x_tr,
        y_tr,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        adversarial_eps=args.pgd_eps,
        pgd_steps=args.pgd_steps,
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
