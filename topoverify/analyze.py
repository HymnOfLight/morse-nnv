"""Run the topological + Morse + topology-guided-attack analysis.

Usage::

    python analyze.py --ckpt-dir checkpoints --out results

Produces:

* ``results/persistence_<model>_<layer>.png`` — per-layer persistence diagrams.
* ``results/landscape_<model>.png`` — 2-D decision landscape.
* ``results/morse_summary.json`` — gradient norms + Morse indices per sample.
* ``results/attack_summary.json`` — minimum eps to flip with PGD vs. our
  topology-guided attack, for each model.
* ``results/saddles.json`` — saddle search between class pairs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from topoverify.attacks.gradient_attacks import (
        minimum_perturbation,
        pgd_attack,
        topology_guided_attack,
    )
    from topoverify.models.small_transformer import SmallTransformer, TransformerConfig
    from topoverify.topology.landscape import plot_decision_landscape
    from topoverify.topology.morse import find_saddle_between, per_sample_diagnostics
    from topoverify.topology.persistence import (
        compute_persistence,
        n_significant_features,
        plot_persistence_diagram,
        total_persistence,
    )
else:
    from .attacks.gradient_attacks import (
        minimum_perturbation,
        pgd_attack,
        topology_guided_attack,
    )
    from .models.small_transformer import SmallTransformer, TransformerConfig
    from .topology.landscape import plot_decision_landscape
    from .topology.morse import find_saddle_between, per_sample_diagnostics
    from .topology.persistence import (
        compute_persistence,
        n_significant_features,
        plot_persistence_diagram,
        total_persistence,
    )


# --------------------------------------------------------------------------- #


def load_model(path: Path) -> SmallTransformer:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = SmallTransformer(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def collect_activations(
    model: SmallTransformer,
    x: torch.Tensor,
    layers: List[str],
) -> Dict[str, np.ndarray]:
    _, acts = model(x, return_activations=True)
    out: Dict[str, np.ndarray] = {}
    for name in layers:
        if name not in acts:
            continue
        a = acts[name].detach().cpu().numpy()
        if a.ndim > 2:
            a = a.reshape(a.shape[0], -1)
        out[name] = a
    return out


# --------------------------------------------------------------------------- #


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--out", default="results")
    parser.add_argument("--n-analyze", type=int, default=20, help="samples for Morse")
    parser.add_argument("--pgd-eps", type=float, default=0.1)
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading checkpoints from {ckpt_dir.resolve()}")
    model_base = load_model(ckpt_dir / "model_base.pt")
    model_adv = load_model(ckpt_dir / "model_adv.pt")
    data = torch.load(ckpt_dir / "data.pt", weights_only=False)
    x_te, y_te = data["x_test"], data["y_test"]
    x_tr, y_tr = data["x_train"], data["y_train"]

    layers = ["embedding", "block0_after_attn", "block0_after_mlp", "pooled"]

    # --------------------------------------------------------------- persistence
    print("\n=== Persistent homology of activations ===")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    persistence_summary: Dict[str, Dict[str, dict]] = {}

    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        acts_pos = collect_activations(model, x_tr[y_tr == 1], layers)
        acts_neg = collect_activations(model, x_tr[y_tr == 0], layers)
        all_acts = collect_activations(model, x_tr, layers)

        per_model: Dict[str, dict] = {}
        for layer in layers:
            if layer not in all_acts:
                continue
            diag_all = compute_persistence(all_acts[layer], max_dim=1)
            diag_pos = compute_persistence(acts_pos[layer], max_dim=1)
            diag_neg = compute_persistence(acts_neg[layer], max_dim=1)

            fig, axes = plt.subplots(1, 3, figsize=(13, 4))
            plot_persistence_diagram(diag_all, ax=axes[0], title=f"{layer}: all classes")
            plot_persistence_diagram(diag_pos, ax=axes[1], title=f"{layer}: class 1")
            plot_persistence_diagram(diag_neg, ax=axes[2], title=f"{layer}: class 0")
            fig.suptitle(f"Persistence — {model_name} model")
            fig.tight_layout()
            fig.savefig(out_dir / f"persistence_{model_name}_{layer}.png", dpi=140)
            plt.close(fig)

            per_model[layer] = {
                "h0_all": n_significant_features(diag_all, dim=0, threshold=1e-3),
                "h1_all": n_significant_features(diag_all, dim=1, threshold=1e-3),
                "h1_total_persistence_all": total_persistence(diag_all, dim=1),
                "h1_class1": n_significant_features(diag_pos, dim=1, threshold=1e-3),
                "h1_class0": n_significant_features(diag_neg, dim=1, threshold=1e-3),
            }
            print(
                f"  {model_name:>4} / {layer:>22}: "
                f"H0={per_model[layer]['h0_all']:3d}  "
                f"H1={per_model[layer]['h1_all']:3d}  "
                f"H1-persistence={per_model[layer]['h1_total_persistence_all']:.3f}"
            )
        persistence_summary[model_name] = per_model

    with open(out_dir / "persistence_summary.json", "w") as fh:
        json.dump(persistence_summary, fh, indent=2)

    # ----------------------------------------------------------------- Morse
    print("\n=== Morse / Hessian diagnostics ===")
    sel_idx = []
    with torch.no_grad():
        ok_base = model_base(x_te).argmax(-1) == y_te
        ok_adv = model_adv(x_te).argmax(-1) == y_te
    both_ok = (ok_base & ok_adv).nonzero(as_tuple=True)[0].tolist()
    sel_idx = both_ok[: args.n_analyze]
    if not sel_idx:
        print("  WARNING: no test samples are correct for both models; using first samples")
        sel_idx = list(range(min(args.n_analyze, x_te.shape[0])))
    xs, ys = x_te[sel_idx], y_te[sel_idx]
    print(f"  Analyzing {len(sel_idx)} samples both models classify correctly")

    diag_base = per_sample_diagnostics(model_base, xs, ys, k=4)
    diag_adv = per_sample_diagnostics(model_adv, xs, ys, k=4)

    morse_summary = {
        "selected_indices": sel_idx,
        "base": diag_base,
        "adv": diag_adv,
        "avg_morse_index_base": float(np.mean([d["morse_index"] for d in diag_base])),
        "avg_morse_index_adv": float(np.mean([d["morse_index"] for d in diag_adv])),
        "avg_grad_norm_base": float(np.mean([d["gradient_norm"] for d in diag_base])),
        "avg_grad_norm_adv": float(np.mean([d["gradient_norm"] for d in diag_adv])),
    }
    print(
        f"  Avg Morse index — base: {morse_summary['avg_morse_index_base']:.2f}  "
        f"adv: {morse_summary['avg_morse_index_adv']:.2f}"
    )
    print(
        f"  Avg grad norm   — base: {morse_summary['avg_grad_norm_base']:.4f}  "
        f"adv: {morse_summary['avg_grad_norm_adv']:.4f}"
    )
    with open(out_dir / "morse_summary.json", "w") as fh:
        json.dump(morse_summary, fh, indent=2)

    # ----------------------------------------------------------------- saddles
    print("\n=== Inter-class saddle search ===")
    saddles: Dict[str, List[dict]] = {"base": [], "adv": []}
    pairs = []
    for i in range(len(sel_idx)):
        for j in range(i + 1, len(sel_idx)):
            if int(ys[i]) != int(ys[j]):
                pairs.append((i, j))
            if len(pairs) >= 5:
                break
        if len(pairs) >= 5:
            break
    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        for (i, j) in pairs:
            saddle = find_saddle_between(
                model, xs[i], xs[j], ys[i : i + 1], n_steps=64, spectrum_k=2
            )
            saddles[model_name].append(
                {
                    "i": int(sel_idx[i]),
                    "j": int(sel_idx[j]),
                    **saddle.to_dict(),
                }
            )
        avg_idx = float(np.mean([s["morse_index"] for s in saddles[model_name]] or [0]))
        avg_gn = float(np.mean([s["grad_norm"] for s in saddles[model_name]] or [0]))
        print(f"  {model_name}: avg saddle Morse-index={avg_idx:.2f}  avg ‖∇L‖={avg_gn:.4f}")
    with open(out_dir / "saddles.json", "w") as fh:
        json.dump(saddles, fh, indent=2)

    # ----------------------------------------------------------------- attacks
    print("\n=== Attack comparison: PGD vs topology-guided ===")
    eps_grid = tuple(args.epsilons)
    attack_summary: Dict[str, Dict[str, dict]] = {}
    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        pgd_min = minimum_perturbation(
            model,
            xs,
            ys,
            attack_fn=lambda m, x, y, eps: pgd_attack(m, x, y, epsilon=eps, n_steps=20, norm="l2"),
            epsilons=eps_grid,
        )
        topo_min = minimum_perturbation(
            model,
            xs,
            ys,
            attack_fn=lambda m, x, y, eps: topology_guided_attack(
                m, x, y, epsilon=eps, n_steps=12, spectrum_k=4, norm="l2"
            ),
            epsilons=eps_grid,
        )
        attack_summary[model_name] = {"pgd": pgd_min, "topology_guided": topo_min}
        print(
            f"  {model_name}: "
            f"PGD mean min-eps={pgd_min['mean_min_eps']:.3f}  "
            f"({pgd_min['n_flipped']}/{pgd_min['n_total']} flipped)   "
            f"|   TOPO mean min-eps={topo_min['mean_min_eps']:.3f}  "
            f"({topo_min['n_flipped']}/{topo_min['n_total']} flipped)"
        )
    with open(out_dir / "attack_summary.json", "w") as fh:
        json.dump(attack_summary, fh, indent=2)

    # ---------------------------------------------------------------- landscapes
    if x_te.shape[1] == 2:
        print("\n=== Saving 2-D decision landscapes ===")
        x_min = float(x_te[:, 0].min().item()) - 0.5
        x_max = float(x_te[:, 0].max().item()) + 0.5
        y_min = float(x_te[:, 1].min().item()) - 0.5
        y_max = float(x_te[:, 1].max().item()) + 0.5
        for model_name, model in [("base", model_base), ("adv", model_adv)]:
            fig, ax = plt.subplots(figsize=(5, 5))
            plot_decision_landscape(
                model,
                points=x_tr.numpy(),
                labels=y_tr.numpy(),
                extent=(x_min, x_max, y_min, y_max),
                ax=ax,
                title=f"Decision landscape — {model_name}",
            )
            fig.tight_layout()
            fig.savefig(out_dir / f"landscape_{model_name}.png", dpi=140)
            plt.close(fig)

    print(f"\nAll outputs written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
