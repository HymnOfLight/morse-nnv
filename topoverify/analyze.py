"""Run the full topological + Morse + topology-guided-attack analysis.

Two modes:

* ``--toy`` — analyze the two-circles checkpoints produced by
  ``train_toy.py``.  This mode is the *theorem-reproduction* experiment:
  we expect to see at least two H1 generators in the activation persistence
  diagrams and near-zero gradient norm on the decision boundary.
* default — analyze the standard (synthetic 2-D or MNIST) checkpoints
  produced by ``train.py``.  Compares the gradient norms, Morse indices and
  attack curves of the base vs. adversarially trained model.

Usage::

    python analyze.py --ckpt-dir checkpoints       --out results
    python analyze.py --toy --ckpt-dir checkpoints_toy --out results_toy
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
from pathlib import Path
from typing import Dict, List, Tuple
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
        topology_perturbation_batch,
    )
    from topoverify.data.two_circles import boundary_points
    from topoverify.models.mlp_toy import CircleNet, MLPConfig, SquaredMLP
    from topoverify.models.small_transformer import SmallTransformer, TransformerConfig
    from topoverify.topology.landscape import plot_decision_landscape
    from topoverify.topology.morse import (
        find_saddle_between,
        per_sample_diagnostics,
    )
    from topoverify.topology.persistence import (
        compute_persistence,
        local_persistence,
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
        topology_perturbation_batch,
    )
    from .data.two_circles import boundary_points
    from .models.mlp_toy import CircleNet, MLPConfig, SquaredMLP
    from .models.small_transformer import SmallTransformer, TransformerConfig
    from .topology.landscape import plot_decision_landscape
    from .topology.morse import (
        find_saddle_between,
        per_sample_diagnostics,
    )
    from .topology.persistence import (
        compute_persistence,
        local_persistence,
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
# Checkpoint loading                                                          #
# --------------------------------------------------------------------------- #


def load_transformer(path: Path) -> SmallTransformer:


def load_model(path: Path) -> SmallTransformer:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TransformerConfig(**ckpt["config"])
    model = SmallTransformer(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def load_toy_model(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("kind") == "circle_net":
        return CircleNet(**ckpt["config"])
    if ckpt.get("kind") == "squared_mlp":
        cfg = MLPConfig(**ckpt["config"])
        m = SquaredMLP(cfg)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m
    raise ValueError(f"Unknown checkpoint kind in {path}")


# --------------------------------------------------------------------------- #
# Activation collection                                                       #
# --------------------------------------------------------------------------- #


@torch.no_grad()
def collect_activations(model, x: torch.Tensor, layers: List[str]) -> Dict[str, np.ndarray]:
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
# Toy (two-circles) analysis                                                  #
# --------------------------------------------------------------------------- #


def run_toy(args, out_dir: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ckpt_dir = Path(args.ckpt_dir)
    print(f"Loading toy checkpoints from {ckpt_dir.resolve()}")
    circle = load_toy_model(ckpt_dir / "model_circle.pt")
    mlp = load_toy_model(ckpt_dir / "model_squared.pt")
    data = torch.load(ckpt_dir / "data.pt", weights_only=False)
    x_tr, y_tr = data["x_train"], data["y_train"]
    x_te, y_te = data["x_test"], data["y_test"]

    print("\n=== Theorem witness: gradient on the ideal decision boundary ===")
    bpts_np = boundary_points(r1=0.5, r2=1.0, n_per_circle=200)
    bpts = torch.from_numpy(bpts_np)
    summary: Dict[str, dict] = {}
    for name, model in [("circle_net", circle), ("squared_mlp", mlp)]:
        grads: List[float] = []
        for i in range(bpts.shape[0]):
            x = bpts[i : i + 1].clone().requires_grad_(True)
            logits = model(x)
            y_hat = logits.argmax(-1).detach()
            L = torch.nn.functional.cross_entropy(logits, y_hat)
            g = torch.autograd.grad(L, x)[0]
            grads.append(float(g.norm().item()))
        g_mean = float(np.mean(grads))
        g_max = float(np.max(grads))
        print(f"  {name:>11}: ‖∇L‖ on boundary  mean={g_mean:.3e}  max={g_max:.3e}")
        summary[name] = {"boundary_grad_mean": g_mean, "boundary_grad_max": g_max}

    print("\n=== Persistent homology of activations (full point cloud) ===")
    layers_per_model = {
        "circle_net": ["radius_sq", "score"],
        "squared_mlp": ["features", "hidden_0", "hidden_1", "pooled"],
    }
    persistence_summary: Dict[str, Dict[str, dict]] = {}
    for name, model in [("circle_net", circle), ("squared_mlp", mlp)]:
        layers = layers_per_model[name]
        all_acts = collect_activations(model, x_tr, layers)
        per_model: Dict[str, dict] = {}
        for layer in layers:
            if layer not in all_acts:
                continue
            diag = compute_persistence(all_acts[layer], max_dim=1)
            n_h0 = n_significant_features(diag, dim=0, threshold=1e-3)
            n_h1 = n_significant_features(diag, dim=1, threshold=1e-3)
            tot_h1 = total_persistence(diag, dim=1)
            print(
                f"  {name:>11} / {layer:>10}: H0={n_h0}  H1={n_h1}  H1-persistence={tot_h1:.3f}"
            )
            per_model[layer] = {
                "h0": n_h0,
                "h1": n_h1,
                "h1_total_persistence": tot_h1,
            }
            fig, ax = plt.subplots(figsize=(4, 4))
            plot_persistence_diagram(diag, ax=ax, title=f"{name}: {layer}")
            fig.tight_layout()
            fig.savefig(out_dir / f"toy_persistence_{name}_{layer}.png", dpi=140)
            plt.close(fig)
        persistence_summary[name] = per_model

    # Specifically check: do we see two dominant H1 generators in the input space?
    print("\n=== Persistent homology of the *input* point cloud ===")
    diag_input = compute_persistence(x_tr.numpy(), max_dim=1)
    h1_lifetimes = sorted(
        (d - b for dim, (b, d) in diag_input if dim == 1 and np.isfinite(d)),
        reverse=True,
    )
    top = h1_lifetimes[:5]
    print(
        f"  input cloud: top H1 lifetimes = "
        + ", ".join(f"{L:.3f}" for L in top)
        + f"   (expected ≥ 2 dominant bars)"
    )
    if len(h1_lifetimes) >= 2 and h1_lifetimes[1] > 0.1:
        print("  ✓ Two dominant H1 bars found — input cloud has two circles as expected.")
    summary["input_h1_top_lifetimes"] = top
    summary["input_h1_count_significant"] = n_significant_features(diag_input, dim=1, threshold=0.1)

    print("\n=== Decision landscapes ===")
    for name, model in [("circle_net", circle), ("squared_mlp", mlp)]:
        fig, ax = plt.subplots(figsize=(5, 5))
        plot_decision_landscape(
            model,
            points=x_tr.numpy(),
            labels=y_tr.numpy(),
            extent=(-1.5, 1.5, -1.5, 1.5),
            ax=ax,
            title=f"Decision landscape — {name}",
        )
        fig.tight_layout()
        fig.savefig(out_dir / f"toy_landscape_{name}.png", dpi=140)
        plt.close(fig)

    summary["persistence"] = persistence_summary
    with open(out_dir / "toy_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nToy outputs written to {out_dir.resolve()}")


# --------------------------------------------------------------------------- #
# Standard analysis (base vs. adv Transformer)                                #
# --------------------------------------------------------------------------- #


def run_standard(args, out_dir: Path):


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

    ckpt_dir = Path(args.ckpt_dir)
    print(f"Loading checkpoints from {ckpt_dir.resolve()}")
    model_base = load_transformer(ckpt_dir / "model_base.pt")
    model_adv = load_transformer(ckpt_dir / "model_adv.pt")
    data = torch.load(ckpt_dir / "data.pt", weights_only=False)
    x_tr, y_tr = data["x_train"], data["y_train"]
    x_te, y_te = data["x_test"], data["y_test"]

    cfg = model_base.config
    if cfg.input_mode == "point":
        layers = ["embedding", "block0_after_attn", "block0_after_mlp", "pooled"]
    else:
        layers = ["embedding", "block0_after_attn", "block0_after_mlp", "pooled"]

    # ----------------------------------------------- global persistence
    print("\n=== Global persistent homology of activations ===")
    persistence_summary: Dict[str, Dict[str, dict]] = {}
    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        all_acts = collect_activations(model, x_tr, layers)
    persistence_summary: Dict[str, Dict[str, dict]] = {}

    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        acts_pos = collect_activations(model, x_tr[y_tr == 1], layers)
        acts_neg = collect_activations(model, x_tr[y_tr == 0], layers)
        all_acts = collect_activations(model, x_tr, layers)

        per_model: Dict[str, dict] = {}
        for layer in layers:
            if layer not in all_acts:
                continue
            diag = compute_persistence(all_acts[layer], max_dim=1)
            n_h0 = n_significant_features(diag, dim=0, threshold=1e-3)
            n_h1 = n_significant_features(diag, dim=1, threshold=1e-3)
            tot = total_persistence(diag, dim=1)
            per_model[layer] = {"h0": n_h0, "h1": n_h1, "h1_total_persistence": tot}
            print(
                f"  {model_name:>4} / {layer:>22}: H0={n_h0:3d}  H1={n_h1:3d}  "
                f"H1-pers={tot:.3f}"
            )
            fig, ax = plt.subplots(figsize=(4, 4))
            plot_persistence_diagram(diag, ax=ax, title=f"{model_name}: {layer}")
            fig.tight_layout()
            fig.savefig(out_dir / f"persistence_{model_name}_{layer}.png", dpi=140)
            plt.close(fig)
        persistence_summary[model_name] = per_model
    with open(out_dir / "persistence_summary.json", "w") as fh:
        json.dump(persistence_summary, fh, indent=2)

    # ----------------------------------------------- pick analysis subset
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
        print("  WARNING: no sample correct for both models; using first samples")
        sel_idx = list(range(min(args.n_analyze, x_te.shape[0])))
    xs, ys = x_te[sel_idx], y_te[sel_idx]
    print(f"\nAnalyzing {len(sel_idx)} samples both models classify correctly")

    # ----------------------------------------------- LOCAL persistence
    print("\n=== Local persistent homology around each test sample ===")
    local_results: Dict[str, list] = {"base": [], "adv": []}
    radius = args.local_radius
    layer_for_local = "pooled"
    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        h1_counts: List[int] = []
        for i in range(min(args.n_local, len(sel_idx))):
            res = local_persistence(
                model,
                xs[i],
                radius=radius,
                n_samples=args.local_samples,
                layer=layer_for_local,
                max_dim=1,
                threshold=0.05,
                seed=args.seed + i,
            )
            local_results[model_name].append(
                {
                    "index": int(sel_idx[i]),
                    "n_h1_significant": res["n_h1_significant"],
                    "max_h1_lifetime": res["max_h1_lifetime"],
                    "max_edge_length": res["max_edge_length"],
                }
            )
            h1_counts.append(res["n_h1_significant"])
        print(
            f"  {model_name}: avg local-H1 features per sample = "
            f"{float(np.mean(h1_counts)):.2f}    "
            f"(samples with ≥1 H1 = {int(sum(c >= 1 for c in h1_counts))}/{len(h1_counts)})"
        )
    with open(out_dir / "local_persistence.json", "w") as fh:
        json.dump(local_results, fh, indent=2)

    # ----------------------------------------------- gradient + Morse
    print("\n=== Gradient + Morse diagnostics on each sample ===")
    diag_base = per_sample_diagnostics(model_base, xs, ys, k=min(4, xs[0].numel()))
    diag_adv = per_sample_diagnostics(model_adv, xs, ys, k=min(4, xs[0].numel()))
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
        f"  Avg ‖∇L‖       — base: {morse_summary['avg_grad_norm_base']:.4e}  "
        f"adv: {morse_summary['avg_grad_norm_adv']:.4e}"
        f"  Avg grad norm   — base: {morse_summary['avg_grad_norm_base']:.4f}  "
        f"adv: {morse_summary['avg_grad_norm_adv']:.4f}"
    )
    with open(out_dir / "morse_summary.json", "w") as fh:
        json.dump(morse_summary, fh, indent=2)

    # ----------------------------------------------- saddle search
    print("\n=== Inter-class saddle search (L-BFGS on ‖∇L‖²) ===")
    pairs: List[Tuple[int, int]] = []
    # ----------------------------------------------------------------- saddles
    print("\n=== Inter-class saddle search ===")
    saddles: Dict[str, List[dict]] = {"base": [], "adv": []}
    pairs = []
    for i in range(len(sel_idx)):
        for j in range(i + 1, len(sel_idx)):
            if int(ys[i]) != int(ys[j]):
                pairs.append((i, j))
            if len(pairs) >= args.n_saddles:
                break
        if len(pairs) >= args.n_saddles:
            break
    saddles: Dict[str, List[dict]] = {"base": [], "adv": []}
    for model_name, model in [("base", model_base), ("adv", model_adv)]:
        for (i, j) in pairs:
            saddle = find_saddle_between(
                model,
                xs[i],
                xs[j],
                ys[i : i + 1],
                n_steps=20,
                refine_iters=args.saddle_refine_iters,
                spectrum_k=min(4, xs[0].numel()),
            )
            saddles[model_name].append(
                {"i": int(sel_idx[i]), "j": int(sel_idx[j]), **saddle.to_dict()}
            )
        avg_idx = float(np.mean([s["morse_index"] for s in saddles[model_name]] or [0]))
        avg_gn = float(np.mean([s["grad_norm"] for s in saddles[model_name]] or [0]))
        print(
            f"  {model_name}: avg saddle Morse-index={avg_idx:.2f}  "
            f"avg post-LBFGS ‖∇L‖={avg_gn:.4e}"
        )
    with open(out_dir / "saddles.json", "w") as fh:
        json.dump(saddles, fh, indent=2)

    # ----------------------------------------------- attack comparison
    print("\n=== Attack comparison: PGD vs Hessian-eigen vs saddle-direction ===")
    eps_grid = tuple(args.epsilons)
    norm = "linf" if cfg.input_mode == "sequence" else "l2"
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
            attack_fn=lambda m, x, y, eps: pgd_attack(m, x, y, epsilon=eps, n_steps=20, norm=norm),
            epsilons=eps_grid,
        )
        topo_eig = minimum_perturbation(
            attack_fn=lambda m, x, y, eps: pgd_attack(m, x, y, epsilon=eps, n_steps=20, norm="l2"),
            epsilons=eps_grid,
        )
        topo_min = minimum_perturbation(
            model,
            xs,
            ys,
            attack_fn=lambda m, x, y, eps: topology_guided_attack(
                m, x, y, epsilon=eps, n_steps=12, spectrum_k=4, norm=norm
            ),
            epsilons=eps_grid,
        )
        topo_saddle = topology_perturbation_batch(
            model,
            xs,
            ys,
            target_pool_x=x_tr,
            target_pool_y=y_tr,
            epsilons=eps_grid,
            norm=norm,
            seed=args.seed,
        )
        attack_summary[model_name] = {
            "pgd": pgd_min,
            "topology_eigen": topo_eig,
            "topology_saddle": topo_saddle,
        }
        print(
            f"  {model_name}:  PGD mean-eps={pgd_min['mean_min_eps']:.3f}  "
            f"({pgd_min['n_flipped']}/{pgd_min['n_total']})   |  "
            f"TOPO-eig mean-eps={topo_eig['mean_min_eps']:.3f}  "
            f"({topo_eig['n_flipped']}/{topo_eig['n_total']})   |  "
            f"TOPO-saddle mean-eps={topo_saddle['mean_min_eps']:.3f}  "
            f"({topo_saddle['n_flipped']}/{topo_saddle['n_total']})"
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

    # ----------------------------------------------- 2D landscapes (only if 2D)
    if x_te.dim() == 2 and x_te.shape[1] == 2:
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


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--toy", action="store_true", help="run two-circles analysis")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--out", default="results")
    parser.add_argument("--n-analyze", type=int, default=20)
    parser.add_argument("--n-saddles", type=int, default=5)
    parser.add_argument("--saddle-refine-iters", type=int, default=30)
    parser.add_argument("--n-local", type=int, default=10)
    parser.add_argument("--local-radius", type=float, default=0.1)
    parser.add_argument("--local-samples", type=int, default=50)
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0],
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.toy:
        run_toy(args, out_dir)
    else:
        run_standard(args, out_dir)


if __name__ == "__main__":
    main()
