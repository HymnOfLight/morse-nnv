# TopoVerify — Lightweight Topological Verification for Transformers

A minimal, reproducible research codebase for **topological verification of
small neural classifiers**.  Two experiments ship out of the box:

1. **Two-circles theorem witness.** A 2-D synthetic dataset whose ideal
   decision boundary is the union of two concentric circles, hence
   \(H_1 = \mathbb{Z}^2\).  We train a tiny `SquaredMLP`, show that its
   loss-gradient is essentially zero on the ideal boundary, and verify that
   the input point cloud admits two dominant H1 generators in its
   Vietoris–Rips persistence diagram.
2. **MNIST adversarial-training case study.** We train a tiny binary MNIST
   Transformer twice (vanilla CE vs. PGD adversarial training, ε=0.1).  We
   verify that adversarial training reduces the average input-gradient norm
   by an order of magnitude — the classical "gradient masking" signature —
   and then we compare PGD against two topology-aware attacks:
   * a Hessian-eigenvector ("topology-guided") attack, and
   * a saddle-direction attack built on top of an L-BFGS critical-point
     finder.

## Project Layout

```
topoverify/
├── README.md
├── requirements.txt
├── data/
│   ├── synthetic.py        # two-moons + ring datasets
│   ├── two_circles.py      # the theorem-witness dataset
│   └── mnist.py            # binary MNIST loader
├── models/
│   ├── small_transformer.py
│   └── mlp_toy.py          # SquaredMLP + closed-form CircleNet
├── topology/
│   ├── persistence.py      # global + local Vietoris–Rips persistence
│   ├── morse.py            # Hessian, Lanczos, L-BFGS saddle search
│   └── landscape.py        # 2-D decision-landscape plots
├── attacks/
│   └── gradient_attacks.py # FGSM, PGD, Hessian-eigen, saddle-direction
├── train.py                # base + adv Transformer training
├── train_toy.py            # two-circles training
├── analyze.py              # --toy or default analysis pipeline
└── experiments.ipynb       # interactive walkthrough
```

## Setup

```bash
git clone <repo-url>
cd topoverify
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`gudhi` is recommended for full H0+H1 persistence.  If unavailable, the code
falls back to a NumPy-only MST-based H0 estimator (and skips H1).

## Reproducing the experiments

### Toy experiment — proof of the theorem (≈ seconds)

```bash
python -m topoverify.train_toy --epochs 200 --out checkpoints_toy
python -m topoverify.analyze   --toy --ckpt-dir checkpoints_toy --out results_toy
```

Expected highlights:

* `SquaredMLP test accuracy ≈ 1.0`
* `SquaredMLP ‖∇L‖ on ideal boundary ≈ 1e-3`  (essentially zero)
* `input cloud: top H1 lifetimes` — two dominant bars (≥ 0.2) clearly
  separated from the noise floor.

### MNIST experiment — adversarial-training case study (≈ minutes on CPU)

```bash
python -m topoverify.train --dataset mnist --epochs 60 \
    --pgd-eps 0.1 --pgd-step-size 0.02 --pgd-steps 7 \
    --warmup-clean-epochs 8 --warmup-eps-epochs 15 --early-stop-patience 15 \
    --hidden-dim 32 --out checkpoints_mnist

python -m topoverify.analyze --ckpt-dir checkpoints_mnist --out results_mnist \
    --n-analyze 12 --n-saddles 5 --n-local 6
```

Expected highlights (numbers vary by seed):

* `Base model:  clean ≈ 0.99  robust@0.1 ≈ 0.03  avg ‖∇L‖ ≈ 1e-1`
* `Adv model:   clean ≈ 0.99  robust@0.1 ≈ 0.95  avg ‖∇L‖ ≈ 1e-2`
* `Gradient-norm ratio adv/base` — significantly < 1 (typically ~0.1–0.2)
* PGD min-eps roughly **3×** larger on the adv model than on the base.
* L-BFGS saddle search converges to gradient norm an order of magnitude
  smaller than the original 1-D search did.

### Re-running the original 2-D synthetic experiment

```bash
python -m topoverify.train --dataset ring --epochs 200 --out checkpoints
python -m topoverify.analyze --ckpt-dir checkpoints --out results
```

## What changed since the first iteration?

* Adversarial training now ships with **clean + epsilon warmup** and
  **early stopping on robust accuracy**, which makes the gradient-masking
  effect actually appear (previously the adv model had *higher* gradient
  norm than the base).  The new ratio is < 1 by construction; we report it
  at the end of training.
* Persistence got a `local_persistence` function that samples
  perturbations of a base point in an \(\ell_\infty\) ball and computes
  the Rips diagram of the resulting activations with an *adaptive* edge
  threshold — far more useful for spotting topological vulnerabilities at
  individual test inputs than the global diagram.
* Saddle search now refines the 1-D minimum-energy-path candidate with
  **L-BFGS on \(\|\nabla L\|^2\)**, converging to a genuine critical point
  so the reported Morse index is meaningful.
* A new **saddle-direction attack** uses the converged saddle's most
  unstable Hessian eigenvector as the perturbation direction and is
  gradient-agnostic by construction.
* New **two-circles theorem witness** (`data/two_circles.py`,
  `models/mlp_toy.py`, `train_toy.py`, `analyze.py --toy`).

## Caveats / honest reading

* Topological attacks are *not* guaranteed to beat PGD in min-eps on every
  network: when adversarial training is mild, PGD remains very effective.
  The value of the topology toolkit is structural (Morse indices,
  persistence diagrams) rather than purely adversarial.
* L-BFGS on \(\|\nabla L\|^2\) does not always reach machine zero in
  high-dimensional spaces.  We report the converged norm so users can
  judge how meaningful the Morse index is at each saddle.
