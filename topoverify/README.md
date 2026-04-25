# TopoVerify — Lightweight Topological Verification for Transformers

A minimal, reproducible research codebase for **topological verification of small
Transformer models**. We use **persistent homology** of layer activations and
**Morse-theoretic** Hessian analysis at the input to expose structural
vulnerabilities that gradient-based adversarial training cannot fix.

> Adversarial training flattens local gradients, but the global topology of the
> decision surface (loops, holes, saddles) can persist. Topological tools detect
> these "blind spots" even where ∇L ≈ 0.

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
├── models/
│   └── small_transformer.py
├── topology/
│   ├── persistence.py
│   ├── morse.py
│   └── landscape.py
├── attacks/
│   └── gradient_attacks.py
├── train.py
├── analyze.py
└── experiments.ipynb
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
`gudhi` is recommended for full H0+H1 persistence. If it is not installable on
your platform, the code automatically falls back to a NumPy-only MST-based H0
estimator (and skips H1) so everything still runs.

## Reproducing the Experiments

```bash
# 1. Train the standard and adversarially-trained Transformer encoders
python train.py --epochs 200 --out checkpoints

# 2. Run the full topological analysis + topology-guided attack comparison
python analyze.py --ckpt-dir checkpoints --out results

# 3. (optional) Open the notebook for interactive plots
jupyter notebook experiments.ipynb
```

The defaults use a 2D synthetic "two-moons + spiral mix" dataset of 400 points,
so the entire pipeline finishes in a few minutes on a laptop CPU.

Outputs (saved to `results/` by default):

* `persistence_*.png` — persistence diagrams per layer for base vs. adv model.
* `landscape_*.png` — 2D loss / decision-boundary visualizations.
* `morse_summary.json` — per-sample Morse indices and gradient norms.
* `attack_summary.json` — minimum perturbation radius found by PGD vs. the
  topology-guided attack.

## Key Innovations

* **Gradient-agnostic verification.** We probe the loss surface with the
  Hessian spectrum (Hutchinson's trace estimator) rather than the gradient, so
  detection is unaffected by gradient masking from adversarial training.
* **Adversarial training blind spot.** We show that the adversarially-trained
  model still admits non-trivial \(H_1\) cycles in penultimate-layer
  activations and high-Morse-index saddles between class manifolds.
* **Lightweight.** Tiny single-layer 2-head Transformer, 100–400 sample 2D
  dataset; runs end-to-end on a CPU.

## How the Pieces Fit Together

* `models/small_transformer.py` — a one-block, two-head Transformer encoder for
  binary classification with hooks on each layer.
* `topology/persistence.py` — Vietoris–Rips persistent homology of activations.
* `topology/morse.py` — input-Hessian spectrum, Morse index classification, and
  a 1-D minimum-energy-path saddle search between two samples.
* `topology/landscape.py` — 2D contour plots of decision boundaries / loss.
* `attacks/gradient_attacks.py` — FGSM, PGD, and the topology-guided attack
  that perturbs along negative-eigenvalue directions of the input Hessian.
* `train.py` / `analyze.py` — training and analysis drivers.
