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
