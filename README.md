# Adaptive Loss-Weighting for PINNs — Allen-Cahn Benchmark

A comparative study of four loss-weighting strategies for physics-informed
neural networks (PINNs) on the 1D stiff Allen-Cahn equation, plus a
follow-up stiffness sweep that uncovered a benchmark-design pitfall.

## Setup (VS Code / local)

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install "jax[cpu]" numpy scipy matplotlib
```

(No GPU required — everything here runs on CPU via JAX.)

## Project layout

```
src/
  ground_truth.py            # finite-difference reference solver, eps=0.1
  ground_truth_multi.py       # same, for the stiffness sweep (eps=0.03..0.0001)
  pinn_core.py                 # MLP, Allen-Cahn residual, IC/BC residuals (JAX autodiff)
  train.py                      # original training loops, 4 weighting strategies (eps=0.1 only)
  train_v2.py                   # generalized trainer: eps + architecture as parameters
  run_experiments.py            # original comparison: 4 methods x 3 seeds @ eps=0.1
  run_stiffness_sweep.py        # follow-up: 3 methods x 3 seeds x 5 eps values
  run_replication_check.py      # (unfinished) matched-config check vs. original SA-PINN paper
  make_figures.py               # figures 1-5 (original comparison)
  make_sweep_figures.py         # figures 6-7 (stiffness sweep + saturation mechanism)
results/
  ground_truth.npz              # eps=0.1 reference
  ground_truths/                # eps=0.03..0.0001 references
  all_results.json, summary.json, predictions.npz   # original comparison
  stiffness_sweep.json          # follow-up sweep results
figures/                        # all generated PNG figures (fig1..fig7)
paper/
  build_paper.js                 # docx-js script that builds the Word research paper
  PINN_AllenCahn_Paper.docx
```

## Reproducing everything

```bash
cd src
python3 ground_truth.py          # eps=0.1 reference, ~seconds
python3 run_experiments.py       # original comparison, ~7-10 min on CPU
python3 make_figures.py          # figures 1-5

python3 ground_truth_multi.py    # stiffness-sweep references, ~seconds
python3 run_stiffness_sweep.py   # ~25-30 min on CPU (45 training runs)
python3 make_sweep_figures.py    # figures 6-7
```

To rebuild the Word paper (requires Node + the `docx` npm package):
```bash
cd paper
node build_paper.js
```

## Headline results

**Original comparison (eps=0.1):** gradient-norm balancing gave the best
mean accuracy (rel. L2 = 0.290 vs. 0.338 baseline); both self-adaptive
variants underperformed (0.437, 0.462) — contrary to the original SA-PINN
paper's own reported result on this benchmark.

**Stiffness sweep (eps=0.03 down to 0.0001):** PINN accuracy came out
essentially *flat* across three further orders of magnitude — for every
method. Investigation traced this to a saturation effect in the ground-truth
solution itself: the initial condition x²cos(πx) sits near an unstable
equilibrium over a broad central region, and the diffusion-driven escape
from that equilibrium saturates below eps≈0.01 within the t∈[0,1] window
tested, confirmed not to be a grid-resolution artifact (doubling the
reference grid changed the solution by <1%). This is a concrete,
checkable lesson for constructing stiffness-based PINN benchmarks: the
nominal stiffness parameter and the regression target's actual numerical
difficulty can silently decouple depending on the initial condition and
time horizon chosen.

**Still open:** the original SA-PINN paper uses a differently-normalized
equation (a 5×-rescaled reaction term, not just a different eps), which we
identified but did not yet replicate exactly — `run_replication_check.py`
is a partial start on this and is the clearest remaining next step.

See `paper/PINN_AllenCahn_Paper.docx` for the full write-up (Section 9
covers the stiffness-sweep finding in detail).
