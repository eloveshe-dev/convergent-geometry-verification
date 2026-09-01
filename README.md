# Convergent Geometry — Reproducibility Checks

This repository contains the reproducibility checks associated with the paper
**Convergent Geometry: Local Convergence and Dynamic Geometric Structure on Geometric State Spaces**.

The code checks representative algebraic and numerical calculations only. It does **not** replace the analytic proofs of the paper's general theorems.

## V1–V8 map

| ID | Check |
|---|---|
| V1 | `u_dot=-u` and `D(t)=D(0)e^{-2t}` |
| V2 | Factorization of `D'(lambda)` on the constrained example |
| V3 | Projected constrained-flow ODE |
| V4 | Representative numerical convergence to `sqrt(c)` for `c>1/4` |
| V5 | Zero-dissipation factorization `(lambda1-lambda2)(lambda1+lambda2-1)=0` |
| V6 | Nonstationary dissipationless circular dynamics: `M[DD]=0`, `V=Omega z`, `W=0` |
| V7 | Jet-local boundedness together with `H^s` growth |
| V8 | Cross-antisymmetric coupling: `z_dot=s Omega z`, `s_dot=0` |

## Run

```bash
python verify_section5_full.py
```

On Windows, if the Python launcher is used:

```bash
py verify_section5_full.py
```

On Linux/macOS, depending on the environment:

```bash
python3 verify_section5_full.py
```

A machine-readable result file is written to:

```text
results/verification_results.json
```

## Environment

Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

The result JSON records the versions actually used in a run.

## Reproducibility scope

The paper's theorem statements and convergence conclusions are established analytically. These scripts independently reproduce selected symbolic identities and representative numerical trajectories used as checks in the paper.

## Archival metadata

Before final publication, record the exact Git commit hash, release tag, and archived release identifier (for example, a Zenodo DOI if one is created) in the paper.
