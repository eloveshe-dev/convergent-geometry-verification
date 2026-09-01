#!/usr/bin/env python3
"""Reproducibility checks V1--V8 for Convergent Geometry.

These checks reproduce representative algebraic/numerical calculations in the
paper. They do not replace the analytic proofs of the general theorems.
"""
from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sympy as sp
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

results: dict[str, dict] = {}


def record(key: str, passed: bool, **details):
    results[key] = {"passed": bool(passed), **details}
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {key}")
    if not passed:
        raise AssertionError(f"{key} failed: {details}")


# -----------------------------------------------------------------------------
# V1: complete convergence, u_dot=-u and D(t)=D(0)e^{-2t}
# -----------------------------------------------------------------------------
t = sp.symbols("t", nonnegative=True, real=True)
u0 = sp.symbols("u0", real=True)
u_t = u0 * sp.exp(-t)
D_t = sp.Rational(1, 2) * u_t**2
v1a = sp.simplify(sp.diff(u_t, t) + u_t) == 0
v1b = sp.simplify(D_t - sp.Rational(1, 2) * u0**2 * sp.exp(-2 * t)) == 0
record("V1", v1a and v1b, statement="u_dot=-u; D(t)=D(0)e^{-2t}")


# -----------------------------------------------------------------------------
# V2: derivative of constrained deviation D(lambda)
# -----------------------------------------------------------------------------
c, lam = sp.symbols("c lambda", positive=True, real=True)
D_lam = sp.Rational(1, 2) * ((lam - 1) ** 2 + (c / lam - 1) ** 2)
Dprime = sp.factor(sp.diff(D_lam, lam))
claimed_Dprime = (lam**2 - c) * (lam**2 - lam + c) / lam**3
v2 = sp.simplify(Dprime - claimed_Dprime) == 0
record("V2", v2, statement="D'(lambda) factorization")


# -----------------------------------------------------------------------------
# V3: projected constrained flow
# -----------------------------------------------------------------------------
Tnorm2 = 1 + c**2 / lam**4
lamdot = sp.simplify(-Dprime / Tnorm2)
claimed_lamdot = -lam * (lam**2 - c) * (lam**2 - lam + c) / (lam**4 + c**2)
v3 = sp.simplify(lamdot - claimed_lamdot) == 0
record("V3", v3, statement="projected lambda ODE")


# -----------------------------------------------------------------------------
# V4: representative numerical convergence for c>1/4
# -----------------------------------------------------------------------------
def rhs_lambda(_t: float, y: np.ndarray, cval: float) -> list[float]:
    l = float(y[0])
    return [-(l * (l*l - cval) * (l*l - l + cval)) / (l**4 + cval**2)]


def integrate_lambda(cval: float, l0: float, tmax: float = 120.0) -> float:
    sol = solve_ivp(
        rhs_lambda,
        (0.0, tmax),
        [l0],
        args=(cval,),
        method="Radau",
        rtol=1e-11,
        atol=1e-13,
        max_step=tmax / 300.0,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(sol.y[0, -1])

v4_cases = []
v4_pass = True
for cval in (0.3, 0.5, 1.0, 2.0):
    target = math.sqrt(cval)
    for l0 in (0.05, 0.3, 0.5 * target, 1.5 * target, 5.0):
        final = integrate_lambda(cval, l0)
        err = abs(final - target)
        ok = err < 1e-6
        v4_pass &= ok
        v4_cases.append({"c": cval, "lambda0": l0, "lambda_final": final,
                         "target": target, "abs_error": err, "passed": bool(ok)})
record("V4", v4_pass, cases=v4_cases)


# -----------------------------------------------------------------------------
# V5: zero-dissipation algebraic condition
# (lambda1-1, lambda2-1) parallel to (1/lambda1,1/lambda2)
# iff (lambda1-lambda2)(lambda1+lambda2-1)=0.
# -----------------------------------------------------------------------------
l1, l2 = sp.symbols("lambda1 lambda2", positive=True, real=True)
parallel_det = sp.factor((l1 - 1) / l2 - (l2 - 1) / l1)
# Multiply by the positive denominator l1*l2 before comparing zero sets.
parallel_num = sp.factor(parallel_det * l1 * l2)
claimed_num = sp.factor((l1 - l2) * (l1 + l2 - 1))
v5 = sp.simplify(parallel_num - claimed_num) == 0
record("V5", v5, statement="zero-dissipation factorization")


# -----------------------------------------------------------------------------
# V6: nonstationary dissipationless circular dynamics
# -----------------------------------------------------------------------------
x, y = sp.symbols("x y", real=True)
Omega = sp.Matrix([[0, -1], [1, 0]])
z = sp.Matrix([x, y])
DD = z
r2 = sp.simplify((z.T * z)[0])
# Radial projector M = I - zhat zhat^T; applied to radial DD=z it vanishes.
MDD = sp.simplify(DD - z * ((z.T * DD)[0] / r2))
V = Omega * z
W = sp.simplify((DD.T * MDD)[0])
v6 = MDD == sp.zeros(2, 1) and W == 0 and V == sp.Matrix([-y, x])
record("V6", v6, statement="M[DD]=0; V=Omega z; W=0")


# -----------------------------------------------------------------------------
# V7: jet-local boundedness with H^s growth
# Representative scaling check for g_j = eta + eps(2pi j)^(-k) sin(2pi j x)e.
# -----------------------------------------------------------------------------
eps = 0.1
pairs = [(3, 0), (4, 1), (5, 2)]
js = np.array([2, 4, 8, 16, 32], dtype=float)
v7_cases = []
v7_pass = True
for sval, kval in pairs:
    # Largest amplitude among derivatives of order m<=k is eps (attained at m=k).
    jet_bounds = []
    hs_lower = []
    for j in js:
        amps = [eps * (2 * np.pi * j) ** (m - kval) for m in range(kval + 1)]
        jet_bounds.append(max(amps))
        # L2 norm of the s-th derivative on [0,1] gives this lower bound up to ||e||.
        hs_lower.append(eps * (2 * np.pi * j) ** (sval - kval) / math.sqrt(2.0))
    jet_bounds = np.asarray(jet_bounds)
    hs_lower = np.asarray(hs_lower)
    bounded = np.max(jet_bounds) <= eps * (1 + 1e-12)
    growth_ratio = hs_lower[-1] / hs_lower[0]
    expected_ratio = (js[-1] / js[0]) ** (sval - kval)
    growth_ok = abs(growth_ratio / expected_ratio - 1.0) < 1e-12 and growth_ratio > 1.0
    ok = bounded and growth_ok
    v7_pass &= ok
    v7_cases.append({"s": sval, "k": kval, "max_jet_amplitude": float(np.max(jet_bounds)),
                     "Hs_growth_ratio": float(growth_ratio),
                     "expected_ratio": float(expected_ratio), "passed": bool(ok)})
record("V7", v7_pass, cases=v7_cases)


# -----------------------------------------------------------------------------
# V8: cross-antisymmetric coupling produces metric motion
# J_z[(v,a)] = (a Omega z, -<v,Omega z>), D=1/2 s^2, M=0.
# -----------------------------------------------------------------------------
s = sp.symbols("s", real=True)
J = sp.Matrix([
    [0, 0, -y],
    [0, 0,  x],
    [y, -x, 0],
])
gradD = sp.Matrix([0, 0, s])
flow = sp.simplify(J * gradD)
v8_skew = sp.simplify(J.T + J) == sp.zeros(3, 3)
v8_flow = flow == sp.Matrix([-s * y, s * x, 0])
v8 = v8_skew and v8_flow
record("V8", v8, statement="J is skew; z_dot=s Omega z; s_dot=0; W=0")


summary = {
    "all_passed": all(item["passed"] for item in results.values()),
    "checks": results,
    "environment": {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "sympy": sp.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    },
}

out = RESULTS_DIR / "verification_results.json"
out.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=lambda o: bool(o) if isinstance(o, (np.bool_, sp.logic.boolalg.Boolean)) else float(o) if isinstance(o, np.floating) else str(o)) + "\n", encoding="utf-8")

print("\n" + "=" * 72)
print("ALL V1--V8 CHECKS PASSED" if summary["all_passed"] else "ONE OR MORE CHECKS FAILED")
print(f"results: {out}")
print("=" * 72)
