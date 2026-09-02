#!/usr/bin/env python3
"""
Reproduce the Z-diagnostic trace-sector constants used in the paper.

Targets
-------
u_chi, C_chi^mom, 1/C_chi^mom
u0
u_D, C_D^mom, 1/C_D^mom

The script also performs independent full-domain grid scans over both
optimization problems.  It is deterministic and does not fit any data.
"""

from __future__ import annotations

import argparse
import math
import numpy as np
import mpmath as mp


def real_roots(coeffs, tol=1e-30):
    roots = mp.polyroots(coeffs, maxsteps=500, error=False)
    real = []
    complex_roots = []
    for r in roots:
        if abs(mp.im(r)) < tol:
            real.append(mp.re(r))
        else:
            complex_roots.append(r)
    return sorted(real), complex_roots


def g_of_x(x):
    return x**2 / (1 + x**2)**2


def chi_objective(u, x):
    return 6 * (1 - u) * g_of_x(x)


def H(u, t):
    return t / (1 + t) - 6 * (1 - u) * t / (1 + t)**2


def scan_chi(n):
    u_grid = np.linspace(0.0, 1.0, n)
    best_val = -np.inf
    best_u = None
    best_x = None

    for u in u_grid:
        xmax = 2.0 * u**2
        x_grid = np.linspace(0.0, xmax, n)
        vals = 6.0 * (1.0 - u) * x_grid**2 / (1.0 + x_grid**2)**2
        j = int(np.argmax(vals))
        if vals[j] > best_val:
            best_val = float(vals[j])
            best_u = float(u)
            best_x = float(x_grid[j])

    return best_val, best_u, best_x


def scan_D(n):
    u_grid = np.linspace(0.0, 1.0, n)
    best_val = np.inf
    best_u = None
    best_t = None

    for u in u_grid:
        tmax = 4.0 * u**4
        t_grid = np.linspace(0.0, tmax, n)
        vals = t_grid / (1.0 + t_grid) - 6.0 * (1.0 - u) * t_grid / (1.0 + t_grid)**2
        j = int(np.argmin(vals))
        if vals[j] < best_val:
            best_val = float(vals[j])
            best_u = float(u)
            best_t = float(t_grid[j])

    return best_val, best_u, best_t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mp-dps", type=int, default=50,
                        help="mpmath decimal precision (default: 50)")
    parser.add_argument("--grid", type=int, default=2001,
                        help="points per axis for independent grid scans (default: 2001)")
    args = parser.parse_args()

    mp.mp.dps = args.mp_dps

    # C_chi branch:
    # d/du [ 24(1-u)u^4 / (1+4u^4)^2 ] = 0
    # -> 12 u^5 - 16 u^4 - 5 u + 4 = 0
    roots_chi, _ = real_roots([12, -16, 0, 0, -5, 4])
    admissible_chi = [r for r in roots_chi if 0 <= r <= 1/mp.sqrt(2)]
    if len(admissible_chi) != 1:
        raise RuntimeError("Expected exactly one admissible u_chi root.")
    u_chi = admissible_chi[0]
    x_chi = 2 * u_chi**2
    C_chi = chi_objective(u_chi, x_chi)

    # Branch switch for D:
    # 4 u0^4 = (5 - 6 u0)/(7 - 6 u0)
    # -> 24 u^5 - 28 u^4 - 6 u + 5 = 0
    roots_u0, _ = real_roots([24, -28, 0, 0, -6, 5])
    admissible_u0 = [r for r in roots_u0 if 0 <= r <= 1]
    if len(admissible_u0) != 1:
        raise RuntimeError("Expected exactly one admissible u0 root.")
    u0 = admissible_u0[0]

    # Boundary critical point for H(u,4u^4):
    # 36 u^5 - 56 u^4 - 15 u + 10 = 0
    roots_D, _ = real_roots([36, -56, 0, 0, -15, 10])
    admissible_D = [r for r in roots_D if 0 < r < u0]
    if len(admissible_D) != 1:
        raise RuntimeError("Expected exactly one admissible u_D root.")
    u_D = admissible_D[0]
    t_D = 4 * u_D**4
    H_D = H(u_D, t_D)
    C_D = -H_D

    # Compare the interior branch value at u0.
    t0 = (5 - 6*u0) / (7 - 6*u0)
    H_u0 = H(u0, t0)

    # Independent brute-force scans.
    scan_chi_val, scan_chi_u, scan_chi_x = scan_chi(args.grid)
    scan_D_val, scan_D_u, scan_D_t = scan_D(args.grid)

    print("Z-DIAGNOSTIC TRACE-SECTOR REPRODUCTION")
    print("=" * 52)
    print(f"mpmath dps = {args.mp_dps}")
    print(f"grid points/axis = {args.grid}")
    print()

    print("[C_chi]")
    print("real roots of 12u^5 - 16u^4 - 5u + 4 = 0:")
    for r in roots_chi:
        print(f"  {mp.nstr(r, 24)}")
    print(f"u_chi = {mp.nstr(u_chi, 24)}")
    print(f"X_chi = 2 u_chi^2 = {mp.nstr(x_chi, 24)}")
    print(f"C_chi^mom = {mp.nstr(C_chi, 24)}")
    print(f"1/C_chi^mom = {mp.nstr(1/C_chi, 24)}")
    print()

    print("[u0 branch switch]")
    print("real roots of 24u^5 - 28u^4 - 6u + 5 = 0:")
    for r in roots_u0:
        print(f"  {mp.nstr(r, 24)}")
    print(f"u0 = {mp.nstr(u0, 24)}")
    print()

    print("[C_D]")
    print("real roots of 36u^5 - 56u^4 - 15u + 10 = 0:")
    for r in roots_D:
        print(f"  {mp.nstr(r, 24)}")
    print(f"u_D = {mp.nstr(u_D, 24)}")
    print(f"t_D = 4 u_D^4 = {mp.nstr(t_D, 24)}")
    print(f"H(u_D,t_D) = {mp.nstr(H_D, 24)}")
    print(f"C_D^mom = {mp.nstr(C_D, 24)}")
    print(f"1/C_D^mom = {mp.nstr(1/C_D, 24)}")
    print(f"H(u0,t0) = {mp.nstr(H_u0, 24)}")
    print()

    print("[Independent grid scans]")
    print(f"chi grid max = {scan_chi_val:.15f} at u={scan_chi_u:.9f}, X={scan_chi_x:.9f}")
    print(f"D grid min   = {scan_D_val:.15f} at u={scan_D_u:.9f}, t={scan_D_t:.9f}")
    print()

    print("[Final paper constants]")
    print(f"C_chi^mom = {mp.nstr(C_chi, 18)}")
    print(f"C_D^mom   = {mp.nstr(C_D, 18)}")
    print(f"alpha_cl sufficient interval: -1 < alpha_cl < {mp.nstr(1/C_chi, 18)}")
    print()
    print("NOTE: These constants establish only the stated Z-diagnostic")
    print("trace-sector sufficient nondegeneracy bound. They do not prove")
    print("full ghost/gradient stability or strong hyperbolicity.")


if __name__ == "__main__":
    main()
