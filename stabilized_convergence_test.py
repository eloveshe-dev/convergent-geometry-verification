
"""
Reproducible nonlinear convergence test for the stabilized homogeneous branch.

Model:
    F(I) = M_*^2 + xi (I-I0)^2
    U(I) = Lambda_I + 1/2 m0^2 (I-I0)^2
           + lambda6/(6 M_*^2) (I-I0)^6
    V_H(h) = -1/2 mu_H^2 h^2 + 1/4 lambda_H h^4
    V_E(I,h) = M_*^4 [U(I)+V_H(h)] / F(I)^2

Outputs:
    stabilized_trajectory_results.csv
    stabilized_stationary_points.csv
    stabilized_I_trajectories.png
    stabilized_h_trajectories.png
    stabilized_imbalance_decay.png
"""

from pathlib import Path
import csv
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent

# ------------------------------------------------------------
# Frozen dimensionless test parameters
# ------------------------------------------------------------
MSTAR = 1.0
I0 = 0.0
XI = 0.1
M0_SQ = 1.0
MU_H_SQ = 1.0
LAMBDA_H = 1.0
LAMBDA_I = 0.35
LAMBDA_6 = 0.1

V = np.sqrt(MU_H_SQ / LAMBDA_H)
LAMBDA_EFF = LAMBDA_I - MU_H_SQ**2 / (4.0 * LAMBDA_H)
M_I_SQ = M0_SQ - 4.0 * XI * LAMBDA_EFF / MSTAR**2
LAMBDA6_BOUND = (
    3.0 * LAMBDA_EFF**2 * XI**4
    / (M_I_SQ * MSTAR**6)
)

RTOL = 1.0e-10
ATOL = 1.0e-12
MAX_STEP = 0.05
T_FINAL = 100.0

CASES = {
    "A_local": (0.8, 1.3, 0.0, 0.0),
    "B_large_I": (3.5, 1.0, 0.0, 0.0),
    "C_very_large": (10.0, 2.0, 0.0, 0.0),
    "D_small_Higgs_seed": (5.0, 0.05, 0.0, 0.0),
    "E_exact_symmetric": (2.0, 0.0, 0.0, 0.0),
    "F_large_velocity": (0.0, 1.0, 5.0, 3.0),
}


def F(I: float) -> float:
    x = I - I0
    return MSTAR**2 + XI * x**2


def F_prime(I: float) -> float:
    return 2.0 * XI * (I - I0)


def F_second(_: float) -> float:
    return 2.0 * XI


def U(I: float) -> float:
    x = I - I0
    return (
        LAMBDA_I
        + 0.5 * M0_SQ * x**2
        + LAMBDA_6 * x**6 / (6.0 * MSTAR**2)
    )


def U_prime(I: float) -> float:
    x = I - I0
    return M0_SQ * x + LAMBDA_6 * x**5 / MSTAR**2


def V_h(h: float) -> float:
    return -0.5 * MU_H_SQ * h**2 + 0.25 * LAMBDA_H * h**4


def V_h_prime(h: float) -> float:
    return -MU_H_SQ * h + LAMBDA_H * h**3


def V_E(I: float, h: float) -> float:
    return MSTAR**4 * (U(I) + V_h(h)) / F(I)**2


def dV_dI(I: float, h: float) -> float:
    f = F(I)
    return (
        MSTAR**4
        * (
            f * U_prime(I)
            - 2.0 * F_prime(I) * (U(I) + V_h(h))
        )
        / f**3
    )


def dV_dh(I: float, h: float) -> float:
    return MSTAR**4 * V_h_prime(h) / F(I)**2


def G_II(I: float) -> float:
    f = F(I)
    fp = F_prime(I)
    return MSTAR**2 / f + 1.5 * MSTAR**2 * (fp / f)**2


def G_hh(I: float) -> float:
    return MSTAR**2 / F(I)


def dG_II(I: float) -> float:
    f = F(I)
    fp = F_prime(I)
    fpp = F_second(I)
    q = fp / f
    q_prime = (fpp * f - fp**2) / f**2
    return -MSTAR**2 * fp / f**2 + 3.0 * MSTAR**2 * q * q_prime


def dG_hh(I: float) -> float:
    f = F(I)
    return -MSTAR**2 * F_prime(I) / f**2


def christoffels(I: float) -> tuple[float, float, float]:
    g_ii = G_II(I)
    g_hh = G_hh(I)
    gamma_I_II = 0.5 * dG_II(I) / g_ii
    gamma_I_hh = -0.5 * dG_hh(I) / g_ii
    gamma_h_Ih = 0.5 * dG_hh(I) / g_hh
    return gamma_I_II, gamma_I_hh, gamma_h_Ih


def rho_E(state: np.ndarray) -> float:
    I, h, p_I, p_h = state
    return (
        0.5 * G_II(I) * p_I**2
        + 0.5 * G_hh(I) * p_h**2
        + V_E(I, h)
    )


def imbalance(state: np.ndarray) -> float:
    return rho_E(state) - LAMBDA_EFF


def rhs(_: float, state: np.ndarray) -> np.ndarray:
    I, h, p_I, p_h = state
    rho = rho_E(state)
    if rho < -1.0e-12:
        raise RuntimeError(f"Negative Friedmann energy encountered: {rho}")

    H = np.sqrt(max(rho, 0.0) / (3.0 * MSTAR**2))
    gamma_I_II, gamma_I_hh, gamma_h_Ih = christoffels(I)

    ddI = (
        -gamma_I_II * p_I**2
        -gamma_I_hh * p_h**2
        -3.0 * H * p_I
        -dV_dI(I, h) / G_II(I)
    )
    ddh = (
        -2.0 * gamma_h_Ih * p_I * p_h
        -3.0 * H * p_h
        -dV_dh(I, h) / G_hh(I)
    )
    return np.array([p_I, p_h, ddI, ddh], dtype=float)


def stationary_y_roots(h: float) -> np.ndarray:
    """
    Nonzero I-stationary points satisfy a cubic in y=(I-I0)^2.
    Negative or complex roots do not give real nonzero stationary points.
    """
    constant = M0_SQ - 4.0 * XI * (LAMBDA_I + V_h(h)) / MSTAR**2
    coefficients = np.array(
        [
            LAMBDA_6 * XI / (3.0 * MSTAR**2),
            LAMBDA_6,
            -M0_SQ * XI,
            constant,
        ],
        dtype=float,
    )
    return np.roots(coefficients)


def write_stationary_points() -> None:
    rows = []
    for h in (0.0, V, -V):
        roots = stationary_y_roots(h)
        rows.append(
            {
                "h": h,
                "stationary_I_center": I0,
                "cubic_y_root_1": roots[0],
                "cubic_y_root_2": roots[1],
                "cubic_y_root_3": roots[2],
                "positive_real_y_roots": sum(
                    abs(r.imag) < 1.0e-10 and r.real > 0.0 for r in roots
                ),
            }
        )

    path = OUT_DIR / "stabilized_stationary_points.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def integrate_cases():
    results = {}
    summary_rows = []

    for name, initial in CASES.items():
        initial_state = np.asarray(initial, dtype=float)
        solution = solve_ivp(
            rhs,
            (0.0, T_FINAL),
            initial_state,
            method="DOP853",
            rtol=RTOL,
            atol=ATOL,
            max_step=MAX_STEP,
        )
        if not solution.success:
            raise RuntimeError(f"{name}: {solution.message}")

        states = solution.y.T
        energies = np.asarray([rho_E(state) for state in states])
        imbalances = energies - LAMBDA_EFF
        max_energy_increase = float(np.max(np.diff(energies)))
        final = solution.y[:, -1]

        results[name] = {
            "solution": solution,
            "energy": energies,
            "imbalance": imbalances,
        }

        summary_rows.append(
            {
                "case": name,
                "I_initial": initial[0],
                "h_initial": initial[1],
                "I_dot_initial": initial[2],
                "h_dot_initial": initial[3],
                "I_final": final[0],
                "h_final": final[1],
                "I_dot_final": final[2],
                "h_dot_final": final[3],
                "rho_initial": energies[0],
                "rho_final": energies[-1],
                "D_initial": imbalances[0],
                "D_final": imbalances[-1],
                "max_stepwise_energy_increase": max_energy_increase,
                "solver_points": len(solution.t),
            }
        )

    path = OUT_DIR / "stabilized_trajectory_results.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    return results, summary_rows


def make_plots(results) -> None:
    plt.figure(figsize=(8, 5))
    for name, item in results.items():
        sol = item["solution"]
        plt.plot(sol.t, sol.y[0], label=name)
    plt.xlabel(r"$t_E$")
    plt.ylabel(r"$I(t_E)$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stabilized_I_trajectories.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for name, item in results.items():
        sol = item["solution"]
        plt.plot(sol.t, sol.y[1], label=name)
    plt.xlabel(r"$t_E$")
    plt.ylabel(r"$h(t_E)$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stabilized_h_trajectories.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for name, item in results.items():
        sol = item["solution"]
        D = np.maximum(item["imbalance"], 1.0e-30)
        plt.semilogy(sol.t, D, label=name)
    plt.xlabel(r"$t_E$")
    plt.ylabel(r"$\mathcal{D}_E$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stabilized_imbalance_decay.png", dpi=180)
    plt.close()


def main() -> None:
    if not (LAMBDA_6 > LAMBDA6_BOUND):
        raise RuntimeError(
            "lambda_6 does not satisfy the sufficient global bound."
        )
    if not (M_I_SQ > 0.0):
        raise RuntimeError("The local imbalance mass squared is not positive.")

    write_stationary_points()
    results, summary = integrate_cases()
    make_plots(results)

    print("lambda_eff =", LAMBDA_EFF)
    print("m_I^2 =", M_I_SQ)
    print("lambda_6 sufficient bound =", LAMBDA6_BOUND)
    print("lambda_6 used =", LAMBDA_6)
    print()
    for row in summary:
        print(
            row["case"],
            "->",
            f"I={row['I_final']:.6e},",
            f"h={row['h_final']:.6e},",
            f"D={row['D_final']:.6e},",
            f"max dE={row['max_stepwise_energy_increase']:.3e}",
        )


if __name__ == "__main__":
    main()
