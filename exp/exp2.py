"""Experiment 2: carry identity and exercise geometry of the dated variance swap under P.

Verifies Proposition 3.1 (accrued variance separates), Proposition 4.1 (carry identity), Definition 4.2 and
Proposition 4.3 (myopic level, containment) and the four regimes of Table 1.

Run: python -m exp.exp2
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import simulate_cir
from src import config as c
from src.dated import (
    boundary_curve,
    carry,
    carry_finite_difference,
    evaluate_boundary_policy,
    g_q,
    myopic_level,
    regime,
    solve_dated_unwind,
    symbolic_carry_residual,
)
from src.reporting import save_metrics, save_table


def check_identities() -> dict:
    """Symbolic and finite-difference checks of Proposition 4.1, myopic level and strike independence."""
    t = np.linspace(0.02, 0.98, 25)[:, None]
    v = np.linspace(0.005, 0.2, 30)[None, :]
    worst_fd = 0.0
    strike_spread = 0.0
    for eps in (1, -1):
        for lam in (-0.15, 0.15):
            fd = carry_finite_difference(t, v, eps, lam, c.SPREAD_S, c.CARRY_SHORT, c.SIGMA2_STRIKE)
            worst_fd = max(worst_fd, float(np.max(np.abs(fd - carry(t, v, eps, lam, c.SPREAD_S, c.CARRY_SHORT, c.KAPPA_Q, c.T_MATURITY)))))
            fds = [carry_finite_difference(t, v, eps, lam, c.SPREAD_S, c.CARRY_SHORT, s2) for s2 in (0.03, 0.0436, 0.06)]
            strike_spread = max(strike_spread, float(np.max(np.abs(fds[0] - fds[2]))))
    worst_vc = 0.0
    for eps, lam in ((1, -0.15), (-1, -0.15), (1, 0.15), (-1, 0.15)):
        tt = np.linspace(0.0, 0.95, 20)
        vc = myopic_level(tt, eps, lam, c.SPREAD_S, 0.0, c.KAPPA_Q, c.T_MATURITY)
        worst_vc = max(worst_vc, float(np.max(np.abs(carry(tt, vc, eps, lam, c.SPREAD_S, 0.0, c.KAPPA_Q, c.T_MATURITY)))))
    return {
        "symbolic_residual": str(symbolic_carry_residual()),
        "max_abs_fd_minus_closed_form": worst_fd,
        "max_abs_carry_at_myopic_level": worst_vc,
        "max_abs_carry_change_across_strikes": strike_spread,
    }


def regime_table() -> pd.DataFrame:
    """Solve (20) for the eight (eps, sign lambda, c_m) combinations and compare with Table 1 and Proposition 4.3."""
    rows = []
    t_probe = (0.0, 0.2, 0.4, 0.6)
    for eps in (1, -1):
        for lam in (-0.15, 0.15):
            for c_m in (0.0, c.CARRY_SHORT):
                sol = solve_dated_unwind(eps, lam, c.SPREAD_S, c_m, c.EXP2_NV, c.EXP2_NT, c.EXP2_VMAX)
                v, t, ex = sol["v"], sol["t"], sol["ex"]
                a_phi = carry(t[:, None], v[None, :], eps, lam, c.SPREAD_S, c_m, c.KAPPA_Q, c.T_MATURITY)
                theory = regime(eps, lam, c.SPREAD_S, c_m)
                interior = np.zeros_like(ex)
                interior[:-1, 1:-1] = True
                viol = ex & (a_phi > 1e-9) & interior  # exercise where the carry is positive would break Prop. 4.3
                ex0 = ex[0]
                if ex0.all():
                    side = "all"
                elif not ex0.any():
                    side = "none"
                else:
                    idx = np.where(ex0)[0]
                    side = "lower" if idx.min() == 0 else "upper"
                rows.append(
                    {
                        "eps": eps,
                        "lambda": lam,
                        "c_m": c_m,
                        "eps_lambda_sign": int(np.sign(eps * lam)),
                        "s_minus_c_m_sign": int(np.sign(c.SPREAD_S - c_m)),
                        "carry_negative_everywhere": bool((a_phi[:-1, 1:] < 0).all()),
                        "carry_positive_everywhere": bool((a_phi[:-1, 1:] > 0).all()),
                        "theory_exercise_side": theory["exercise_side"],
                        "numerical_exercise_side_t0": side,
                        "immediate_stop_numerical": bool(ex0.all()),
                        "theory_immediate": theory["immediate"],
                        "containment_violations": int(viol.sum()),
                        "max_value_u0": float(sol["u"][0].max()),
                    }
                )
    del t_probe
    return pd.DataFrame(rows)


def boundary_vs_myopic() -> pd.DataFrame:
    """Free boundary b_T(t) against v_c(t) for the long (c_m = 0) and short (c_m = 0.004) panels."""
    rows = []
    for name, eps, c_m in (("long", 1, c.CARRY_LONG), ("short", -1, c.CARRY_SHORT)):
        sol = solve_dated_unwind(eps, c.LAMBDA, c.SPREAD_S, c_m, c.EXP2_NV, c.EXP2_NT, c.EXP2_VMAX)
        b = boundary_curve(sol, eps, c.LAMBDA)
        for tt in (0.0, 0.2, 0.4, 0.6, 0.8):
            i = int(round(tt / c.T_MATURITY * c.EXP2_NT))
            vc = float(myopic_level(sol["t"][i], eps, c.LAMBDA, c.SPREAD_S, c_m, c.KAPPA_Q, c.T_MATURITY))
            ok = bool(b[i] <= vc + sol["v"][1]) if eps * c.LAMBDA > 0 else bool(b[i] >= vc - sol["v"][1])
            rows.append({"position": name, "t": tt, "b_T": b[i], "v_c": vc, "containment_holds": ok, "g_Q": float(g_q(tt, c.KAPPA_Q, c.T_MATURITY))})
    return pd.DataFrame(rows)


def accrued_variance_independence() -> pd.DataFrame:
    """Proposition 3.1: the best boundary shift in objective (15) does not depend on the accrued variance A_0.

    Paths of v under P are simulated once (common random numbers); for each initial A_0 the objective (15) is
    evaluated for the rules 'unwind when v crosses k * b_T(t)' with the PDE boundary b_T of the (t, v) problem.
    """
    rows = []
    n_steps = 200
    dt = c.T_MATURITY / n_steps
    t_grid = np.linspace(0.0, c.T_MATURITY, n_steps + 1)
    kappa_p = c.KAPPA_Q - c.LAMBDA
    theta_p = c.KAPPA_Q * c.THETA_Q / kappa_p
    for name, eps, c_m in (("long", 1, c.CARRY_LONG), ("short", -1, c.CARRY_SHORT)):
        sol = solve_dated_unwind(eps, c.LAMBDA, c.SPREAD_S, c_m, c.EXP2_NV, c.EXP2_NT, c.EXP2_VMAX)
        bound_coarse = boundary_curve(sol, eps, c.LAMBDA)
        bound = np.interp(t_grid, sol["t"], np.nan_to_num(bound_coarse, nan=-1.0))
        bound = np.where(bound < 0, np.nan, bound)
        rng = np.random.default_rng(c.EXP1_SEED)
        v, _ = simulate_cir(theta_p, kappa_p, theta_p, c.GAMMA, dt, n_steps, c.EXP2_AB_PATHS, rng)
        shifts = np.linspace(0.6, 1.4, 17)
        for a0 in (0.0, 0.05, 0.10):
            vals = np.array(
                [evaluate_boundary_policy(v, dt, t_grid, bound, k, eps, c.LAMBDA, c.SPREAD_S, c_m, a0) for k in shifts]
            )
            rows.append(
                {
                    "position": name,
                    "A_0": a0,
                    "best_shift": float(shifts[vals.argmax()]),
                    "value_at_shift_1": float(vals[8]),
                    "value_minus_eps_A0": float(vals[8] - eps * a0),
                    "max_value_minus_eps_A0": float(vals.max() - eps * a0),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ident = check_identities()
    regimes = regime_table()
    bnd = boundary_vs_myopic()
    ab = accrued_variance_independence()
    save_table(regimes, "exp2_regimes")
    save_table(bnd, "exp2_boundary_vs_myopic")
    save_table(ab, "exp2_accrued_variance_independence")
    save_metrics(ident, "exp2_identities")
    for df in (regimes, bnd, ab):
        print(df.to_string())
    print(ident)


if __name__ == "__main__":
    main()
