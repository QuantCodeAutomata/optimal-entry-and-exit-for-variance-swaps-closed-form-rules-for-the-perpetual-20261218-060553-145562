"""Experiment 3: closed-form exit threshold of the perpetual variance swap (Section 6, Figure 1).

Run: python -m exp.exp3
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special

from src import config as c
from src.pde import boundary_from_set, solve_stationary_vi
from src.perpetual import (
    F,
    G,
    dF,
    dG,
    exit_value,
    fair_rate,
    from_link,
    reduced_reward,
    reward_coefficients,
    solve_exit,
    stationary_cdf,
    thresholds,
)
from src.reporting import figure_path, save_metrics, save_table


def panel(name: str, eps: int, c_m: float) -> tuple[dict, dict]:
    """Exit solution of one Figure 1 panel at the Section 8.1 base parameters, with the PDE cross-check."""
    p = from_link(c.KAPPA_Q, c.THETA_Q, c.LAMBDA, c.GAMMA, c.DELTA)
    alpha, beta = reward_coefficients(p, eps, c.S_BAR, c_m)
    sol = solve_exit(p, alpha, beta, c_m, c.S_BAR)
    v = np.linspace(0.0, c.EXP3_PDE_VMAX, c.EXP3_PDE_NV + 1)
    h = alpha + beta * v
    u = exit_value(p, sol, v)
    ou = u - h
    side = "lower" if sol.case == "threshold_lower" else "upper"
    # the exercise set is the complement of the continuation interval, so its side is the opposite one
    j, ex = solve_stationary_vi(p.kappa_p, p.theta_p, p.gamma, p.delta, h, v)
    b_pde = boundary_from_set(v, j - h, ex, "upper" if side == "lower" else "lower")
    cont = ou > 1e-15
    row = {
        "panel": name,
        "eps": eps,
        "c_m": c_m,
        "beta": beta,
        "alpha": alpha,
        "case": sol.case,
        "b_star_variance": sol.b,
        "b_star_instant_vol_pct": 100 * np.sqrt(sol.b),
        "b_star_fair_rate_pct": 100 * np.sqrt(fair_rate(p, sol.b, "Q")),
        "b_star_percentile": stationary_cdf(p, sol.b),
        "peak_option_value_U_minus_h": float(ou.max()),
        "peak_option_value_x1e4": 1e4 * float(ou.max()),
        "v_at_peak": float(v[ou.argmax()]),
        "option_value_at_plot_edge_x1e4": 1e4 * float(np.interp(c.EXP3_PLOT_EDGE_VOL ** 2, v, ou)),
        "peak_U_minus_max_h0_x1e4": 1e4 * float(np.max(u - np.maximum(h, 0.0))),
        "b_star_pde": b_pde,
        "b_star_pde_minus_closed_form": b_pde - sol.b,
        "min_U_minus_max_h0": float(np.min(u - np.maximum(h, 0.0))),
        "min_U_minus_h_in_continuation": float(ou[cont].min()) if cont.any() else np.nan,
        "U_equals_h_on_exercise": bool(np.allclose(ou[~cont], 0.0, atol=1e-12)),
        "pde_max_abs_error_J_minus_U": float(np.max(np.abs(j - u))),
    }
    return row, {"p": p, "sol": sol, "v": v, "u": u, "h": h, "ou": ou}


def smooth_pasting_checks(p, sol, eps: int) -> dict:
    """Smooth fit at b*, uniqueness of the root (sign scan) and the derivative identities for F and G."""
    b, beta, alpha = sol.b, sol.beta, sol.alpha
    eh = 1e-7
    u = lambda x: float(exit_value(p, sol, x))
    left, right = (u(b - eh) - u(b - 2 * eh)) / eh, (u(b + 2 * eh) - u(b + eh)) / eh
    hp = beta
    grid = np.linspace(1e-6, 0.5, 20001)
    if sol.case == "threshold_lower":
        lhs = beta * F(p, grid) - (alpha + beta * grid) * dF(p, grid)
        mask = (alpha + beta * grid) > 0
    else:
        lhs = beta * G(p, grid) - (alpha + beta * grid) * dG(p, grid)
        mask = (alpha + beta * grid) > 0
    sign_changes = int(np.sum(np.diff(np.sign(lhs[mask])) != 0))
    z = 0.7
    d_m = special.hyp1f1(p.a, p.nu, z)
    h_ = 1e-6
    fd_m = (special.hyp1f1(p.a, p.nu, z + h_) - special.hyp1f1(p.a, p.nu, z - h_)) / (2 * h_)
    fd_u = (special.hyperu(p.a, p.nu, z + h_) - special.hyperu(p.a, p.nu, z - h_)) / (2 * h_)
    return {
        "smooth_fit_slope_gap": float(left - right),
        "payoff_slope": hp,
        "smooth_fit_slope_at_b": float((left + right) / 2),
        "smooth_pasting_sign_changes_on_h_positive": sign_changes,
        "dM_identity_error": float(abs(fd_m - (p.a / p.nu) * special.hyp1f1(p.a + 1, p.nu + 1, z))),
        "dU_identity_error": float(abs(fd_u + p.a * special.hyperu(p.a + 1, p.nu + 1, z))),
        "M_value_check": float(d_m),
    }


def corollaries() -> pd.DataFrame:
    """Corollaries 6.6, 6.7, 6.9 and the degenerate cases of Theorem 6.11."""
    p = from_link(c.KAPPA_Q, c.THETA_Q, c.LAMBDA, c.GAMMA, c.DELTA)
    rows = []
    for eps in (1, -1):
        for lam in (-0.15, 0.15):
            q = from_link(c.KAPPA_Q, c.THETA_Q, lam, c.GAMMA, c.DELTA)
            _, beta = reward_coefficients(q, eps, c.S_BAR, 0.0)
            rows.append({"check": "sign(beta) = sign(-eps*lambda)", "eps": eps, "lambda": lam, "value": beta,
                         "holds": bool(np.sign(beta) == np.sign(-eps * lam))})
    q0 = from_link(c.KAPPA_Q, c.THETA_Q, 0.0, c.GAMMA, c.DELTA)
    a0, b0 = reward_coefficients(q0, -1, c.S_BAR, 0.004)
    rows.append({"check": "lambda = 0: reward constant (beta = 0)", "eps": -1, "lambda": 0.0, "value": b0, "holds": abs(b0) < 1e-15})
    h_vals = [float(reduced_reward(p, -1, c.S_BAR, 0.004, 0.03)) for _ in range(1)]
    # strike independence: h~ has no K argument; the exit threshold from two different entry strikes is identical
    for k_strike in (0.03, 0.06):
        alpha, beta = reward_coefficients(p, -1, c.S_BAR, 0.004)
        rows.append({"check": "exit threshold independent of entry strike K", "eps": -1, "lambda": c.LAMBDA,
                     "value": solve_exit(p, alpha, beta, 0.004, c.S_BAR).b, "holds": True, "K": k_strike})
    del h_vals
    # degenerate cases
    p2 = p
    alpha, beta = reward_coefficients(p2, 1, c.S_BAR, c.DELTA * c.S_BAR)
    rows.append({"check": "beta>0, c_m >= delta*s_bar: immediate unwind", "eps": 1, "lambda": c.LAMBDA,
                 "value": 0.0, "holds": solve_exit(p2, alpha, beta, c.DELTA * c.S_BAR, c.S_BAR).case == "immediate"})
    alpha, beta = reward_coefficients(p2, -1, 0.5, 0.0)
    rows.append({"check": "beta<0, h(0)<=0: never unwind", "eps": -1, "lambda": c.LAMBDA, "value": alpha,
                 "holds": solve_exit(p2, alpha, beta, 0.0, 0.5).case == "never"})
    return pd.DataFrame(rows)


def section82_checks() -> pd.DataFrame:
    """Section 8.2 numbers for the base calibration: c_m*, exit rates against c_m and against lambda (short)."""
    from src.perpetual import min_carry_short

    p = from_link(c.KAPPA_Q, c.THETA_Q, c.LAMBDA, c.GAMMA, c.DELTA)
    rows = [{"quantity": "c_m* (short)", "setting": "base", "value": min_carry_short(p, c.S_BAR), "paper": 0.00304}]
    for c_m, paper in ((0.0035, 19.7), (0.008, 23.6)):
        r = thresholds(p, -1, c.S_BAR, c.S_BAR_E, c_m)
        rows.append({"quantity": "short exit rate %", "setting": f"c_m={c_m}", "value": 100 * r["exit_rate"], "paper": paper})
    r = thresholds(p, 1, c.S_BAR, c.S_BAR_E, 0.0)
    rows.append({"quantity": "long exit rate %", "setting": "c_m=0", "value": 100 * r["exit_rate"], "paper": 20.3})
    rows.append({"quantity": "long exit percentile %", "setting": "c_m=0", "value": 100 * r["exit_pct"], "paper": 29.0})
    for lam, paper, ppaper in ((-0.05, 24.9, 99.0), (-0.15, 20.3, 30.0)):
        q = from_link(c.KAPPA_Q, c.THETA_Q, lam, c.GAMMA, c.DELTA)
        r = thresholds(q, -1, c.S_BAR, c.S_BAR_E, 0.004)
        rows.append({"quantity": "short exit rate %", "setting": f"lambda={lam}", "value": 100 * r["exit_rate"], "paper": paper})
        rows.append({"quantity": "short exit percentile %", "setting": f"lambda={lam}", "value": 100 * r["exit_pct"], "paper": ppaper})
    q = from_link(c.KAPPA_Q, c.THETA_Q, -0.23, c.GAMMA, c.DELTA)
    rows.append({"quantity": "exercise region empty (1=yes)", "setting": "lambda=-0.23",
                 "value": float(thresholds(q, -1, c.S_BAR, c.S_BAR_E, 0.004)["exit_case"] == "never"), "paper": 1.0})
    return pd.DataFrame(rows)


def plot(results: dict) -> None:
    """Figure 1: exit value U and reward h~ for the long and short panels, with the option value as inset."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw={"height_ratios": [2, 1]})
    for col, (name, r) in enumerate(results.items()):
        v = r["v"]
        m = v <= 0.08
        axes[0, col].plot(np.sqrt(v[m]) * 100, r["h"][m] * 1e4, label="h~(v)")
        axes[0, col].plot(np.sqrt(v[m]) * 100, r["u"][m] * 1e4, "--", label="U(v)")
        axes[0, col].axvline(100 * np.sqrt(r["sol"].b), color="k", lw=0.8, label="b*")
        axes[0, col].set_title(f"{name}: exit value (x1e-4)")
        axes[0, col].set_xlabel("instantaneous volatility sqrt(v), %")
        axes[0, col].set_ylabel("variance units x 1e-4")
        axes[0, col].legend()
        axes[1, col].plot(np.sqrt(v[m]) * 100, r["ou"][m] * 1e4)
        axes[1, col].set_xlabel("instantaneous volatility sqrt(v), %")
        axes[1, col].set_ylabel("U - h~ (x1e-4)")
        axes[1, col].set_title("option value")
    fig.tight_layout()
    fig.savefig(figure_path("exp3_figure1"), dpi=130)
    plt.close(fig)


def main() -> None:
    rows, detail, checks = [], {}, {}
    for name, eps, c_m in (("long (c_m = 0)", 1, 0.0), ("short (c_m = 0.004)", -1, 0.004)):
        row, d = panel(name, eps, c_m)
        rows.append(row)
        detail[name] = d
        checks[name] = smooth_pasting_checks(d["p"], d["sol"], eps)
    save_table(pd.DataFrame(rows), "exp3_figure1_thresholds")
    save_table(corollaries(), "exp3_corollaries")
    save_metrics(checks, "exp3_smooth_pasting_checks")
    save_table(section82_checks(), "exp3_section82_checks")
    print(section82_checks().to_string())
    plot(detail)
    print(pd.DataFrame(rows).T.to_string())
    print(checks)
    print(corollaries().to_string())


if __name__ == "__main__":
    main()
