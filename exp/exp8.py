"""Experiment 8: dated variance swap unwind problem, free boundary b_T(t) from the variational inequality (Section 8.3, Figure 3).

Run: python -m exp.exp8
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import config as c
from src.dated import boundary_curve, fair_strike, g_q, myopic_level, solve_dated_unwind
from src.pde import boundary_from_set
from src.perpetual import Heston, stationary_cdf
from src.reporting import figure_path, save_metrics, save_table

LONG, SHORT = +1, -1
PANELS = {"long (eps*lambda<0, c_m=0)": (LONG, c.CARRY_LONG), "short (eps*lambda>0, c_m=0.004)": (SHORT, c.CARRY_SHORT)}
PAPER_FIG3 = {
    "long (eps*lambda<0, c_m=0)": {0.0: 23.7, 0.2: 24.7, 0.4: 26.4, 0.6: 29.8, 0.7: 33.0, 0.8: 38.8},
    "short (eps*lambda>0, c_m=0.004)": {0.0: 17.5, 0.2: 17.5, 0.4: 18.2, 0.6: 20.5, 0.7: 23.0, 0.8: 27.0},
}
PAPER_MYOPIC = {0.0: 19.8, 0.8: 27.0}


def strike_vol_pct(t: float, v, kq: float = c.KAPPA_Q, tq: float = c.THETA_Q) -> np.ndarray:
    """Fair variance strike xi(t, v) quoted as volatility per cent (Section 8.3)."""
    return 100.0 * np.sqrt(fair_strike(t, v, kq, tq, c.T_MATURITY))


def solve(eps: int, lam: float, c_m: float, n_v: int, n_t: int, v_max: float = c.EXP8_VMAX, **kw) -> dict:
    """Dated unwind problem (61) at the base parameters with the given grid."""
    return solve_dated_unwind(eps, lam, c.SPREAD_S, c_m, n_v, n_t, v_max, **kw)


def stationary_law(sol: dict) -> Heston:
    """Stationary law of v under P for the solved calibration (delta is irrelevant for the law)."""
    return Heston(c.KAPPA_Q, c.THETA_Q, sol["kappa_p"], sol["theta_p"], c.GAMMA, c.DELTA)


def boundary_at(sol: dict, eps: int, lam: float, t: float) -> float:
    """Free boundary in variance at time t (nearest node)."""
    i = int(round(t / c.T_MATURITY * (len(sol["t"]) - 1)))
    return float(boundary_curve(sol, eps, lam)[i])


def figure3(n_v: int, n_t: int) -> tuple[pd.DataFrame, dict]:
    """Free boundary b_T(t) and myopic level v_c(t) quoted as strikes, for the long and the short panels."""
    rows, sols = [], {}
    for label, (eps, c_m) in PANELS.items():
        sol = solve(eps, c.LAMBDA, c_m, n_v, n_t)
        sols[label] = sol
        bc = boundary_curve(sol, eps, c.LAMBDA)
        for t, paper in PAPER_FIG3[label].items():
            i = int(round(t * n_t))
            vc = float(myopic_level(sol["t"][i], eps, c.LAMBDA, c.SPREAD_S, c_m, c.KAPPA_Q, c.T_MATURITY))
            rows.append({"panel": label, "t": t, "b_T_variance": bc[i], "b_T_strike_vol_pct": float(strike_vol_pct(t, bc[i])),
                         "paper_b_T_strike_vol_pct": paper, "myopic_variance": vc,
                         "myopic_strike_vol_pct": float(strike_vol_pct(t, vc)),
                         "paper_myopic_strike_vol_pct": PAPER_MYOPIC.get(t, np.nan)})
    return pd.DataFrame(rows), sols


def plot_figure3(sols: dict) -> None:
    """Free boundary and myopic level quoted as strikes, one panel per position (static figure)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (label, sol) in zip(axes, sols.items()):
        eps, c_m = PANELS[label]
        t = sol["t"][:-1]
        bc = boundary_curve(sol, eps, c.LAMBDA)[:-1]
        vc = myopic_level(t, eps, c.LAMBDA, c.SPREAD_S, c_m, c.KAPPA_Q, c.T_MATURITY)
        ax.plot(t, strike_vol_pct(t, bc), label="free boundary $b_T(t)$")
        ax.plot(t, strike_vol_pct(t, vc), "--", label="myopic level $v_c(t)$")
        ax.axhline(100 * np.sqrt(c.SIGMA2_STRIKE), color="gray", lw=0.8, label="strike $\\Sigma$")
        ax.set_ylim(15, 60)
        ax.set_title(label)
        ax.set_xlabel("time t (years)")
    axes[0].set_ylabel("fair strike (volatility %)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(figure_path("exp8_figure3_free_boundary"), dpi=130)
    plt.close(fig)


def refinement_study(label: str) -> list[dict]:
    """b_T(0) and its quoted strike at the coarse and fine grids, and at larger truncation levels."""
    eps, c_m = PANELS[label]
    out = []
    configs = [("coarse", c.EXP8_NV, c.EXP8_NT, c.EXP8_VMAX), ("fine", c.EXP8_NV_FINE, c.EXP8_NT_FINE, c.EXP8_VMAX),
               ("coarse, v_max x1.5", int(1.5 * c.EXP8_NV), c.EXP8_NT, 1.5 * c.EXP8_VMAX),
               ("fine, v_max x1.5", int(1.5 * c.EXP8_NV_FINE), c.EXP8_NT_FINE, 1.5 * c.EXP8_VMAX)]
    for name, nv, nt, vm in configs:
        sol = solve(eps, c.LAMBDA, c_m, nv, nt, vm, keep_all=True)
        b0 = boundary_at(sol, eps, c.LAMBDA, 0.0)
        out.append({"panel": label, "grid": name, "n_v": nv, "n_t": nt, "v_max": vm, "dv": vm / nv, "b_T0_variance": b0,
                    "b_T0_strike_vol_pct": float(strike_vol_pct(0.0, b0)),
                    "inception_percentile": 100 * float(stationary_cdf(stationary_law(sol), b0))})
    return out


def option_value_vol_points(eps: int, lam: float, c_m: float, b0: float) -> float:
    """Option value of waiting at inception in volatility points: the distance between the free boundary b_T(0) and the myopic
    level v_c(0) (positive when the boundary lies on the waiting side of v_c), both quoted as fair strikes xi(0, .) (the gap between the optimal trigger and the no-waiting trigger)."""
    vc = float(myopic_level(0.0, eps, lam, c.SPREAD_S, c_m, c.KAPPA_Q, c.T_MATURITY))
    sign = 1.0 if eps == LONG else -1.0
    return float(sign * (strike_vol_pct(0.0, b0) - strike_vol_pct(0.0, vc)))


def lambda_sweep() -> pd.DataFrame:
    """Premium sensitivity: inception trigger and option value of waiting as |lambda| varies, long and short."""
    rows = []
    for lam_abs in c.EXP8_LAMBDAS:
        row = {"abs_lambda": lam_abs}
        for name, eps, c_m in (("long", LONG, c.CARRY_LONG), ("short", SHORT, c.CARRY_SHORT)):
            sol = solve(eps, -lam_abs, c_m, c.EXP8_NV_SWEEP, c.EXP8_NT_SWEEP, keep_all=False)
            ex0, u0 = sol["ex"], sol["u"]
            v = sol["v"]
            b0 = boundary_from_row(v, u0, ex0, eps)
            row[f"{name}_inception_trigger_strike_vol_pct"] = float(strike_vol_pct(0.0, b0)) if np.isfinite(b0) else np.nan
            v0 = sol["theta_p"]
            row[f"{name}_exercise_region_at_v0"] = bool(np.interp(v0, v, ex0.astype(float)) > 0.5)
            row[f"{name}_option_value_vol_points"] = option_value_vol_points(eps, -lam_abs, c_m, b0) if np.isfinite(b0) else np.nan
            row[f"{name}_exercise_region_empty_at_inception"] = bool(not ex0.any())
        rows.append(row)
    return pd.DataFrame(rows)


def boundary_from_row(v: np.ndarray, u: np.ndarray, ex: np.ndarray, eps: int) -> float:
    """Free boundary of one time slice (lower exercise set for the short, upper for the long)."""
    return boundary_from_set(v, u, ex, "lower" if eps == SHORT else "upper")


def near_maturity(sols: dict) -> dict:
    """Near-maturity behaviour: gap b_T/v_c -> 1 for the short; long boundary and myopic level diverge like 1/g_Q(t)."""
    out = {}
    for label, sol in sols.items():
        eps, c_m = PANELS[label]
        bc = boundary_curve(sol, eps, c.LAMBDA)
        t = sol["t"]
        vc = myopic_level(t[:-1], eps, c.LAMBDA, c.SPREAD_S, c_m, c.KAPPA_Q, c.T_MATURITY)
        key = "short" if eps == SHORT else "long"
        for frac in (0.9, 0.95, 0.99):
            i = int(round(frac * (len(t) - 1)))
            out[f"{key}_b_over_vc_at_t_{frac}"] = float(bc[i] / vc[i]) if np.isfinite(bc[i]) else float("nan")
        i = int(round(0.99 * (len(t) - 1)))
        out[f"{key}_vc_times_g_Q_at_t_0.99"] = float(vc[i] * g_q(t[i], c.KAPPA_Q, c.T_MATURITY))
    return out


def main() -> None:
    table, sols = figure3(c.EXP8_NV_FINE, c.EXP8_NT_FINE)
    save_table(table, "exp8_figure3_boundary")
    plot_figure3(sols)
    ref = pd.DataFrame([r for label in PANELS for r in refinement_study(label)])
    save_table(ref, "exp8_refinement")
    sweep = lambda_sweep()
    save_table(sweep, "exp8_lambda_sweep")
    metrics = near_maturity(sols)
    for label in PANELS:
        r = ref[(ref["panel"] == label)]
        co, fi = r[r["grid"] == "coarse"].iloc[0], r[r["grid"] == "fine"].iloc[0]
        key = "long" if "long" in label else "short"
        metrics[f"{key}_b0_shift_coarse_to_fine_variance"] = float(abs(co["b_T0_variance"] - fi["b_T0_variance"]))
        metrics[f"{key}_coarse_grid_spacing"] = float(co["dv"])
        metrics[f"{key}_strike_shift_coarse_to_fine_vol_pts"] = float(abs(co["b_T0_strike_vol_pct"] - fi["b_T0_strike_vol_pct"]))
        tr = r[r["grid"] == "fine, v_max x1.5"].iloc[0]
        metrics[f"{key}_strike_shift_truncation_vol_pts"] = float(abs(tr["b_T0_strike_vol_pct"] - fi["b_T0_strike_vol_pct"]))
        metrics[f"{key}_inception_percentile_fine"] = float(fi["inception_percentile"])
    save_metrics(metrics, "exp8_metrics")
    pd.set_option("display.width", 250)
    print(table.to_string())
    print(ref.to_string())
    print(sweep.to_string())
    print(metrics)


if __name__ == "__main__":
    main()
