"""Experiment 5: carrying-charge comparative statics and the interval of admissible charges (Section 7.1, Figure 2, Table 2).

Run: python -m exp.exp5
"""

import numpy as np
import pandas as pd

from src import config as c
from src.admissible import (
    carry_window,
    exit_derivative_formula,
    is_nondegenerate,
    lowest_entry_percentile,
    premium_range_for_charge,
)
from src.perpetual import calibrate_premium, min_carry_short, thresholds
from src.reporting import figure_path, save_metrics, save_table
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TP, GM, KP = c.CAL43_THETA_P, c.CAL43_GAMMA, c.CAL43_KAPPA_P
S = c.CAL43_S_BAR


def comparative_statics() -> tuple[pd.DataFrame, dict]:
    """Sweep c_m on the 3-point calibration: thresholds, percentiles, monotonicity and eq. (58)."""
    p = calibrate_premium(TP, GM, KP, c.DELTA, c.CAL43_PREMIUM_POINTS)
    rows = []
    for cm in np.arange(0.0, c.EXP5_CARRY_MAX_BP + 1e-9, c.EXP5_CARRY_GRID_BP):
        r = thresholds(p, -1, S, S, cm * 1e-4)
        rows.append({"c_m_bp": cm, "exit_case": r["exit_case"], "entry_case": r["entry_case"], "b": r["b"], "d": r["d"],
                     "exit_pct": 100 * r["exit_pct"], "entry_pct": 100 * r["entry_pct"],
                     "nondegenerate": is_nondegenerate(r, c.ETA)})
    df = pd.DataFrame(rows)
    fine = np.arange(100.0, 300.0 + 1e-9, 1.0)
    res = [thresholds(p, -1, S, S, x * 1e-4) for x in fine]
    b = np.array([np.nan if r["b"] is None else r["b"] for r in res])
    d = np.array([np.nan if r["d"] is None else r["d"] for r in res])
    ok = ~np.isnan(b) & ~np.isnan(d)
    first_exit = fine[~np.isnan(b)][0]
    lo, hi = carry_window(p, S, S, c.ETA, c.EXP5_FINE_GRID_BP, 600.0)
    cm_star = 1e4 * min_carry_short(p, S)
    just_above = thresholds(p, -1, S, S, (np.ceil(cm_star) + 0.5) * 1e-4)
    fd_b = np.gradient(b[ok], fine[ok] * 1e-4)
    fd_d = np.gradient(d[ok], fine[ok] * 1e-4)
    errs = []
    for x in (150.0, 200.0, 250.0):
        r = thresholds(p, -1, S, S, x * 1e-4)
        e = 1e-6
        fd = (thresholds(p, -1, S, S, x * 1e-4 + e)["b"] - thresholds(p, -1, S, S, x * 1e-4 - e)["b"]) / (2 * e)
        errs.append(abs(fd / exit_derivative_formula(p, r, S, x * 1e-4) - 1.0))
    m = {
        "kappa_Q_3pt": p.kappa_q, "theta_Q_3pt": p.theta_q, "lambda_3pt": p.lam,
        "c_m_star_bp": cm_star, "paper_c_m_star_bp": 117.0,
        "first_charge_with_exit_region_bp_1bp_grid": float(first_exit),
        "exit_threshold_variance_just_above_c_m_star": just_above["b"],
        "exit_vol_pct_just_above_c_m_star": 100 * float(np.sqrt(just_above["b"])),
        "exit_percentile_just_above_c_m_star": 100 * just_above["exit_pct"],
        "paper_exit_variance_just_above": 5e-4,
        "window_lower_bp": lo, "window_upper_bp": hi, "window_width_bp": hi - lo, "paper_window_width_bp": 94.0,
        "b_increasing_in_c_m": bool(np.all(fd_b > 0)), "d_increasing_in_c_m": bool(np.all(fd_d > 0)),
        "max_rel_error_eq58_vs_finite_difference": float(max(errs)),
        "d_greater_than_b_everywhere_with_exit_region": bool(np.all(d[ok] > b[ok])),
    }
    return df, m


def figure2_table() -> tuple[pd.DataFrame, dict]:
    """Figure 2: range of premia admitting a non-degenerate pair at each holding cost, and the window opening."""
    premia = np.round(np.arange(0.2, c.EXP5_PREMIUM_MAX + 1e-9, 0.01), 2)
    rows = []
    for cm in (0.0, 100.0, 200.0, 300.0, 400.0, 500.0):
        lo, hi = premium_range_for_charge(TP, GM, KP, c.DELTA, S, S, c.ETA, cm * 1e-4, premia)
        rows.append({"c_m_bp": cm, "premium_min_vol_pts": lo, "premium_max_vol_pts": hi})
    out = pd.DataFrame(rows)
    opening = {}
    for label, s_bar in (("flat_s_0.0020", S), ("s_over_delta_0.0040", S / c.DELTA)):
        grid = np.round(np.arange(0.5, 3.5 + 1e-9, 0.01), 2)
        first = float("nan")
        for pr in grid:
            p = calibrate_premium(TP, GM, KP, c.DELTA, float(pr))
            lo, hi = carry_window(p, s_bar, s_bar, c.ETA, c.EXP5_FINE_GRID_BP, 600.0)
            if not np.isnan(lo):
                first = float(pr)
                break
        p3 = calibrate_premium(TP, GM, KP, c.DELTA, 3.0)
        lo3, hi3 = carry_window(p3, s_bar, s_bar, c.ETA, c.EXP5_FINE_GRID_BP, 600.0)
        opening[f"window_opens_at_premium_{label}"] = first
        opening[f"window_width_bp_at_3pts_{label}"] = hi3 - lo3
    opening.update({"paper_opening_flat": 1.04, "paper_opening_s_over_delta": 2.03,
                    "paper_width_flat_bp": 94.0, "paper_width_s_over_delta_bp": 35.0})
    return out, opening


def table2() -> pd.DataFrame:
    """Table 2: lowest entry percentile per contract life under the exit-above-5th-percentile screen."""
    paper = {1.0: (6.6, 94.7, 27.02, 20.48), 0.5: (6.9, 95.4, 25.67, 21.64), 0.25: (6.3, 96.6, 24.75, 22.34),
             0.125: (5.5, 97.7, 24.15, 22.74), 0.0625: (13.9, 98.9, 23.80, 23.01), 0.03125: (13.8, 99.4, 23.54, 23.10)}
    rows = []
    for dl in c.EXP5_DELTAS:
        p = calibrate_premium(TP, GM, KP, dl, c.CAL43_PREMIUM_POINTS)
        best = lowest_entry_percentile(p, S, S, c.EXIT_PERCENTILE_FLOOR, c.EXP5_CARRY_GRID_BP, c.EXP5_CARRY_MAX_BP,
                                       c.EXP5_GRID_OFFSET_BP)
        eta_best = None
        for cm in np.arange(0.0, c.EXP5_CARRY_MAX_BP + 1e-9, c.EXP5_FINE_GRID_BP):
            r = thresholds(p, -1, S, S, cm * 1e-4)
            if is_nondegenerate(r, c.ETA) and (eta_best is None or r["entry_pct"] < eta_best):
                eta_best = r["entry_pct"]
        pe = paper[dl]
        rows.append({"delta": dl, "expected_life_years": 1 / dl, "kappa_Q": p.kappa_q, "theta_Q": p.theta_q,
                     "c_m_bp": best["c_m_bp"], "exit_pct": 100 * best["exit_pct"], "paper_exit_pct": pe[0],
                     "entry_pct": 100 * best["entry_pct"], "paper_entry_pct": pe[1],
                     "entry_rate_pct": 100 * best["entry_rate"], "paper_entry_rate_pct": pe[2],
                     "exit_rate_pct": 100 * best["exit_rate"], "paper_exit_rate_pct": pe[3],
                     "entry_pct_under_eta_screen": 100 * eta_best})
    return pd.DataFrame(rows)


def plot_comparative_statics(df: pd.DataFrame) -> None:
    """Thresholds (as stationary percentiles) against the carrying charge."""
    d = df.dropna(subset=["b", "d"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(d["c_m_bp"], d["exit_pct"], label="unwind threshold b*")
    ax.plot(d["c_m_bp"], d["entry_pct"], label="entry threshold d*")
    ax.set_xlabel("carrying charge c_m (bp of variance per year)")
    ax.set_ylabel("stationary percentile of threshold (%)")
    ax.set_title("Thresholds rise together with c_m (3-point premium)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path("exp5_thresholds_vs_charge"), dpi=130)
    plt.close(fig)


def main() -> None:
    df, m = comparative_statics()
    save_table(df, "exp5_charge_sweep")
    plot_comparative_statics(df)
    f2, opening = figure2_table()
    save_table(f2, "exp5_figure2_premium_ranges")
    t2 = table2()
    save_table(t2, "exp5_table2")
    m.update(opening)
    m["table2_entry_pct_min"] = float(t2["entry_pct"].min())
    save_metrics(m, "exp5_metrics")
    pd.set_option("display.width", 250)
    print(df.to_string())
    print(f2.to_string())
    print(t2.to_string())
    print(m)


if __name__ == "__main__":
    main()
