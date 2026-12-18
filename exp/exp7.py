"""Experiment 7: opportunity cost of idle capital (Proposition 7.14, Table 3).

Run: python -m exp.exp7
"""

import numpy as np
import pandas as pd

from src import config as c
from src.pde import boundary_from_set, solve_stationary_vi
from src.perpetual import from_link, min_carry_short, premium_D, premium_points, thresholds
from src.reporting import save_metrics, save_table

PAPER_TABLE3 = {  # c_0 (bp): (entry rate %, entry pct, unwind rate %, unwind pct); None = never / at once
    0.0: (22.62, 94.8, 18.20, 12.4), 10.0: (22.29, 93.0, 17.89, 5.5), 20.0: (21.90, 90.4, 17.52, 0.7),
    25.0: (21.66, 88.4, None, None), 50.0: (20.44, 71.7, None, None), 75.0: (19.36, 46.2, None, None),
    100.0: (18.39, 17.6, None, None), 130.0: (None, None, None, None),
}
VI_DV = 2e-4  # grid spacing of the explicit idle-charge solve, variance units (paper does not specify)
VI_VMAX = 0.4  # truncation of the explicit solve, variance units (paper does not specify)
EPS = -1  # the short position


def calibration82():
    """Section 8.2 calibration: kappa_Q = 1.0, theta_Q = 0.045, gamma = 0.20, lambda = -0.6."""
    return from_link(c.CAL82_KAPPA_Q, c.CAL82_THETA_Q, c.CAL82_LAMBDA, c.CAL82_GAMMA, c.DELTA)


def table3(p) -> pd.DataFrame:
    """Entry and unwind thresholds (perpetual fair rates and stationary percentiles) for each idle charge."""
    rows = []
    for c0 in c.EXP7_IDLE_BP:
        r = thresholds(p, EPS, c.S_BAR, c.S_BAR_E, c.CAL82_CARRY, c0=c0 * 1e-4)
        pe = PAPER_TABLE3[c0]
        rows.append({"c0_bp": c0, "exit_case": r["exit_case"], "entry_case": r["entry_case"],
                     "entry_rate_pct": 100 * r["entry_rate"], "paper_entry_rate_pct": pe[0],
                     "entry_pct": 100 * r["entry_pct"], "paper_entry_pct": pe[1],
                     "unwind_rate_pct": 100 * r["exit_rate"], "paper_unwind_rate_pct": pe[2],
                     "unwind_pct": 100 * r["exit_pct"], "paper_unwind_pct": pe[3]})
    return pd.DataFrame(rows)


def explicit_idle_thresholds(p, c0: float, c_m: float) -> dict:
    """Entry and unwind thresholds from the explicit idle-charge problem, solved as two stacked variational inequalities.

    Holding: W = U_c - eps D - c_m/delta with U_c = sup_tau E[e^{-delta tau} h(v_tau)], h = eps D - s_bar - c0/delta + c_m/delta
    (the idle perpetuity c0/delta is paid from the unwind time on). Waiting: J = sup_zeta E[-c0 int_0^zeta e^{-delta u} du +
    e^{-delta zeta}(W - s_bar_e)], i.e. min{-L J + delta J + c0, J - (W - s_bar_e)} = 0 (eq. 42 with a running idle cost).
    """
    v = np.arange(0.0, VI_VMAX + 0.5 * VI_DV, VI_DV)
    h = EPS * premium_D(p, v) - c.S_BAR - c0 / p.delta + c_m / p.delta
    u, ex_u = solve_stationary_vi(p.kappa_p, p.theta_p, p.gamma, p.delta, h, v)
    b = boundary_from_set(v, u - h, ex_u, "lower" if ex_u[0] else "upper") if ex_u.any() else float("nan")
    w = u - EPS * premium_D(p, v) - c_m / p.delta
    obstacle = w - c.S_BAR_E
    j, contact = solve_stationary_vi(p.kappa_p, p.theta_p, p.gamma, p.delta, obstacle, v,
                                     running=np.full_like(v, -c0))
    d = boundary_from_set(v, j - obstacle, contact, "upper") if contact.any() and not contact.all() else float("nan")
    return {"b_vi": b, "d_vi": d}


def equivalence_checks(p) -> pd.DataFrame:
    """Proposition 7.14: closed-form thresholds with idle charge vs. the explicit idle-charge solve and the net-charge solve."""
    rows = []
    for c0_bp in (0.0, 10.0, 20.0, 50.0, 75.0):
        c0 = c0_bp * 1e-4
        net = thresholds(p, EPS, c.S_BAR, c.S_BAR_E, c.CAL82_CARRY - c0)
        shifted = thresholds(p, EPS, c.S_BAR + c0 / p.delta, c.S_BAR_E - c0 / p.delta, c.CAL82_CARRY)
        ex = explicit_idle_thresholds(p, c0, c.CAL82_CARRY)
        rows.append({"c0_bp": c0_bp, "b_net_charge": net["b"], "d_net_charge": net["d"],
                     "b_shifted_concessions": shifted["b"], "d_shifted_concessions": shifted["d"],
                     "b_explicit_vi": ex["b_vi"], "d_explicit_vi": ex["d_vi"]})
    return pd.DataFrame(rows)


def boundaries(p) -> dict:
    """Degeneracy thresholds of the idle charge: exercise region empty and entry at once."""
    cm_star = min_carry_short(p, c.S_BAR)
    out = {"c_m_star_bp": 1e4 * cm_star, "paper_c_m_star_bp": 96.0,
           "c0_exercise_region_empty_bp": 1e4 * (c.CAL82_CARRY - cm_star), "paper_c0_exercise_region_empty_bp": 24.3,
           "c0_enter_at_once_bp": 1e4 * (c.CAL82_CARRY + p.delta * c.S_BAR_E),
           "paper_c0_enter_at_once_bp": 130.0}
    eps_ = 1e-5
    lo = thresholds(p, EPS, c.S_BAR, c.S_BAR_E, c.CAL82_CARRY, c0=(c.CAL82_CARRY - cm_star) - eps_)
    hi = thresholds(p, EPS, c.S_BAR, c.S_BAR_E, c.CAL82_CARRY, c0=(c.CAL82_CARRY - cm_star) + eps_)
    out["exit_case_just_below_empty_boundary"] = lo["exit_case"]
    out["exit_case_just_above_empty_boundary"] = hi["exit_case"]
    a = thresholds(p, EPS, c.S_BAR, c.S_BAR_E, c.CAL82_CARRY, c0=out["c0_enter_at_once_bp"] * 1e-4 - eps_)
    b = thresholds(p, EPS, c.S_BAR, c.S_BAR_E, c.CAL82_CARRY, c0=out["c0_enter_at_once_bp"] * 1e-4 + eps_)
    out["entry_case_just_below_enter_at_once"] = a["entry_case"]
    out["entry_case_just_above_enter_at_once"] = b["entry_case"]
    return out


def main() -> None:
    p = calibration82()
    print(p, "premium points", premium_points(p))
    t3 = table3(p)
    save_table(t3, "exp7_table3")
    eq = equivalence_checks(p)
    save_table(eq, "exp7_equivalence")
    m = boundaries(p)
    m["theta_p"] = p.theta_p
    m["nu"] = p.nu
    m["varsigma"] = p.varsigma
    m["max_abs_diff_closed_form_vs_shifted_d"] = float((eq["d_net_charge"] - eq["d_shifted_concessions"]).abs().max())
    m["max_abs_diff_closed_form_vs_explicit_vi_d"] = float((eq["d_net_charge"] - eq["d_explicit_vi"]).abs().max())
    m["max_abs_diff_closed_form_vs_explicit_vi_b"] = float((eq["b_net_charge"] - eq["b_explicit_vi"]).abs().max())
    save_metrics(m, "exp7_metrics")
    pd.set_option("display.width", 250)
    print(t3.to_string())
    print(eq.to_string())
    print(m)


if __name__ == "__main__":
    main()
