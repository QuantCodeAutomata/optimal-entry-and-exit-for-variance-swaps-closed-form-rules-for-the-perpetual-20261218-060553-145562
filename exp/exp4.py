"""Experiment 4: closed-form entry threshold of the perpetual variance swap (Section 7, Lemma 7.7, Theorem 7.8).

Run: python -m exp.exp4
"""

import numpy as np
import pandas as pd

from src import config as c
from src.pde import boundary_from_set, solve_stationary_vi
from src.perpetual import (
    Heston,
    entry_obstacle,
    entry_value,
    fair_rate,
    from_link,
    reward_coefficients,
    solve_entry,
    solve_exit,
    stationary_cdf,
)
from src.reporting import save_table


def calibration43() -> Heston:
    """Calibration (43) with the three-point premium: kappa_Q = 1.503 and theta_Q from the affine link (Section 7)."""
    kq = c.CAL43_KAPPA_Q_3PT
    kp, tp = c.CAL43_KAPPA_P, c.CAL43_THETA_P
    return Heston(kq, kp * tp / kq, kp, tp, c.CAL43_GAMMA, c.DELTA)


def vi_entry_threshold(p: Heston, ex, s_bar: float, k: float, side: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Entry threshold from the stationary variational inequality min{-L J + delta J, J - rho} = 0 (eq. 42)."""
    v = np.arange(0.0, c.EXP4_VI_VMAX + 0.5 * c.EXP4_VI_DV, c.EXP4_VI_DV)
    rho = entry_obstacle(p, ex, k, v)
    j, contact = solve_stationary_vi(p.kappa_p, p.theta_p, p.gamma, p.delta, rho, v)
    return boundary_from_set(v, j - rho, contact, side), v, rho


def run_case(label: str, p: Heston, eps: int, c_m: float, s_bar: float = c.CAL43_S_BAR, s_bar_e: float = c.CAL43_S_BAR) -> dict:
    """Closed-form exit and entry solution, the VI cross-check and the Remark 7.2 separation for one case."""
    k = s_bar + s_bar_e
    alpha, beta = reward_coefficients(p, eps, s_bar, c_m)
    ex = solve_exit(p, alpha, beta, c_m, s_bar)
    en = solve_entry(p, ex, s_bar, s_bar_e, c_m)
    row = {"case": label, "eps": eps, "c_m_bp": 1e4 * c_m, "beta": beta, "exit_case": ex.case, "entry_case": en.case,
           "b_star": ex.b, "d_star": en.d}
    if en.d is not None:
        row["d_star_vi"], v, rho = vi_entry_threshold(p, ex, s_bar, k, "upper" if en.case == "upper" else "lower")
        row["d_vi_minus_closed_form"] = row["d_star_vi"] - en.d
        row["entry_rate_pct"] = 100 * np.sqrt(fair_rate(p, en.d, "Q"))
        row["entry_percentile"] = 100 * stationary_cdf(p, en.d)
        pos = v[rho > 0]
        if en.case == "upper" and len(pos):
            row["rho_positive_from"] = float(pos.min())
            row["contact_strictly_smaller_than_rho_positive"] = bool(en.d > pos.min())
        # continuity and C1 fit of J at d*
        e = 1e-7
        jv = lambda x: float(entry_value(p, ex, en, k, x))
        row["J_smooth_fit_gap"] = (jv(en.d + e) - jv(en.d)) / e - (jv(en.d) - jv(en.d - e)) / e
    if ex.b is not None:
        row["exit_rate_pct"] = 100 * np.sqrt(fair_rate(p, ex.b, "Q"))
        row["exit_percentile"] = 100 * stationary_cdf(p, ex.b)
        row["rho_at_b_equals_minus_k"] = float(entry_obstacle(p, ex, k, ex.b)) + k
    return row


def main() -> None:
    p = calibration43()
    print(p)
    rows = []
    for cm_bp, paper in zip(c.EXP4_CARRIES_BP, (0.12161, 0.16745)):
        r = run_case(f"cross-check c_m={cm_bp:.0f}bp", p, -1, cm_bp * 1e-4)
        r["paper_d_star"] = paper
        rows.append(r)
    # Proposition 7.9(i): empty exercise region (c_m below c_m*), entry via (52) or at once
    rows.append(run_case("7.9(i) empty exercise region, c_m > -delta*s_e", p, -1, 0.005))
    rows.append(run_case("7.9(i) empty exercise region, c_m <= -delta*s_e (enter at once)", p, -1, -0.002))
    # Proposition 7.9(ii): beta > 0 (lambda > 0 for the short), subsidy and no-subsidy branches
    pp = from_link(2.15 + 0.647, 2.15 * c.CAL43_THETA_P / (2.15 + 0.647), 0.647, c.CAL43_GAMMA, c.DELTA)
    rows.append(run_case("7.9(ii) beta>0, c_m < -delta*s_e, rho(0+)>0 (lower entry set)", pp, -1, -0.01))
    rows.append(run_case("7.9(ii) beta>0, c_m < -delta*s_e, rho(0+)<=0 (never entered)", pp, -1, -0.004))
    rows.append(run_case("7.9(ii) beta>0, c_m >= -delta*s_e (never entered)", pp, -1, 0.0))
    df = pd.DataFrame(rows)
    save_table(df, "exp4_entry_thresholds")
    pd.set_option("display.width", 250)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
