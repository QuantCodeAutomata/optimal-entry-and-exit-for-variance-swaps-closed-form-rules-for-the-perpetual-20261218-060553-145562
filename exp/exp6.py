"""Experiment 6: general-diffusion theorem on carrying charges and the Brownian counterexample (Theorem 7.10, Remarks 7.11, 7.12).

Run: python -m exp.exp6
"""

from typing import Callable

import numpy as np
import pandas as pd

from src import config as c
from src.diffusion_1d import Thresholds1D, linear_resolvent, piecewise_resolvent, solve_thresholds
from src.reporting import save_metrics, save_table

S, D = c.EXP6_SIGMA, c.EXP6_DELTA
BREAKS, VALUES = c.EXP6_BREAKS, c.EXP6_VALUES


def counterexample(charge: float, s_exit: float = 0.0, s_entry: float = c.EXP6_K) -> Thresholds1D:
    """Remark 7.11 payoff rate (-5 below 0, 5 on (0, 0.3), 0.3 above) with the cost k paid at entry."""
    wb, dwb = piecewise_resolvent(BREAKS, VALUES, charge, S, D)
    return solve_thresholds(wb, dwb, S, D, s_exit, s_entry)


def monotone(charge: float) -> Thresholds1D:
    """Control: non-decreasing payoff rate ell(x) = x, same sigma, delta and k."""
    wb, dwb = linear_resolvent(1.0, 0.0, charge, D)
    return solve_thresholds(wb, dwb, S, D, 0.0, c.EXP6_K)


def reflected_monotone(charge: float) -> tuple[float, float]:
    """Non-increasing ell(x) = -x via the reflection X -> -X; thresholds in the original state.

    After reflection the position is a *short* in the mirrored state: unwind above -b, entry below -d.
    """
    t = monotone(charge)
    return -t.b, -t.d


def fd(f: Callable[[float], float], x: float, h: float) -> float:
    """Central finite difference."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


def criterion_57(t: Thresholds1D) -> float:
    """(T_b / F)'(d) with T_b(x) = (1/delta)(1 - G(x)/G(b)); sign(dd/dc) = -sign of this (eq. 57)."""
    f = lambda x: t.expected_discounted_time(x) * np.exp(-t.theta * x)
    return fd(f, t.d, 1e-6)


def sweep(builder: Callable[[float], Thresholds1D], charges: np.ndarray, label: str) -> pd.DataFrame:
    """Thresholds, finite-difference derivatives and the sign criterion (57) over a grid of carrying charges."""
    rows = []
    h = 1e-5
    for ch in charges:
        t = builder(ch)
        up, dn = builder(ch + h), builder(ch - h) if ch > h else t
        span = 2 * h if ch > h else h
        db, dd = (up.b - dn.b) / span, (up.d - dn.d) / span
        crit = criterion_57(t)
        rows.append({"case": label, "c": ch, "b": t.b, "d": t.d, "d_minus_b": t.d - t.b, "db_dc": db, "dd_dc": dd,
                     "criterion_T_b_over_F_prime": crit,
                     "sign_dd_dc_equals_minus_sign_criterion": bool(np.sign(dd) == -np.sign(crit)),
                     "band_below_ln2_over_theta": bool(t.d - t.b < np.log(2.0) / t.theta)})
    return pd.DataFrame(rows)


def envelope_check(charge: float) -> float:
    """Largest |d rho/dc + T_b| over a grid of x > b: Theorem 7.10(ii)."""
    t = counterexample(charge)
    xs = np.linspace(t.b + 0.05, t.b + 3.0, 25)
    h = 1e-5
    up, dn = counterexample(charge + h), counterexample(charge - h)
    return float(max(abs((up.rho(x) - dn.rho(x)) / (2 * h) + t.expected_discounted_time(x)) for x in xs))


def one_off_costs() -> dict:
    """Remark 7.12: derivatives of the thresholds in the exit concession and the entry cost (c = 0.1, 0.005 each)."""
    ch, s0, e0, h = 0.1, 0.005, 0.005, 1e-5
    f = lambda se, sn: counterexample(ch, se, sn)
    return {
        "db_ds_exit": (f(s0 + h, e0).b - f(s0 - h, e0).b) / (2 * h),
        "dd_ds_exit": (f(s0 + h, e0).d - f(s0 - h, e0).d) / (2 * h),
        "db_ds_entry": (f(s0, e0 + h).b - f(s0, e0 - h).b) / (2 * h),
        "dd_ds_entry": (f(s0, e0 + h).d - f(s0, e0 - h).d) / (2 * h),
    }


def main() -> None:
    cs = np.array(c.EXP6_CARRY_GRID)
    ce = sweep(counterexample, cs, "counterexample (Remark 7.11)")
    mo = sweep(monotone, cs, "monotone ell(x)=x")
    save_table(pd.concat([ce, mo]), "exp6_charge_sweeps")
    refl = [reflected_monotone(ch) for ch in cs]
    r_b = np.diff([r[0] for r in refl])
    r_d = np.diff([r[1] for r in refl])
    t0, t2 = counterexample(0.0), counterexample(0.2)
    metrics = {
        "counterexample_b_c0": t0.b, "paper_b_c0": -0.265, "counterexample_b_c02": t2.b, "paper_b_c02": -0.226,
        "counterexample_d_c0": t0.d, "paper_d_c0": 0.210, "counterexample_d_c02": t2.d, "paper_d_c02": 0.199,
        "ln2_over_theta": float(np.log(2.0) / t0.theta),
        "band_below_ln2_all_charges": bool(ce["band_below_ln2_over_theta"].all()),
        "counterexample_b_increasing_d_decreasing": bool((ce["db_dc"] > 0).all() and (ce["dd_dc"] < 0).all()),
        "criterion_57_sign_agrees_counterexample": bool(ce["sign_dd_dc_equals_minus_sign_criterion"].all()),
        "monotone_ell_b_and_d_increasing": bool((mo["db_dc"] > 0).all() and (mo["dd_dc"] > 0).all()),
        "criterion_57_sign_agrees_monotone": bool(mo["sign_dd_dc_equals_minus_sign_criterion"].all()),
        "reflected_ell_b_and_d_decreasing": bool((r_b < 0).all() and (r_d < 0).all()),
        "max_abs_err_drho_dc_plus_T_b": max(envelope_check(ch) for ch in (0.0, 0.1, 0.2)),
    }
    metrics.update({f"remark_7_12_{k}": v for k, v in one_off_costs().items()})
    save_metrics(metrics, "exp6_metrics")
    pd.set_option("display.width", 250)
    print(pd.concat([ce, mo]).to_string())
    print(metrics)


if __name__ == "__main__":
    main()
