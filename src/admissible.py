"""Admissible holding costs and comparative statics for the short perpetual position (Section 7.1, Propositions 7.6 and 7.13)."""

import numpy as np

from src.perpetual import Heston, calibrate_premium, dG, thresholds


def is_nondegenerate(res: dict, eta: float) -> bool:
    """Definition 7.5: d > b, F_inf(b) > eta and F_inf(d) < 1 - eta (both thresholds exist and are reachable)."""
    b, d = res["b"], res["d"]
    if b is None or d is None:
        return False
    return bool(d > b and res["exit_pct"] > eta and res["entry_pct"] < 1.0 - eta)


def meets_table2_screen(res: dict, floor: float) -> bool:
    """Table 2 screen: both thresholds exist, d > b and the exit threshold stays above the `floor` percentile."""
    b, d = res["b"], res["d"]
    if b is None or d is None:
        return False
    return bool(d > b and res["exit_pct"] > floor)


def d2G(p: Heston, v: float, h: float = 1e-5) -> float:
    """Second derivative G'' by a central difference of the closed-form G' (G'' > 0, Section 7.1)."""
    return float((dG(p, v + h) - dG(p, v - h)) / (2.0 * h))


def exit_derivative_formula(p: Heston, res: dict, s_bar: float, c_m: float) -> float:
    """Equation (58): db*/dc_m = -G'(b*) / (delta * h(b*) * G''(b*))."""
    b = res["b"]
    h_b = res["alpha"] + res["beta"] * b
    return float(-dG(p, b) / (p.delta * h_b * d2G(p, b)))


def carry_window(p: Heston, s_bar: float, s_bar_e: float, eta: float, grid_bp: float, max_bp: float) -> tuple[float, float]:
    """Smallest and largest carrying charge (bp) on the grid for which the pair is non-degenerate; nan if none."""
    ok = [cm for cm in np.arange(0.0, max_bp + 1e-9, grid_bp)
          if is_nondegenerate(thresholds(p, -1, s_bar, s_bar_e, cm * 1e-4), eta)]
    return (float(min(ok)), float(max(ok))) if ok else (float("nan"), float("nan"))


def premium_range_for_charge(theta_p: float, gamma: float, kappa_p: float, delta: float, s_bar: float, s_bar_e: float,
                             eta: float, c_m: float, premia: np.ndarray) -> tuple[float, float]:
    """Smallest and largest premium (vol points) on `premia` at which charge c_m admits a non-degenerate pair."""
    ok = []
    for pr in premia:
        p = calibrate_premium(theta_p, gamma, kappa_p, delta, float(pr))
        if is_nondegenerate(thresholds(p, -1, s_bar, s_bar_e, c_m), eta):
            ok.append(float(pr))
    return (min(ok), max(ok)) if ok else (float("nan"), float("nan"))


def lowest_entry_percentile(p: Heston, s_bar: float, s_bar_e: float, floor: float, grid_bp: float, max_bp: float,
                            offset_bp: float = 0.0) -> dict:
    """Table 2: over holding costs offset_bp + k * grid_bp, the one minimising the entry percentile subject to the exit screen."""
    best = None
    for cm in np.arange(offset_bp, max_bp + 1e-9, grid_bp):
        r = thresholds(p, -1, s_bar, s_bar_e, cm * 1e-4)
        if meets_table2_screen(r, floor) and (best is None or r["entry_pct"] < best["entry_pct"]):
            best = {**r, "c_m_bp": float(cm)}
    return best
