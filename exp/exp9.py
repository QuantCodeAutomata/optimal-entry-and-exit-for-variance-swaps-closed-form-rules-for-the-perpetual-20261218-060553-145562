"""Experiment 9: state-dependent carrying charge c(v) = c_m + c_1 v (Appendix B, Table 4).

Run: python -m exp.exp9
"""

import numpy as np
import pandas as pd
from scipy import integrate, special

from src import config as c
from src.dated import carry, g_q
from src.perpetual import Heston, ThresholdOverflow, fair_rate, perpetuity, stationary_cdf, stationary_ppf, thresholds
from src.reporting import save_metrics, save_table

PAPER_TABLE4 = {  # (c1, c_m bp): (entry side, entry rate %, entry pct, unwind rate %, unwind pct)
    (-0.10, 40.0): ("above", 23.40, 98.9, None, None),
    (-0.20, 80.0): ("above", 22.54, 96.5, 18.46, 0.9),
    (-0.30, 120.0): ("above", 22.21, 94.7, 18.64, 3.1),
    (-0.50, 240.0): ("above", 22.46, 96.1, 19.33, 24.1),
    (0.20, -80.0): ("below", 18.62, 2.8, 22.57, 96.6),
    (0.30, -120.0): ("below", 18.82, 7.1, 22.31, 95.4),
}
PAPER_PREMIUM_SHORT = {0.0: 93, 0.15: 97, 0.20: 99, 0.50: 15, 0.70: 30}  # entry percentile of the best holding cost
PAPER_SUBSIDY_BP = {0.50: -84.0, 0.70: -190.0}
PAPER_MEAN_TIMES = {(0.30, -120.0): (1.4, 3.8), (-0.50, 240.0): (3.6, 1.2)}
CARRY_SEARCH_BP = (-400.0, 600.0)  # range of holding costs searched for the premium-driven short, bp (not specified in the paper)
CARRY_SEARCH_STEP_BP = 1.0  # step of that search, bp (not specified in the paper)
MC_MAX_YEARS = 400.0  # horizon cap of the time simulation, years (not specified in the paper)


def physical_law(delta: float = c.DELTA) -> Heston:
    """Physical law of calibration (43) with lambda = 0 (kappa_Q = kappa_P, theta_Q = theta_P): no premium, D = 0."""
    return Heston(c.CAL43_KAPPA_P, c.CAL43_THETA_P, c.CAL43_KAPPA_P, c.CAL43_THETA_P, c.CAL43_GAMMA, delta)


def premium_law() -> Heston:
    """Calibration (43) with the three-point premium (kappa_Q = 1.503, theta_Q = kappa_P theta_P / kappa_Q)."""
    kq, kp, tp = c.CAL43_KAPPA_Q_3PT, c.CAL43_KAPPA_P, c.CAL43_THETA_P
    return Heston(kq, kp * tp / kq, kp, tp, c.CAL43_GAMMA, c.DELTA)


def simulate_cir(rng: np.random.Generator, p: Heston, v: np.ndarray, dt: float) -> np.ndarray:
    """One exact CIR transition under P: scaled noncentral chi-square (Cox-Ingersoll-Ross 1985)."""
    e = np.exp(-p.kappa_p * dt)
    scale = p.gamma**2 * (1.0 - e) / (4.0 * p.kappa_p)
    df = 4.0 * p.kappa_p * p.theta_p / p.gamma**2
    return scale * rng.noncentral_chisquare(df, v * e / scale)


def mean_times(p: Heston, res: dict, n_paths: int, dt: float, seed: int) -> dict:
    """Mean time from the stationary law to entry and mean holding time from entry to unwind under the threshold rules.

    Entry is the first grid time with v on the entry side of d*; unwind is the first later grid time with v on the unwind
    side of b*. Paths that do not finish within MC_MAX_YEARS are counted as censored.
    """
    if res["d"] is None or res["b"] is None:
        return {"mean_entry_years": np.nan, "mean_holding_years": np.nan, "censored": np.nan}
    rng = np.random.default_rng(seed)
    entry_above = res["entry_case"] == "upper"
    v = rng.gamma(p.nu, 1.0 / p.varsigma, n_paths)  # stationary law of v under P
    n_max = int(MC_MAX_YEARS / dt)

    def first_hit(v0: np.ndarray, hit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Hitting times (years) and hitting states; paths not hitting before the cap get nan time."""
        times = np.full(len(v0), np.nan)
        states = np.full(len(v0), np.nan)
        cur, idx = v0.copy(), np.arange(len(v0))
        for n in range(n_max + 1):
            done = hit(cur)
            times[idx[done]], states[idx[done]] = n * dt, cur[done]
            cur, idx = cur[~done], idx[~done]
            if len(idx) == 0:
                break
            cur = simulate_cir(rng, p, cur, dt)
        return times, states, idx

    d, b = res["d"], res["b"]
    t_in, v_in, _ = first_hit(v, (lambda x: x >= d) if entry_above else (lambda x: x <= d))
    ok = ~np.isnan(t_in)
    t_out, _, _ = first_hit(v_in[ok], (lambda x: x <= b) if entry_above else (lambda x: x >= b))
    return {"mean_entry_years": float(np.nanmean(t_in)), "mean_holding_years": float(np.nanmean(t_out)),
            "censored": float(np.isnan(t_in).mean() + ok.mean() * np.isnan(t_out).mean())}


def _log_scale_density(p: Heston, y: float) -> float:
    """log s(y) with the CIR scale density s(y) = y^{-nu} exp(varsigma y)."""
    return -p.nu * np.log(y) + p.varsigma * y


def expected_hitting_time(p: Heston, start: float, target: float) -> float:
    """E_start[T_target] for the CIR diffusion under P (speed-measure / scale-function formulas, 0 is entrance, inf natural).

    Upward (start < target): int_start^target s(y) M[0,y] dy; downward (start > target): int_target^start s(y) M[y,inf) dy, with
    the speed measure m(z) = (2/gamma^2) z^{nu-1} e^{-varsigma z}, so M[0,y] = (2/gamma^2) varsigma^{-nu} Gamma(nu) P(nu, varsigma y).
    """
    log_c = np.log(2.0 / p.gamma**2) - p.nu * np.log(p.varsigma) + special.gammaln(p.nu)
    if start == target:
        return 0.0
    if start < target:
        f = lambda y: np.exp(_log_scale_density(p, y) + log_c + np.log(special.gammainc(p.nu, p.varsigma * y)))
        return float(integrate.quad(f, start, target, epsabs=1e-12, epsrel=1e-10)[0])
    f = lambda y: np.exp(_log_scale_density(p, y) + log_c + np.log(special.gammaincc(p.nu, p.varsigma * y)))
    return float(integrate.quad(f, target, start, epsabs=1e-12, epsrel=1e-10)[0])


def analytic_mean_times(p: Heston, res: dict) -> dict:
    """Mean time from the stationary law to entry and mean holding time (entry at d*, unwind at b*), exact for the diffusion."""
    d, b = res["d"], res["b"]
    if d is None or b is None:
        return {"mean_entry_years": np.nan, "mean_holding_years": np.nan}
    upper = res["entry_case"] == "upper"
    pdf = lambda v: float(p.varsigma**p.nu * v ** (p.nu - 1.0) * np.exp(-p.varsigma * v) / special.gamma(p.nu))
    lo, hi = (1e-12, d) if upper else (d, 1.0)
    entry = integrate.quad(lambda v: pdf(v) * expected_hitting_time(p, v, d), lo, hi, epsabs=1e-10, epsrel=1e-8, limit=200)[0]
    return {"mean_entry_years": float(entry), "mean_holding_years": expected_hitting_time(p, d, b)}


def table4() -> tuple[pd.DataFrame, dict]:
    """Table 4 rows at lambda = 0 with thresholds quoted as perpetual (physical) rates and stationary percentiles."""
    p = physical_law()
    rows, times = [], {}
    for c1, cm_bp in c.EXP9_TABLE4:
        r = thresholds(p, -1, c.CAL43_S_BAR, c.CAL43_S_BAR, cm_bp * 1e-4, c1=c1)
        side, e_rate, e_pct, u_rate, u_pct = PAPER_TABLE4[(c1, cm_bp)]
        rows.append({"c1": c1, "c_m_bp": cm_bp, "beta": r["beta"], "exit_case": r["exit_case"], "entry_case": r["entry_case"],
                     "entry_side": "above" if r["entry_case"] == "upper" else "below",
                     "paper_entry_side": side,
                     "entry_rate_pct": 100 * r["entry_rate"], "paper_entry_rate_pct": e_rate,
                     "entry_pct": 100 * r["entry_pct"], "paper_entry_pct": e_pct,
                     "unwind_rate_pct": 100 * r["exit_rate"], "paper_unwind_rate_pct": u_rate,
                     "unwind_pct": 100 * r["exit_pct"], "paper_unwind_pct": u_pct})
        if (c1, cm_bp) in PAPER_MEAN_TIMES:
            mc = mean_times(p, r, c.EXP9_MC_PATHS, c.EXP9_MC_DT, c.EXP9_SEED)
            times[(c1, cm_bp)] = {**analytic_mean_times(p, r), "mc_entry_years": mc["mean_entry_years"],
                                  "mc_holding_years": mc["mean_holding_years"], "mc_censored": mc["censored"]}
    return pd.DataFrame(rows), times


def lambda_zero_checks() -> dict:
    """Appendix B (75): beta = c_1/(delta + kappa_P), h~ = c_1 P_P - s_bar + c_m/delta, and eps drops out at lambda = 0."""
    p = physical_law()
    out = {}
    for c1, cm_bp in c.EXP9_TABLE4:
        a_long = thresholds(p, +1, c.CAL43_S_BAR, c.CAL43_S_BAR, cm_bp * 1e-4, c1=c1)
        a_short = thresholds(p, -1, c.CAL43_S_BAR, c.CAL43_S_BAR, cm_bp * 1e-4, c1=c1)
        out[f"c1={c1},cm={cm_bp}"] = {
            "beta_minus_c1_over_delta_plus_kappa_P": a_short["beta"] - c1 / (p.delta + p.kappa_p),
            "alpha_minus_formula": a_short["alpha"] - (c1 * float(perpetuity(p, 0.0, "P")) - c.CAL43_S_BAR + cm_bp * 1e-4 / p.delta),
            "max_abs_diff_long_vs_short_thresholds": float(max(abs((a_long[k] or 0.0) - (a_short[k] or 0.0)) for k in ("b", "d")))}
    return out


def dated_side_switch() -> pd.DataFrame:
    """Dated carry (73): the sign of the coefficient of v changes at t* with g_Q(t*) = c_1/(eps lambda) when it is below g_Q(0)."""
    rows = []
    for eps, lam, c1 in ((-1, -0.15, 0.03), (-1, -0.15, 0.10), (-1, -0.15, 0.20), (-1, -0.15, -0.10), (1, -0.15, -0.05), (1, -0.15, -0.20), (1, -0.15, 0.10)):
        el = eps * lam
        ratio = c1 / el
        g0 = float(g_q(0.0, c.KAPPA_Q, c.T_MATURITY))
        t_grid = np.linspace(0.0, c.T_MATURITY - 1e-9, 4001)
        coef = carry(t_grid, 1.0, eps, lam, c.SPREAD_S, c.CARRY_SHORT, c.KAPPA_Q, c.T_MATURITY, c1) - carry(
            t_grid, 0.0, eps, lam, c.SPREAD_S, c.CARRY_SHORT, c.KAPPA_Q, c.T_MATURITY, c1)
        changes = np.where(np.diff(np.sign(coef)) != 0)[0]
        t_numeric = float(t_grid[changes[0]]) if len(changes) else np.nan
        # g_Q(t*) = c1/(el)  =>  t* = T + ln(1 - kappa_Q c1/el)/kappa_Q
        t_star = c.T_MATURITY + np.log(1.0 - c.KAPPA_Q * ratio) / c.KAPPA_Q if 0 < ratio < g0 else np.nan
        rows.append({"eps": eps, "lambda": lam, "c1": c1, "c1_over_eps_lambda": ratio, "g_Q_0": g0,
                     "same_sign": el * c1 > 0, "switch_expected": bool(el * c1 > 0 and ratio < g0),
                     "t_star_formula": t_star, "t_star_numeric_sign_change": t_numeric,
                     "switches_numerically": bool(len(changes) > 0)})
    return pd.DataFrame(rows)


def feasible(res: dict, eta: float) -> bool:
    """Definition 7.5 for either orientation: the entry and exit thresholds exist, are separated and are reachable."""
    b, d = res["b"], res["d"]
    if b is None or d is None:
        return False
    if res["entry_case"] == "upper":
        return bool(d > b and res["exit_pct"] > eta and res["entry_pct"] < 1.0 - eta)
    return bool(d < b and res["entry_pct"] > eta and res["exit_pct"] < 1.0 - eta)


def premium_driven_short() -> pd.DataFrame:
    """For each slope c_1, the holding cost making the entry rule most reachable subject to Definition 7.5 (eta = 0.5%).

    Most reachable means the lowest entry percentile for an upper entry set and the highest for a lower one.
    """
    p = premium_law()
    lo, hi = CARRY_SEARCH_BP
    grid = np.arange(lo, hi + 1e-9, CARRY_SEARCH_STEP_BP)
    rows = []
    for c1 in c.EXP9_SLOPES:
        best = None
        for cm in grid:
            try:
                r = thresholds(p, -1, c.CAL43_S_BAR, c.CAL43_S_BAR, cm * 1e-4, c1=c1)
            except ThresholdOverflow:
                continue
            if not feasible(r, c.ETA):
                continue
            key = r["entry_pct"] if r["entry_case"] == "upper" else -r["entry_pct"]
            if best is None or key < best[0]:
                best = (key, cm, r)
        row = {"c1": c1, "beta": thresholds(p, -1, c.CAL43_S_BAR, c.CAL43_S_BAR, 0.0, c1=c1)["beta"],
               "admissible_pair_exists": best is not None, "paper_entry_pct": PAPER_PREMIUM_SHORT.get(c1, np.nan),
               "paper_c_m_bp": PAPER_SUBSIDY_BP.get(c1, np.nan)}
        if best is not None:
            _, cm, r = best
            row.update({"best_c_m_bp": cm, "entry_case": r["entry_case"], "entry_pct": 100 * r["entry_pct"],
                        "entry_rate_pct": 100 * r["entry_rate"], "exit_pct": 100 * r["exit_pct"],
                        "exit_rate_pct": 100 * r["exit_rate"]})
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    pd.set_option("display.width", 250)
    t4, times = table4()
    save_table(t4, "exp9_table4")
    side = dated_side_switch()
    save_table(side, "exp9_dated_side_switch")
    prem = premium_driven_short()
    save_table(prem, "exp9_premium_short_slope")
    p = premium_law()
    metrics = {"lambda_zero_checks": lambda_zero_checks(),
               "mean_times": {f"c1={k[0]},cm={k[1]}": {**v, "paper_entry_years": PAPER_MEAN_TIMES[k][0], "paper_holding_years": PAPER_MEAN_TIMES[k][1]}
                              for k, v in times.items()},
               "beta_sign_flip_slope": float(-p.lam / (p.delta + p.kappa_q)),
               "stationary_shape_nu_physical": physical_law().nu,
               "carry_at_median_c1_0.323_bp": 1e4 * 0.323 * float(stationary_ppf(p, 0.5))}
    save_metrics(metrics, "exp9_metrics")
    print(t4.to_string())
    print(side.to_string())
    print(prem.to_string())
    print(metrics["mean_times"])


if __name__ == "__main__":
    main()
