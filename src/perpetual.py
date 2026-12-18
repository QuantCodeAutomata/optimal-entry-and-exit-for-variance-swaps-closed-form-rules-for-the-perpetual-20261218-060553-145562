"""Closed-form exit and entry thresholds for the perpetual variance swap.

Paper: Section 6 (reduction to an affine reward, Proposition 6.5, Theorem 6.11),
Section 7 (Lemma 7.7, Theorem 7.8, Proposition 7.9, Proposition 7.14) and Appendix B
(state-dependent carrying charge c(v) = c_m + c_1 v).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import optimize, special, stats


@dataclass(frozen=True)
class Heston:
    """CIR variance parameters under Q and P and the termination intensity delta."""

    kappa_q: float
    theta_q: float
    kappa_p: float
    theta_p: float
    gamma: float
    delta: float

    @property
    def lam(self) -> float:
        """Variance risk premium lambda = kappa_Q - kappa_P."""
        return self.kappa_q - self.kappa_p

    @property
    def nu(self) -> float:
        """Shape nu = 2 kappa_P theta_P / gamma^2 of the stationary Gamma law, eq. (25)."""
        return 2.0 * self.kappa_p * self.theta_p / self.gamma**2

    @property
    def varsigma(self) -> float:
        """Rate varsigma = 2 kappa_P / gamma^2 of the stationary Gamma law, eq. (25)."""
        return 2.0 * self.kappa_p / self.gamma**2

    @property
    def a(self) -> float:
        """First Kummer parameter a = delta / kappa_P, eq. (27)."""
        return self.delta / self.kappa_p


def from_link(kappa_q: float, theta_q: float, lam: float, gamma: float, delta: float) -> Heston:
    """Build parameters with the affine link kappa_P = kappa_Q - lambda, kappa_P theta_P = kappa_Q theta_Q, eq. (12)."""
    kappa_p = kappa_q - lam
    return Heston(kappa_q, theta_q, kappa_p, kappa_q * theta_q / kappa_p, gamma, delta)


def physical_only(theta_p: float, gamma: float, kappa_p: float, delta: float) -> Heston:
    """No-premium calibration (lambda = 0): Q and P coincide (Appendix B)."""
    return Heston(kappa_p, theta_p, kappa_p, theta_p, gamma, delta)


# ---------------------------------------------------------------- contract objects (Section 6)
def perpetuity(p: Heston, v, measure: str):
    """Survival-weighted perpetuity P_M(v) = theta_M/delta + (v - theta_M)/(delta + kappa_M), M in {P, Q}."""
    kappa, theta = (p.kappa_p, p.theta_p) if measure == "P" else (p.kappa_q, p.theta_q)
    return theta / p.delta + (v - theta) / (p.delta + kappa)


def fair_rate(p: Heston, v, measure: str = "Q"):
    """Perpetual fair rate K_M(v) = theta_M + delta (v - theta_M)/(delta + kappa_M), eq. (31)."""
    kappa, theta = (p.kappa_p, p.theta_p) if measure == "P" else (p.kappa_q, p.theta_q)
    return theta + p.delta * (v - theta) / (p.delta + kappa)


def variance_from_rate(p: Heston, rate):
    """Invert the Q fair rate K_Q(v) for the instantaneous variance v."""
    return p.theta_q + (rate - p.theta_q) * (p.delta + p.kappa_q) / p.delta


def premium_D(p: Heston, v):
    """Premium D(v) = P_Q(v) - P_P(v) = K(v)/delta - P_P(v), eq. (35)."""
    return perpetuity(p, v, "Q") - perpetuity(p, v, "P")


def reward_coefficients(p: Heston, eps: int, s_bar: float, c_m: float, c1: float = 0.0) -> tuple[float, float]:
    """Intercept alpha and slope beta of the reduced reward h~(v) = alpha + beta v.

    For c1 = 0 these are eq. (34); c1 != 0 adds c1 P_P(v) (Appendix B, eq. (72)).
    """
    beta = -eps * p.lam / ((p.delta + p.kappa_q) * (p.delta + p.kappa_p))
    alpha = (
        eps * ((p.theta_q - p.theta_p) / p.delta - p.theta_q / (p.delta + p.kappa_q) + p.theta_p / (p.delta + p.kappa_p))
        - s_bar
        + c_m / p.delta
    )
    if c1 != 0.0:
        beta += c1 / (p.delta + p.kappa_p)
        alpha += c1 * (p.theta_p / p.delta - p.theta_p / (p.delta + p.kappa_p))
    return alpha, beta


def reduced_reward(p: Heston, eps: int, s_bar: float, c_m: float, v, c1: float = 0.0):
    """Reduced reward h~(v) = eps D(v) + c1 P_P(v) - s_bar + c_m/delta, eq. (36)."""
    return eps * premium_D(p, v) + c1 * perpetuity(p, v, "P") - s_bar + c_m / p.delta


# ---------------------------------------------------------------- CIR fundamental solutions (eq. 27)
def F(p: Heston, v):
    """Increasing solution F(v) = M(a, nu; varsigma v) of L u = delta u (scipy.special.hyp1f1)."""
    return special.hyp1f1(p.a, p.nu, p.varsigma * np.asarray(v, dtype=float))


def dF(p: Heston, v):
    """F'(v) = varsigma (a/nu) M(a+1, nu+1; varsigma v)."""
    return p.varsigma * (p.a / p.nu) * special.hyp1f1(p.a + 1.0, p.nu + 1.0, p.varsigma * np.asarray(v, dtype=float))


def G(p: Heston, v):
    """Decreasing solution G(v) = U(a, nu; varsigma v) of L u = delta u (scipy.special.hyperu)."""
    return special.hyperu(p.a, p.nu, p.varsigma * np.asarray(v, dtype=float))


def dG(p: Heston, v):
    """G'(v) = -varsigma a U(a+1, nu+1; varsigma v)."""
    return -p.varsigma * p.a * special.hyperu(p.a + 1.0, p.nu + 1.0, p.varsigma * np.asarray(v, dtype=float))


def stationary_cdf(p: Heston, v):
    """Stationary law of v under P: Gamma(shape nu, rate varsigma). Returns the percentile in [0, 1]."""
    return stats.gamma.cdf(v, a=p.nu, scale=1.0 / p.varsigma)


def stationary_ppf(p: Heston, q):
    """Quantile of the stationary Gamma(nu, varsigma) law."""
    return stats.gamma.ppf(q, a=p.nu, scale=1.0 / p.varsigma)


class ThresholdOverflow(ValueError):
    """The smooth-pasting root lies beyond the range where F, G are representable in double precision (v far above any
    stationary-law quantile), so the threshold is unreachable for practical purposes."""


def _expand_root(fun, lo: float, hi: float, grow: float = 2.0, max_iter: int = 80) -> float:
    """Brent root of fun on [lo, hi]; expands hi until a sign change is found."""
    flo = fun(lo)
    fhi = fun(hi)
    if not (np.isfinite(flo) and np.isfinite(fhi)):
        raise ThresholdOverflow("smooth-pasting function overflows at the initial bracket")
    n = 0
    while np.sign(flo) == np.sign(fhi) and n < max_iter:
        hi *= grow
        fhi = fun(hi)
        if not np.isfinite(fhi):
            raise ThresholdOverflow("smooth-pasting function overflows before a sign change")
        n += 1
    if np.sign(flo) == np.sign(fhi):
        raise ValueError("no sign change found while bracketing the smooth-pasting root")
    return optimize.brentq(fun, lo, hi, xtol=1e-14, rtol=1e-13, maxiter=500)


def _scan_root(fun, lo: float, hi: float, n: int = 400) -> float:
    """Smallest sign change of fun on a log-spaced grid in [lo, hi], refined by Brent."""
    grid = np.geomspace(lo, hi, n)
    vals = np.array([fun(x) for x in grid])
    idx = np.where(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]
    if idx.size == 0:
        raise ValueError("no sign change on the scan grid")
    i = idx[0]
    return optimize.brentq(fun, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-13, maxiter=500)


# ---------------------------------------------------------------- exit problem (Theorem 6.11)
@dataclass(frozen=True)
class ExitSolution:
    """Exit problem solution; `case` is one of 'threshold_lower' (continuation (0,b)), 'threshold_upper'
    (continuation (b,inf)), 'immediate' (U = h~), 'never' (U = 0)."""

    case: str
    b: Optional[float]
    alpha: float
    beta: float


def solve_exit(p: Heston, alpha: float, beta: float, c_m: float, s_bar: float) -> ExitSolution:
    """Exit threshold b* of Theorem 6.11 for h~(v) = alpha + beta v.

    beta > 0: continuation (0, b*), root of beta F - h~ F' = 0 (eq. 39) if c_m < delta s_bar,
    otherwise unwind at once. beta < 0: continuation (b*, inf), root of beta G - h~ G' = 0 (eq. 40)
    if h~(0) > 0, otherwise U = 0 (empty exercise region).
    """
    if beta > 0:
        # h~ is delta-superharmonic iff kappa_P theta_P beta <= delta alpha, i.e. c_m >= delta s_bar (the c1 terms cancel)
        if c_m >= p.delta * s_bar:
            return ExitSolution("immediate", None, alpha, beta)
        fun = lambda b: beta * F(p, b) - (alpha + beta * b) * dF(p, b)
        # the root lies where h~ > 0, i.e. above the zero of h~ (if any)
        lo = max(1e-12, -alpha / beta + 1e-12) if alpha < 0 else 1e-12
        b = _expand_root(fun, lo, max(2.0 * lo, 1e-3))
        return ExitSolution("threshold_lower", float(b), alpha, beta)
    if beta < 0:
        if alpha <= 0:
            return ExitSolution("never", None, alpha, beta)
        fun = lambda b: beta * G(p, b) - (alpha + beta * b) * dG(p, b)
        hi = -alpha / beta  # zero of h~: root of (40) lies below it
        b = _scan_root(fun, 1e-10, hi * (1 - 1e-9))
        return ExitSolution("threshold_upper", float(b), alpha, beta)
    return ExitSolution("immediate" if alpha >= 0 else "never", None, alpha, beta)


def exit_value(p: Heston, sol: ExitSolution, v):
    """Value U(v) = sup_tau E[e^{-delta tau} h~(v_tau)] implied by the exit solution (Theorem 6.11)."""
    v = np.asarray(v, dtype=float)
    h = sol.alpha + sol.beta * v
    if sol.case == "immediate":
        return h
    if sol.case == "never":
        return np.zeros_like(v)
    hb = sol.alpha + sol.beta * sol.b
    if sol.case == "threshold_lower":
        return np.where(v < sol.b, hb * F(p, v) / F(p, sol.b), h)
    return np.where(v > sol.b, hb * G(p, np.maximum(v, 1e-300)) / G(p, sol.b), h)


# ---------------------------------------------------------------- entry problem (Lemma 7.7, Theorem 7.8, Prop. 7.9)
@dataclass(frozen=True)
class EntrySolution:
    """Entry solution; `case`: 'upper' (enter when v >= d), 'lower' (enter when v <= d), 'at_once', 'never'."""

    case: str
    d: Optional[float]


def entry_obstacle(p: Heston, sol: ExitSolution, k: float, v):
    """Entry obstacle rho = U - h~ - s_bar - s_bar_e with k = s_bar + s_bar_e (eq. 48)."""
    v = np.asarray(v, dtype=float)
    return exit_value(p, sol, v) - (sol.alpha + sol.beta * v) - k


def _entry_derivative(p: Heston, sol: ExitSolution, v):
    """rho'(v) (eq. 51, 53); equals -beta when no exercise region exists (eq. 52)."""
    v = np.asarray(v, dtype=float)
    if sol.case == "threshold_upper":
        hb = sol.alpha + sol.beta * sol.b
        return np.where(v > sol.b, hb / G(p, sol.b) * dG(p, v) - sol.beta, 0.0)
    if sol.case == "threshold_lower":
        hb = sol.alpha + sol.beta * sol.b
        return np.where(v < sol.b, hb / F(p, sol.b) * dF(p, v) - sol.beta, 0.0)
    if sol.case == "never":
        return -sol.beta * np.ones_like(v)
    return np.zeros_like(v)


def solve_entry(p: Heston, sol: ExitSolution, s_bar: float, s_bar_e: float, c_m: float) -> EntrySolution:
    """Entry threshold d* of Theorem 7.8 / Proposition 7.9 given the exit solution.

    Upper entry sets maximise rho/F (root of rho' F - rho F' = 0); lower entry sets maximise rho/G
    (root of rho' G - rho G' = 0).
    """
    k = s_bar + s_bar_e
    rho = lambda v: float(entry_obstacle(p, sol, k, v))
    drho = lambda v: float(_entry_derivative(p, sol, v))
    if sol.beta < 0:
        if sol.case == "threshold_upper":
            fun = lambda d: drho(d) * float(F(p, d)) - rho(d) * float(dF(p, d))
            lo = sol.b * (1 + 1e-9)
            d = _expand_root(fun, lo, max(2.0 * lo, 1e-3))
            return EntrySolution("upper", float(d))
        # empty exercise region: rho = -h~ - k is affine (eq. 45)
        fun = lambda d: drho(d) * float(F(p, d)) - rho(d) * float(dF(p, d))
        tiny = 1e-14
        if fun(tiny) <= 0.0:
            return EntrySolution("at_once", None)
        return EntrySolution("upper", float(_expand_root(fun, tiny, 1e-3)))
    if sol.beta > 0:
        if sol.case != "threshold_lower":
            return EntrySolution("never", None)
        rho0 = float(entry_obstacle(p, sol, k, 1e-12))
        if rho0 <= 0.0:
            return EntrySolution("never", None)
        fun = lambda d: drho(d) * float(G(p, d)) - rho(d) * float(dG(p, d))
        d = _scan_root(fun, 1e-10, sol.b * (1 - 1e-9))
        return EntrySolution("lower", float(d))
    return EntrySolution("never", None)


def entry_value(p: Heston, sol: ExitSolution, ent: EntrySolution, k: float, v):
    """Entry value J(v) = rho(d*) F(v)/F(d*) below d* (upper entry set), J = rho elsewhere (Theorem 7.8)."""
    v = np.asarray(v, dtype=float)
    rho = entry_obstacle(p, sol, k, v)
    if ent.case == "upper":
        rd = float(entry_obstacle(p, sol, k, ent.d))
        return np.where(v < ent.d, rd * F(p, v) / F(p, ent.d), rho)
    if ent.case == "lower":
        rd = float(entry_obstacle(p, sol, k, ent.d))
        return np.where(v > ent.d, rd * G(p, np.maximum(v, 1e-300)) / G(p, ent.d), rho)
    if ent.case == "at_once":
        return rho
    return np.zeros_like(v)


# ---------------------------------------------------------------- one-call driver
def thresholds(
    p: Heston,
    eps: int,
    s_bar: float,
    s_bar_e: float,
    c_m: float,
    c1: float = 0.0,
    c0: float = 0.0,
) -> dict:
    """Exit and entry thresholds for a position eps, carrying charge c_m (+ c1 v) and idle charge c0.

    The idle charge enters only through the net charge c_m - c0 (Proposition 7.14). Returns a dict with the
    exit/entry cases, thresholds in variance, perpetual fair rates (volatility, i.e. sqrt K_Q) and stationary
    percentiles.
    """
    net = c_m - c0
    alpha, beta = reward_coefficients(p, eps, s_bar, net, c1)
    ex = solve_exit(p, alpha, beta, net, s_bar)
    en = solve_entry(p, ex, s_bar, s_bar_e, net)
    out = {"alpha": alpha, "beta": beta, "exit_case": ex.case, "entry_case": en.case, "b": ex.b, "d": en.d}
    for key, thr in (("exit", ex.b), ("entry", en.d)):
        if thr is None:
            out[f"{key}_rate"] = np.nan
            out[f"{key}_pct"] = np.nan
        else:
            out[f"{key}_rate"] = float(np.sqrt(fair_rate(p, thr, "Q")))
            out[f"{key}_pct"] = float(stationary_cdf(p, thr))
    return out


def min_carry_short(p: Heston, s_bar: float) -> float:
    """c_m* = delta (s_bar + inf_v D(v)) for the short (Proposition 7.1, eq. 44); D is affine and increasing."""
    return p.delta * (s_bar + float(premium_D(p, 0.0)))


# ---------------------------------------------------------------- premium calibration (Section 7)
def premium_points(p: Heston) -> float:
    """Premium sqrt(K_Q(v_med)) - sqrt(K_P(v_med)) at the median of v under P, in volatility points."""
    vmed = float(stationary_ppf(p, 0.5))
    return 100.0 * (np.sqrt(fair_rate(p, vmed, "Q")) - np.sqrt(fair_rate(p, vmed, "P")))


def calibrate_premium(
    theta_p: float, gamma: float, kappa_p: float, delta: float, points: float
) -> Heston:
    """Reset kappa_Q (theta_Q = kappa_P theta_P / kappa_Q) so that the premium equals `points` volatility points."""

    def make(kq: float) -> Heston:
        return Heston(kq, kappa_p * theta_p / kq, kappa_p, theta_p, gamma, delta)

    fun = lambda kq: premium_points(make(kq)) - points
    kq = optimize.brentq(fun, 0.05, kappa_p - 1e-6, xtol=1e-13)
    return make(kq)
