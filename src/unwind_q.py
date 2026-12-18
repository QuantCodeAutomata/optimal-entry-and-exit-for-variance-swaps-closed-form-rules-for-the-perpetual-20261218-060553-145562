"""Degeneracy of the unwind problem under Q: martingale mark-to-market and stopping-time indifference.

Paper: Lemma 2.1 (A_t + Phi_0(t, v_t) is a Q-martingale), Proposition 2.2 (the discount factor cancels) and
Corollary 2.3 (every stopping time has the same expected discounted unwind value).
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from src.dated import phi0


def martingale(t: np.ndarray, a: np.ndarray, v: np.ndarray, kappa_q: float, theta_q: float, maturity: float, sigma2: float) -> np.ndarray:
    """M_t = A_t + Phi_0(t, v_t); t has shape (n_steps+1,), a and v have shape (n_steps+1, n_paths)."""
    return a + phi0(t[:, None], v, kappa_q, theta_q, maturity, sigma2)


def swap_mark(t: np.ndarray, a: np.ndarray, v: np.ndarray, r: float, notional: float, kappa_q: float, theta_q: float, maturity: float, sigma2: float) -> np.ndarray:
    """Mark-to-market Pi^T_t = e^{-r(T-t)} (N/T) (A_t + Phi_0(t, v_t)) of the dated swap (Proposition 2.2)."""
    return np.exp(-r * (maturity - t))[:, None] * notional / maturity * martingale(t, a, v, kappa_q, theta_q, maturity, sigma2)


def first_index(cond: np.ndarray) -> np.ndarray:
    """First row index at which cond (n_steps+1, n_paths) holds; the last row if it never holds (tau ^ T)."""
    hit = cond.any(axis=0)
    return np.where(hit, cond.argmax(axis=0), cond.shape[0] - 1)


@dataclass
class StoppingRules:
    """Stopping rules of Corollary 2.3 as functions (t, v, a) -> integer grid index of tau (tau <= T)."""

    rules: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = field(default_factory=dict)


def build_rules(maturity: float, theta_q: float, a_level: float, hi_mult: float = 1.2, lo_mult: float = 0.8) -> StoppingRules:
    """Deterministic times, hitting times of v and a hitting time of the accrued variance A.

    All are stopping times (the decision at index k uses only information up to k); paths that never trigger stop at T.
    """
    rules: dict[str, Callable] = {}
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        rules[f"deterministic tau={frac:g}T"] = lambda t, v, a, f=frac: np.full(v.shape[1], int(round(f * (len(t) - 1))))
    rules[f"first v > {hi_mult:g} theta_Q"] = lambda t, v, a: first_index(v > hi_mult * theta_q)
    rules[f"first v < {lo_mult:g} theta_Q"] = lambda t, v, a: first_index(v < lo_mult * theta_q)
    rules[f"first A > {a_level:.4f}"] = lambda t, v, a: first_index(a > a_level)
    rules["anticipating argmax M (not a stopping time)"] = None  # filled by the caller (needs M)
    return StoppingRules(rules)


@dataclass
class Accumulator:
    """Running count, sum and sum of squares for streaming Monte Carlo means and standard errors."""

    n: int = 0
    s: float | np.ndarray = 0.0
    s2: float | np.ndarray = 0.0

    def add(self, x: np.ndarray, axis: int = -1) -> None:
        self.n += x.shape[axis]
        self.s = self.s + x.sum(axis=axis)
        self.s2 = self.s2 + (x**2).sum(axis=axis)

    @property
    def mean(self):
        return self.s / self.n

    @property
    def se(self):
        var = np.maximum(self.s2 / self.n - self.mean**2, 0.0)
        return np.sqrt(var / self.n)


def evaluate_chunk(
    t: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    rules: StoppingRules,
    r: float,
    notional: float,
    kappa_q: float,
    theta_q: float,
    maturity: float,
    sigma2: float,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """Evaluate M_t on the grid and e^{-r tau} Pi^T_tau for every rule on one chunk of paths.

    Returns (M, payoffs by rule, max pathwise |e^{-r tau} Pi_tau - e^{-rT}(N/T) M_tau|), the last being the
    algebraic identity of Proposition 2.2 evaluated pathwise.
    """
    m = martingale(t, a, v, kappa_q, theta_q, maturity, sigma2)
    pi = swap_mark(t, a, v, r, notional, kappa_q, theta_q, maturity, sigma2)
    paths = np.arange(v.shape[1])
    payoffs: dict[str, np.ndarray] = {}
    max_err = 0.0
    for name, rule in rules.rules.items():
        idx = np.argmax(m, axis=0) if rule is None else rule(t, v, a)
        tau = t[idx]
        pay = np.exp(-r * tau) * pi[idx, paths]
        rhs = np.exp(-r * maturity) * notional / maturity * m[idx, paths]
        max_err = max(max_err, float(np.max(np.abs(pay - rhs))))
        payoffs[name] = pay
    return m, payoffs, max_err
