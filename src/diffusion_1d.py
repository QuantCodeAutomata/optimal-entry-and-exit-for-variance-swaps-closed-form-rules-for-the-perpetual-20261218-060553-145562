"""Starting-stopping problem (55) for Brownian motion with killing: thresholds and comparative statics (Section 7.3, Theorem 7.10).

X = sigma W, discount rate delta, F(x) = exp(theta x), G(x) = exp(-theta x), theta = sqrt(2 delta) / sigma.
The position pays the running reward ell(X) - c; the exit concession s_exit is paid when it is closed and the entry cost
s_entry when it is opened. The unwind region is (-inf, b] (G-type threshold) and the entry region [d, inf) (F-type).
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import optimize

Fn = Callable[[float], float]


def theta_of(sigma: float, delta: float) -> float:
    """theta = sqrt(2 delta) / sigma, the decay rate of F and G for Brownian motion."""
    assert sigma > 0 and delta > 0
    return float(np.sqrt(2.0 * delta) / sigma)


def piecewise_resolvent(breaks: tuple[float, ...], values: tuple[float, ...], c: float, sigma: float,
                        delta: float) -> tuple[Fn, Fn]:
    """w_bar(x) = E_x int_0^inf e^{-delta u}(ell(X_u) - c) du and its derivative for piecewise-constant ell.

    ell = values[i] on (breaks[i-1], breaks[i]) with breaks[-1] = -inf and breaks[len] = +inf, i.e. len(values) = len(breaks)+1.
    Uses the resolvent kernel e^{-theta |x-y|} / (sigma^2 theta) of (sigma^2/2) d^2 - delta.
    """
    assert len(values) == len(breaks) + 1
    th = theta_of(sigma, delta)
    edges = (-np.inf, *breaks, np.inf)
    kern = 1.0 / (sigma**2 * th)

    def parts(x: float, lo: float, hi: float) -> tuple[float, float]:
        left = (np.exp(-th * (x - min(hi, x))) - np.exp(-th * (x - lo))) / th if lo < x else 0.0
        right = (np.exp(-th * (max(lo, x) - x)) - np.exp(-th * (hi - x))) / th if hi > x else 0.0
        return left, right

    def wbar(x: float) -> float:
        tot = 0.0
        for i, v in enumerate(values):
            left, right = parts(x, edges[i], edges[i + 1])
            tot += (v - c) * (left + right)
        return kern * tot

    def dwbar(x: float) -> float:
        tot = 0.0
        for i, v in enumerate(values):
            left, right = parts(x, edges[i], edges[i + 1])
            tot += (v - c) * th * (right - left)
        return kern * tot

    return wbar, dwbar


def linear_resolvent(slope: float, intercept: float, c: float, delta: float) -> tuple[Fn, Fn]:
    """w_bar for ell(x) = slope * x + intercept: E_x int e^{-delta u}(ell(X_u) - c) du = (slope x + intercept - c) / delta."""
    return (lambda x: (slope * x + intercept - c) / delta), (lambda x: slope / delta)


def reflect(wbar: Fn, dwbar: Fn) -> tuple[Fn, Fn]:
    """Resolvent of the reflected problem X -> -X, ell(x) -> ell(-x)."""
    return (lambda x: wbar(-x)), (lambda x: -dwbar(-x))


@dataclass(frozen=True)
class Thresholds1D:
    """Unwind threshold b, entry threshold d (None if absent) and the optimal exit objective values."""

    b: float
    d: float | None
    theta: float
    delta: float
    s_exit: float
    s_entry: float
    wbar: Fn
    dwbar: Fn

    def w(self, x: float) -> float:
        """Value of holding the position: -s_exit on the exercise region, continuation formula above b."""
        if x <= self.b:
            return -self.s_exit
        return self.wbar(x) - (self.wbar(self.b) + self.s_exit) * np.exp(-self.theta * (x - self.b))

    def rho(self, x: float) -> float:
        """Entry obstacle rho = w - s_entry (equals -(s_exit + s_entry) on the exercise region)."""
        return self.w(x) - self.s_entry

    def expected_discounted_time(self, x: float) -> float:
        """T_b(x) = (1/delta)(1 - G(x)/G(b)) for x > b, else 0 (Theorem 7.10(ii))."""
        if x <= self.b:
            return 0.0
        return (1.0 - np.exp(-self.theta * (x - self.b))) / self.delta



def _roots(fun: Fn, grid: np.ndarray) -> list[float]:
    vals = np.array([fun(x) for x in grid])
    out = []
    for i in np.where(vals[:-1] * vals[1:] < 0)[0]:
        out.append(float(optimize.brentq(fun, grid[i], grid[i + 1], xtol=1e-14)))
    return out


def solve_thresholds(wbar: Fn, dwbar: Fn, sigma: float, delta: float, s_exit: float, s_entry: float,
                     lo: float = -6.0, hi: float = 6.0, n: int = 4001) -> Thresholds1D:
    """Unwind threshold b from the first-order condition (64) and entry threshold d from (65).

    b minimises (w_bar(b) + s_exit)/G(b) (first-order condition w_bar' + theta (w_bar + s_exit) = 0);
    d maximises Upsilon(x) = rho(x)/F(x) over x > b (first-order condition w' - theta rho = 0).
    """
    th = theta_of(sigma, delta)
    grid = np.linspace(lo, hi, n)
    foc_b = lambda b: dwbar(b) + th * (wbar(b) + s_exit)
    roots = _roots(foc_b, grid)
    assert roots, "no unwind threshold in the search interval"
    phi = lambda b: (wbar(b) + s_exit) * np.exp(th * b)
    b = min(roots, key=phi)
    pre = Thresholds1D(b, None, th, delta, s_exit, s_entry, wbar, dwbar)
    dgrid = np.linspace(b, hi, n)
    foc_d = lambda x: (dwbar(x) + th * (wbar(b) + s_exit) * np.exp(-th * (x - b))) - th * pre.rho(x)
    cands = _roots(foc_d, dgrid[1:])
    ups = lambda x: pre.rho(x) * np.exp(-th * x)
    cands = [x for x in cands if ups(x) > 0]
    d = max(cands, key=ups) if cands else None
    return Thresholds1D(b, d, th, delta, s_exit, s_entry, wbar, dwbar)
