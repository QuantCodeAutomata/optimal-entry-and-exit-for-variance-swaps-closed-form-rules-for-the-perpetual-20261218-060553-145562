"""Finite-difference machinery for CIR obstacle problems (Section 8.3).

Fully implicit scheme with upwinded drift and Howard (policy) iteration on the exercise set; v = 0 and the
truncation boundary are degenerate transport rows (no diffusion term).
"""

from typing import Callable, Optional

import numpy as np
from scipy.linalg import solve_banded


def cir_generator(v: np.ndarray, kappa: float, theta: float, gamma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tridiagonal matrix of L = (gamma^2/2) v d_vv + kappa (theta - v) d_v on a uniform grid.

    Returns (lower, diag, upper) so that (L u)_i = lower_i u_{i-1} + diag_i u_i + upper_i u_{i+1}.
    Drift is upwinded; the diffusion term is dropped at the two end nodes.
    """
    dv = v[1] - v[0]
    n = len(v)
    diff = np.where((np.arange(n) > 0) & (np.arange(n) < n - 1), 0.5 * gamma**2 * v / dv**2, 0.0)
    mu = kappa * (theta - v)
    pos = mu > 0.0
    lower = diff + np.where(pos, 0.0, -mu / dv)
    upper = diff + np.where(pos, mu / dv, 0.0)
    diag = -2.0 * diff + np.where(pos, -mu / dv, mu / dv)
    return lower, diag, upper


def _banded(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray) -> np.ndarray:
    ab = np.zeros((3, len(diag)))
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]
    return ab


def _apply(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = diag * u
    out[1:] += lower[1:] * u[:-1]
    out[:-1] += upper[:-1] * u[1:]
    return out


def solve_obstacle_step(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
    obstacle: np.ndarray,
    exercise: Optional[np.ndarray] = None,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve min{A u - rhs, u - obstacle} = 0 for a tridiagonal M-matrix A by Howard iteration.

    Returns the solution u and the boolean exercise set {u = obstacle}.
    """
    n = len(rhs)
    ex = np.zeros(n, dtype=bool) if exercise is None else exercise.copy()
    for _ in range(max_iter):
        lo = np.where(ex, 0.0, lower)
        di = np.where(ex, 1.0, diag)
        up = np.where(ex, 0.0, upper)
        b = np.where(ex, obstacle, rhs)
        u = solve_banded((1, 1), _banded(lo, di, up), b)
        resid = _apply(lower, diag, upper, u) - rhs
        gap = u - obstacle
        new_ex = np.where(ex, gap <= resid + 1e-13, gap < resid - 1e-13)
        if np.array_equal(new_ex, ex):
            return u, ex
        ex = new_ex
    raise RuntimeError("Howard iteration did not converge")


def solve_dated_vi(
    kappa_p: float,
    theta_p: float,
    gamma: float,
    maturity: float,
    forcing: Callable[[float, np.ndarray], np.ndarray],
    n_v: int,
    n_t: int,
    v_max: float,
    keep_all: bool = True,
) -> dict:
    """Solve min{-u_t - L_P u - f(t, v), u} = 0, u(T, .) = 0 backwards in time (eq. 20 / 61).

    `forcing(t, v)` returns f on the grid. Returns dict with grid `v`, times `t` (ascending), array `u` of
    shape (n_t+1, n_v+1) (if keep_all, else only the t=0 row) and the boolean exercise sets `ex`.
    """
    v = np.linspace(0.0, v_max, n_v + 1)
    t = np.linspace(0.0, maturity, n_t + 1)
    dt = maturity / n_t
    lower, diag, upper = cir_generator(v, kappa_p, theta_p, gamma)
    a_lo, a_di, a_up = -lower, 1.0 / dt - diag, -upper
    u = np.zeros_like(v)
    ex = np.ones_like(v, dtype=bool)
    zeros = np.zeros_like(v)
    us = np.empty((n_t + 1, n_v + 1)) if keep_all else None
    exs = np.empty((n_t + 1, n_v + 1), dtype=bool) if keep_all else None
    if keep_all:
        us[n_t], exs[n_t] = u, ex
    for n in range(n_t - 1, -1, -1):
        rhs = u / dt + forcing(t[n], v)
        u, ex = solve_obstacle_step(a_lo, a_di, a_up, rhs, zeros, ex)
        if keep_all:
            us[n], exs[n] = u, ex
    return {"v": v, "t": t, "u": us if keep_all else u, "ex": exs if keep_all else ex}


def solve_stationary_vi(
    kappa_p: float,
    theta_p: float,
    gamma: float,
    delta: float,
    obstacle: np.ndarray,
    v: np.ndarray,
    running: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve min{-L_P J + delta J - running, J - obstacle} = 0 on grid v (stationary delta-discounted problem).

    Returns (J, contact set {J = obstacle}).
    """
    lower, diag, upper = cir_generator(v, kappa_p, theta_p, gamma)
    rhs = np.zeros_like(v) if running is None else running
    ex0 = obstacle > 0.0
    return solve_obstacle_step(-lower, delta - diag, -upper, rhs, obstacle, ex0)


def boundary_from_set(v: np.ndarray, u: np.ndarray, ex: np.ndarray, side: str) -> float:
    """Free-boundary location from an exercise set that is a lower ('lower') or upper ('upper') interval.

    Uses the smooth-fit behaviour u ~ c (v - b)^2 near the boundary: sqrt(u) is extrapolated linearly from the two
    first continuation nodes to zero. Returns nan if the exercise set is empty and the grid edge if it is all of v.
    """
    if not ex.any():
        return float("nan")
    if ex.all():
        return float(v[-1] if side == "lower" else v[0])
    if side == "lower":
        i = int(np.max(np.where(ex)[0]))
        j, k = i + 1, i + 2
    else:
        i = int(np.min(np.where(ex)[0]))
        j, k = i - 1, i - 2
    dv = v[1] - v[0]
    if 0 <= k < len(v) and u[j] > 0 and u[k] > 0:
        s1, s2 = np.sqrt(u[j]), np.sqrt(u[k])
        slope = (s2 - s1) / (v[k] - v[j])
        if slope != 0.0:
            b = v[j] - s1 / slope
            if min(v[i], v[j]) - 1e-12 <= b <= max(v[i], v[j]) + 1e-12:
                return float(b)
    return float(v[i] + (dv / 2 if side == "lower" else -dv / 2))
