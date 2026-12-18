"""Dated (fixed-maturity) variance swap: mark-to-market, carry identity, myopic level, exercise geometry.

Paper: Section 2 (Lemma 2.1, Proposition 2.2), Section 3 (Proposition 3.1), Section 4 (Propositions 4.1, 4.3,
Table 1) and Section 8.3 (free boundary of the variational inequality (61), strike map (60)).
"""

from typing import Callable

import numpy as np
import sympy as sp

from src import config
from src.pde import boundary_from_set, solve_dated_vi


def g_q(t, kappa_q: float, maturity: float):
    """g_Q(t) = (1 - exp(-kappa_Q (T - t))) / kappa_Q (eq. 9)."""
    return (1.0 - np.exp(-kappa_q * (maturity - np.asarray(t, dtype=float)))) / kappa_q


def phi0(t, v, kappa_q: float, theta_q: float, maturity: float, sigma2: float):
    """Phi_0(t, v) = theta_Q (T-t) - T Sigma^2 + g_Q(t)(v - theta_Q) (eq. 10)."""
    return theta_q * (maturity - t) - maturity * sigma2 + g_q(t, kappa_q, maturity) * (v - theta_q)


def phi(t, v, eps: int, s: float, kappa_q: float, theta_q: float, maturity: float, sigma2: float):
    """Obstacle Phi(t, v) = eps Phi_0(t, v) - s (T - t) (eq. 16)."""
    return eps * phi0(t, v, kappa_q, theta_q, maturity, sigma2) - s * (maturity - t)


def carry(t, v, eps: int, lam: float, s: float, c_m: float, kappa_q: float, maturity: float, c1: float = 0.0):
    """Closed-form carry A Phi(t, v) = [eps lambda g_Q(t) - c_1] v + (s - c_m) (eq. 21; eq. 73 for c_1 != 0)."""
    return (eps * lam * g_q(t, kappa_q, maturity) - c1) * v + (s - c_m)


def myopic_level(t, eps: int, lam: float, s: float, c_m: float, kappa_q: float, maturity: float):
    """Zero-carry level v_c(t) = (c_m - s) / (eps lambda g_Q(t)) (eq. 22)."""
    return (c_m - s) / (eps * lam * g_q(t, kappa_q, maturity))


def fair_strike(t, v, kappa_q: float, theta_q: float, maturity: float):
    """Fair variance strike xi(t, v) = theta_Q + (v - theta_Q) g_Q(t)/(T - t) (eq. 60)."""
    return theta_q + (np.asarray(v, dtype=float) - theta_q) * g_q(t, kappa_q, maturity) / (maturity - t)


def symbolic_carry_residual() -> sp.Expr:
    """Residual of A Phi - [eps lambda g_Q v + (s - c_m)] computed symbolically (Proposition 4.1).

    A Phi = d_t Phi + L_P Phi + (eps v - c_m) with L_P = (gamma^2/2) v d_vv + kappa_P (theta_P - v) d_v and the
    affine link kappa_P theta_P = kappa_Q theta_Q, lambda = kappa_Q - kappa_P. Returns the simplified residual (0).
    """
    t, v, T, kq, tq, kp, gam, eps, s, cm, sig2 = sp.symbols("t v T kappa_Q theta_Q kappa_P gamma eps s c_m Sigma2")
    g = (1 - sp.exp(-kq * (T - t))) / kq
    ph = eps * (tq * (T - t) - T * sig2 + g * (v - tq)) - s * (T - t)
    tp = kq * tq / kp  # affine link
    a_phi = sp.diff(ph, t) + gam**2 / 2 * v * sp.diff(ph, v, 2) + kp * (tp - v) * sp.diff(ph, v) + eps * v - cm
    lam = kq - kp
    return sp.simplify(a_phi - (eps * lam * g * v + (s - cm)))


def regime(eps: int, lam: float, s: float, c_m: float) -> dict:
    """Sign analysis of A Phi over v > 0 (Table 1): continuation side, requirement and stopping behaviour.

    Returns dict with `ex_lam` = sign(eps lambda), `exercise_side` in {'lower','upper','none','all'} for the
    region where A Phi < 0 (the only place where stopping can be optimal), and `immediate` flag (tau* = 0).
    """
    el = eps * lam
    if el < 0:
        if s > c_m:
            return {"eps_lambda_sign": -1, "exercise_side": "upper", "continuation": "v < b_T(t)", "immediate": False}
        return {"eps_lambda_sign": -1, "exercise_side": "all", "continuation": "empty", "immediate": True}
    if el > 0:
        if c_m > s:
            return {"eps_lambda_sign": 1, "exercise_side": "lower", "continuation": "v > b_T(t)", "immediate": False}
        return {"eps_lambda_sign": 1, "exercise_side": "none", "continuation": "everywhere", "immediate": False}
    return {"eps_lambda_sign": 0, "exercise_side": "all" if c_m > s else "none", "continuation": "-", "immediate": c_m > s}


def solve_dated_unwind(
    eps: int,
    lam: float,
    s: float,
    c_m: float,
    n_v: int,
    n_t: int,
    v_max: float,
    kappa_q: float = config.KAPPA_Q,
    theta_q: float = config.THETA_Q,
    gamma: float = config.GAMMA,
    maturity: float = config.T_MATURITY,
    c1: float = 0.0,
    keep_all: bool = True,
) -> dict:
    """Solve the strike-free variational inequality (20)/(61) for the dated swap with the affine link.

    Returns the output of `solve_dated_vi` plus the model parameters (`kappa_p`, `theta_p`).
    """
    kappa_p = kappa_q - lam
    theta_p = kappa_q * theta_q / kappa_p
    forcing: Callable[[float, np.ndarray], np.ndarray] = lambda t, v: carry(t, v, eps, lam, s, c_m, kappa_q, maturity, c1)
    out = solve_dated_vi(kappa_p, theta_p, gamma, maturity, forcing, n_v, n_t, v_max, keep_all)
    out.update(kappa_p=kappa_p, theta_p=theta_p)
    return out


def free_boundary(sol: dict, eps: int, lam: float, i_t: int) -> float:
    """Free boundary b_T(t_i) of a solved dated problem; side is set by sign(eps lambda)."""
    side = "lower" if eps * lam > 0 else "upper"
    return boundary_from_set(sol["v"], sol["u"][i_t], sol["ex"][i_t], side)


def carry_finite_difference(
    t: np.ndarray,
    v: np.ndarray,
    eps: int,
    lam: float,
    s: float,
    c_m: float,
    sigma2: float,
    kappa_q: float = config.KAPPA_Q,
    theta_q: float = config.THETA_Q,
    gamma: float = config.GAMMA,
    maturity: float = config.T_MATURITY,
    h: float = 1e-4,
) -> np.ndarray:
    """A Phi = d_t Phi + L_P Phi + (eps v - c_m) by central finite differences of Phi (Section 4)."""
    kappa_p = kappa_q - lam
    theta_p = kappa_q * theta_q / kappa_p

    def f(tt, vv):
        return phi(tt, vv, eps, s, kappa_q, theta_q, maturity, sigma2)

    ft = (f(t + h, v) - f(t - h, v)) / (2 * h)
    fv = (f(t, v + h) - f(t, v - h)) / (2 * h)
    fvv = (f(t, v + h) - 2 * f(t, v) + f(t, v - h)) / h**2
    return ft + 0.5 * gamma**2 * v * fvv + kappa_p * (theta_p - v) * fv + eps * v - c_m


def boundary_curve(sol: dict, eps: int, lam: float) -> np.ndarray:
    """Free boundary b_T(t_i) on every time node of a solved dated problem (nan where the exercise set is empty)."""
    return np.array([free_boundary(sol, eps, lam, i) for i in range(len(sol["t"]))])


def evaluate_boundary_policy(
    v: np.ndarray,
    dt: float,
    t_grid: np.ndarray,
    bound: np.ndarray,
    shift: float,
    eps: int,
    lam: float,
    s: float,
    c_m: float,
    a0: float,
    kappa_q: float = config.KAPPA_Q,
    theta_q: float = config.THETA_Q,
    maturity: float = config.T_MATURITY,
    sigma2: float = config.SIGMA2_STRIKE,
) -> float:
    """Monte Carlo value of objective (15) at (0, a0, v_0) for the rule 'unwind when v crosses shift * b_T(t)'.

    v has shape (n_steps+1, n_paths) (variance paths under P on the grid t_grid, which bound is defined on). The
    running term eps*int v du is a trapezoid sum; unwinding is forced at T. The state A enters only through eps*a0.
    """
    lower_set = eps * lam > 0
    b = np.where(np.isnan(bound), -np.inf if lower_set else np.inf, shift * bound)[:, None]
    cond = (v <= b) if lower_set else (v >= b)
    cond[-1] = True
    idx = cond.argmax(axis=0)
    paths = np.arange(v.shape[1])
    cum = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(0.5 * (v[1:] + v[:-1]) * dt, axis=0)])
    tau = t_grid[idx]
    total = eps * (a0 + cum[idx, paths]) + eps * phi0(tau, v[idx, paths], kappa_q, theta_q, maturity, sigma2)
    total = total - s * (maturity - tau) - c_m * tau
    return float(total.mean())
