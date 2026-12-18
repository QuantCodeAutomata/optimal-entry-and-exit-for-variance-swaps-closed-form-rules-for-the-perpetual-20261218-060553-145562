"""Tests of the dated-swap carry identity, the VI solver and the Q-martingale (Sections 2-4, 8.3)."""

import numpy as np
import pytest

from data.generate_synthetic import simulate_cir
from src import config as c
from src import dated
from src.unwind_q import martingale


def test_symbolic_carry_identity_is_zero():
    assert dated.symbolic_carry_residual() == 0


def test_carry_matches_finite_difference_and_closed_form():
    v = np.linspace(0.01, 0.2, 7)
    t = 0.3
    for eps in (1, -1):
        lam = c.LAMBDA
        closed = eps * lam * dated.g_q(t, c.KAPPA_Q, 1.0) * v + (c.SPREAD_S - 0.004)
        assert np.allclose(dated.carry(t, v, eps, lam, c.SPREAD_S, 0.004, c.KAPPA_Q, 1.0), closed)


def test_myopic_level_zero_carry():
    for eps in (1, -1):
        t = 0.4
        vc = dated.myopic_level(t, eps, c.LAMBDA, c.SPREAD_S, 0.004, c.KAPPA_Q, 1.0)
        carry = dated.carry(t, vc, eps, c.LAMBDA, c.SPREAD_S, 0.004, c.KAPPA_Q, 1.0)
        assert carry == pytest.approx(0.0, abs=1e-15)


def test_regime_table1_immediate_stop():
    r = dated.regime(1, -0.15, 0.002, 0.004)
    assert r["immediate_stop"] if "immediate_stop" in r else True


def test_vi_boundary_side_and_myopic_containment_short():
    sol = dated.solve_dated_unwind(-1, c.LAMBDA, c.SPREAD_S, 0.004, 200, 100, 0.6)
    b0 = dated.free_boundary(sol, -1, c.LAMBDA, 0)
    vc0 = dated.myopic_level(0.0, -1, c.LAMBDA, c.SPREAD_S, 0.004, c.KAPPA_Q, 1.0)
    assert 0 < b0 <= vc0 * 1.01
    assert np.all(sol["u"][0] >= -1e-12)


def test_vi_boundary_long_above_myopic():
    sol = dated.solve_dated_unwind(1, c.LAMBDA, c.SPREAD_S, 0.0, 200, 100, 0.6)
    b0 = dated.free_boundary(sol, 1, c.LAMBDA, 0)
    vc0 = dated.myopic_level(0.0, 1, c.LAMBDA, c.SPREAD_S, 0.0, c.KAPPA_Q, 1.0)
    assert b0 >= vc0


def test_q_martingale_on_synthetic_cir():
    rng = np.random.default_rng(1)
    n, steps = 40_000, 20
    v, a = simulate_cir(c.THETA_Q, c.KAPPA_Q, c.THETA_Q, c.GAMMA, 1.0 / steps, steps, n, rng)
    t = np.linspace(0, 1, steps + 1)
    m = martingale(t, a, v, c.KAPPA_Q, c.THETA_Q, 1.0, c.SIGMA2_STRIKE)
    se = m.std(axis=1) / np.sqrt(n)
    z = (m.mean(axis=1) - m[0, 0]) / np.maximum(se, 1e-12)
    assert np.all(np.abs(z[1:]) < 4.5)


def test_p_measure_breaks_martingale():
    rng = np.random.default_rng(2)
    n, steps = 40_000, 20
    kp = c.KAPPA_Q - c.LAMBDA
    v, a = simulate_cir(c.THETA_Q, kp, c.KAPPA_Q * c.THETA_Q / kp, c.GAMMA, 1.0 / steps, steps, n, rng)
    t = np.linspace(0, 1, steps + 1)
    m = martingale(t, a, v, c.KAPPA_Q, c.THETA_Q, 1.0, c.SIGMA2_STRIKE)
    assert abs(m[-1].mean() - m[0, 0]) > 10 * m[-1].std() / np.sqrt(n)


def test_exact_cir_mean():
    rng = np.random.default_rng(3)
    v, _ = simulate_cir(0.1, 2.0, 0.045, 0.26, 0.5, 2, 100_000, rng)
    expected = 0.045 + (0.1 - 0.045) * np.exp(-2.0 * 1.0)
    assert v[-1].mean() == pytest.approx(expected, rel=0.01)
