"""Tests of the perpetual closed forms (Sections 6-7, Appendix B) against the paper's stated values."""

import numpy as np
import pytest

from src import config as c
from src.perpetual import (
    F, G, dF, dG, calibrate_premium, fair_rate, from_link, min_carry_short, premium_D, premium_points,
    reduced_reward, reward_coefficients, solve_exit, stationary_cdf, thresholds,
)


@pytest.fixture(scope="module")
def base():
    return from_link(c.KAPPA_Q, c.THETA_Q, c.LAMBDA, c.GAMMA, c.DELTA)


@pytest.fixture(scope="module")
def cal43():
    return calibrate_premium(c.CAL43_THETA_P, c.CAL43_GAMMA, c.CAL43_KAPPA_P, c.DELTA, 3.0)


def test_link_parameters(base):
    assert base.kappa_p == pytest.approx(2.15)
    assert base.theta_p == pytest.approx(0.0419, abs=1e-4)


def test_kummer_derivative_identities(base):
    v, h = 0.04, 1e-6
    assert dF(base, v) == pytest.approx((F(base, v + h) - F(base, v - h)) / (2 * h), rel=1e-6)
    assert dG(base, v) == pytest.approx((G(base, v + h) - G(base, v - h)) / (2 * h), rel=1e-6)
    assert dF(base, v) > 0 > dG(base, v)


def test_reward_is_affine_with_sign_of_minus_eps_lambda(base):
    for eps in (1, -1):
        _, beta = reward_coefficients(base, eps, c.S_BAR, 0.0)
        assert np.sign(beta) == np.sign(-eps * base.lam)
    v = np.linspace(0.01, 0.2, 5)
    h = reduced_reward(base, -1, c.S_BAR, 0.004, v)
    assert np.allclose(np.diff(h, 2), 0.0, atol=1e-14)


def test_fair_rate_and_premium_consistency(base):
    v = 0.05
    k = fair_rate(base, v, "Q")
    assert k == pytest.approx(base.theta_q + base.delta * (v - base.theta_q) / (base.delta + base.kappa_q))
    assert premium_D(base, v) == pytest.approx(k / base.delta - (base.theta_p / base.delta + (v - base.theta_p) / (base.delta + base.kappa_p)))


def test_exit_smooth_pasting_figure1(base):
    for eps, c_m, lo, hi in ((1, 0.0, 0.15, 0.17), (-1, 0.004, 0.15, 0.17)):
        a, b = reward_coefficients(base, eps, c.S_BAR, c_m)
        sol = solve_exit(base, a, b, c_m, c.S_BAR)
        assert lo < np.sqrt(sol.b) < hi
        assert 100 * np.sqrt(fair_rate(base, sol.b, "Q")) == pytest.approx(20.3, abs=0.1)


def test_exit_degenerate_branches(base):
    a, b = reward_coefficients(base, 1, c.S_BAR, 0.004)
    assert solve_exit(base, a, b, 0.004, c.S_BAR).case == "immediate"
    a, b = reward_coefficients(base, -1, c.S_BAR, 0.0)
    assert solve_exit(base, a, b, 0.0, c.S_BAR).case == "never"


def test_exit_threshold_independent_of_strike_and_lambda_zero(base):
    p0 = from_link(c.KAPPA_Q, c.THETA_Q, 0.0, c.GAMMA, c.DELTA)
    _, beta = reward_coefficients(p0, 1, c.S_BAR, 0.0)
    assert beta == pytest.approx(0.0, abs=1e-15)


def test_premium_calibration_three_points(cal43):
    assert cal43.kappa_q == pytest.approx(1.503, abs=1e-3)
    assert cal43.theta_q == pytest.approx(0.0584, abs=1e-4)
    assert premium_points(cal43) == pytest.approx(3.0, abs=1e-9)
    assert 1e4 * min_carry_short(cal43, c.S_BAR) == pytest.approx(117.0, abs=0.5)


def test_entry_cross_check_calibration43():
    cal43 = from_link(c.CAL43_KAPPA_Q_3PT, c.CAL43_THETA_Q_3PT, c.CAL43_LAMBDA_3PT, c.CAL43_GAMMA, c.DELTA)
    for c_m_bp, d_paper in ((200, 0.12161), (300, 0.16745)):
        r = thresholds(cal43, -1, c.CAL43_S_BAR, c.CAL43_S_BAR, c_m_bp * 1e-4)
        assert r["d"] == pytest.approx(d_paper, abs=2e-5)
        assert r["d"] > r["b"]


def test_both_thresholds_increase_in_carrying_charge(cal43):
    prev = None
    for bp in (125, 150, 175, 200):
        r = thresholds(cal43, -1, c.CAL43_S_BAR, c.CAL43_S_BAR, bp * 1e-4)
        if prev is not None:
            assert r["b"] > prev["b"] and r["d"] > prev["d"]
        prev = r


def test_idle_charge_equivalence_proposition_7_14():
    p = from_link(c.CAL82_KAPPA_Q, c.CAL82_THETA_Q, c.CAL82_LAMBDA, c.CAL82_GAMMA, c.DELTA)
    a = thresholds(p, -1, c.S_BAR, c.S_BAR_E, 0.012, c0=0.0020)
    b = thresholds(p, -1, c.S_BAR, c.S_BAR_E, 0.010)
    assert a["d"] == pytest.approx(b["d"], abs=1e-14) and a["b"] == pytest.approx(b["b"], abs=1e-14)
    t = thresholds(p, -1, c.S_BAR, c.S_BAR_E, 0.012, c0=0.0)
    assert 100 * t["entry_rate"] == pytest.approx(22.62, abs=0.01)
    assert 100 * t["exit_rate"] == pytest.approx(18.20, abs=0.01)
    assert 1e4 * min_carry_short(p, c.S_BAR) == pytest.approx(95.7, abs=0.1)


def test_entry_at_once_and_never_branches():
    p = from_link(c.CAL82_KAPPA_Q, c.CAL82_THETA_Q, c.CAL82_LAMBDA, c.GAMMA, c.DELTA)
    assert thresholds(p, -1, c.S_BAR, c.S_BAR_E, 0.012, c0=0.0140)["entry_case"] == "at_once"
    assert thresholds(p, -1, c.S_BAR, c.S_BAR_E, 0.012, c0=0.0030)["exit_case"] == "never"


def test_state_dependent_charge_changes_only_beta(cal43):
    p0 = from_link(cal43.kappa_p, cal43.theta_p, 0.0, c.CAL43_GAMMA, c.DELTA)
    _, beta = reward_coefficients(p0, -1, c.S_BAR, 0.0, c1=0.3)
    assert beta == pytest.approx(0.3 / (c.DELTA + p0.kappa_p))
    r = thresholds(p0, -1, c.S_BAR, c.S_BAR_E, -0.012, c1=0.3)
    assert r["entry_case"] == "lower" and r["entry_pct"] < 0.1


def test_stationary_cdf_monotone(base):
    q = stationary_cdf(base, np.linspace(0.001, 0.3, 50))
    assert np.all(np.diff(q) > 0) and 0 < q[0] and q[-1] < 1
