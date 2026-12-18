"""Integration tests of the experiment workflows (pure functions of exp/, no files written)."""

import numpy as np
import pytest

from exp import exp3, exp6, exp7, exp9


def test_exp3_figure1_panels_and_corollaries():
    for name, eps, c_m in (("long", 1, 0.0), ("short", -1, 0.004)):
        row, _ = exp3.panel(name, eps, c_m)
        assert row["b_star_fair_rate_pct"] == pytest.approx(20.3, abs=0.1)
        assert row["U_equals_h_on_exercise"]
        assert row["min_U_minus_max_h0"] >= -1e-12
    assert exp3.corollaries()["holds"].all()


def test_exp6_brownian_counterexample_remark_7_11():
    lo, hi = exp6.counterexample(0.0), exp6.counterexample(0.2)
    assert lo.b == pytest.approx(-0.265, abs=1e-3) and hi.b == pytest.approx(-0.226, abs=1e-3)
    assert lo.d == pytest.approx(0.210, abs=1e-3) and hi.d == pytest.approx(0.199, abs=1e-3)
    assert hi.b > lo.b and hi.d < lo.d
    assert hi.d - hi.b < np.log(2.0)


def test_exp6_monotone_payoff_moves_thresholds_together():
    lo, hi = exp6.monotone(0.0), exp6.monotone(0.2)
    assert hi.b > lo.b and hi.d > lo.d


def test_exp7_table3_rows_match_paper():
    t3 = exp7.table3(exp7.calibration82())
    assert np.allclose(t3["entry_rate_pct"].dropna(), t3["paper_entry_rate_pct"].dropna(), atol=0.01)
    assert t3.loc[t3.c0_bp == 130, "entry_case"].iloc[0] == "at_once"
    assert (t3.loc[t3.c0_bp >= 25, "exit_case"] == "never").all()


def test_exp9_table4_rows_match_paper():
    t4, _ = exp9.table4()
    assert np.allclose(t4["entry_rate_pct"], t4["paper_entry_rate_pct"], atol=0.01)
    assert (t4["entry_side"] == t4["paper_entry_side"]).all()
