"""Experiment 1: degeneracy of the unwind problem under Q (Lemma 2.1, Proposition 2.2, Corollary 2.3).

Run: python -m exp.exp1 [--full]
"""

import argparse
import resource

import numpy as np
import pandas as pd

from data.generate_synthetic import simulate_chunks
from src import config as c
from src.dated import phi0
from src.reporting import save_metrics, save_table
from src.unwind_q import Accumulator, build_rules, evaluate_chunk

ANTICIPATING = "not a stopping time"


def run_measure(kappa: float, theta: float, n_paths: int, label: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Simulate CIR paths with (kappa, theta) and test the martingale and the stopping-time payoffs."""
    kappa_p = c.KAPPA_Q - c.LAMBDA
    v0 = c.KAPPA_Q * c.THETA_Q / kappa_p  # theta_P, the Section 8.1 inception state
    n_steps = int(round(c.EXP1_N_STEPS * c.T_MATURITY))
    dt = c.T_MATURITY / n_steps
    t = np.linspace(0.0, c.T_MATURITY, n_steps + 1)
    m0 = float(phi0(0.0, v0, c.KAPPA_Q, c.THETA_Q, c.T_MATURITY, c.SIGMA2_STRIKE))
    pi0 = np.exp(-c.RISK_FREE_RATE * c.T_MATURITY) * c.NOTIONAL / c.T_MATURITY * m0
    pi0 = c.NOTIONAL / c.T_MATURITY * m0 * np.exp(-c.RISK_FREE_RATE * c.T_MATURITY)
    rules = build_rules(c.T_MATURITY, c.THETA_Q, c.EXP1_A_LEVEL, c.EXP1_HI_MULT, c.EXP1_LO_MULT)
    m_acc = Accumulator()
    pay_acc: dict[str, Accumulator] = {k: Accumulator() for k in rules.rules}
    max_err = 0.0
    for v, a in simulate_chunks(v0, kappa, theta, c.GAMMA, dt, n_steps, n_paths, c.EXP1_CHUNK, c.EXP1_SEED):
        m, pays, err = evaluate_chunk(
            t, v, a, rules, c.RISK_FREE_RATE, c.NOTIONAL, c.KAPPA_Q, c.THETA_Q, c.T_MATURITY, c.SIGMA2_STRIKE
        )
        m_acc.add(m, axis=1)
        for k, x in pays.items():
            pay_acc[k].add(x)
        max_err = max(max_err, err)
    grid = [int(round(f * n_steps)) for f in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)]
    mart = pd.DataFrame(
        {
            "measure": label,
            "t": t[grid],
            "E_M_t": m_acc.mean[grid],
            "se": m_acc.se[grid],
            "M_0": m0,
            "z_score": (m_acc.mean[grid] - m0) / np.maximum(m_acc.se[grid], 1e-300),
        }
    )
    stop = pd.DataFrame(
        [
            {
                "measure": label,
                "rule": k,
                "E_discounted_unwind": acc.mean,
                "se": acc.se,
                "Pi_T_0": pi0,
                "z_score": (acc.mean - pi0) / max(acc.se, 1e-300),
            }
            for k, acc in pay_acc.items()
        ]
    )
    return mart, stop, {"max_pathwise_identity_error": max_err, "n_paths": n_paths, "M_0": m0, "Pi_T_0": pi0}


def spread(stop: pd.DataFrame, label: str) -> float:
    """Max minus min of E[e^{-r tau} Pi_tau] over the genuine stopping rules of one measure."""
    s = stop[(stop["measure"] == label) & ~stop["rule"].str.contains(ANTICIPATING)]["E_discounted_unwind"]
    return float(s.max() - s.min())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the full number of paths")
    n_paths = c.EXP1_PATHS_FULL if parser.parse_args().full else c.EXP1_N_PATHS
    kappa_p = c.KAPPA_Q - c.LAMBDA
    theta_p = c.KAPPA_Q * c.THETA_Q / kappa_p
    mq, sq, infoq = run_measure(c.KAPPA_Q, c.THETA_Q, n_paths, "Q")
    mp, sp_, _ = run_measure(kappa_p, theta_p, n_paths, "P")
    stop = pd.concat([sq, sp_])
    save_table(pd.concat([mq, mp]), "exp1_martingale")
    save_table(stop, "exp1_stopping_times")
    q_rules = sq[~sq["rule"].str.contains(ANTICIPATING)]
    anticip = sq[sq["rule"].str.contains(ANTICIPATING)]["E_discounted_unwind"].iloc[0]
    save_metrics(
        {
            "Q_max_abs_z_martingale": float(mq["z_score"].abs().max()),
            "Q_max_abs_z_stopping_times": float(q_rules["z_score"].abs().max()),
            "Q_spread_across_stopping_times": spread(stop, "Q"),
            "Q_max_se": float(q_rules["se"].max()),
            "P_spread_across_stopping_times": spread(stop, "P"),
            "P_E_M_T_minus_M_0": float(mp["E_M_t"].iloc[-1] - mp["M_0"].iloc[-1]),
            "Q_anticipating_excess_over_Pi0": float(anticip - infoq["Pi_T_0"]),
            **{f"Q_{k}": v for k, v in infoq.items()},
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        },
        "exp1_metrics",
    )
    print(pd.concat([mq, mp]).to_string())
    print(stop.to_string())


if __name__ == "__main__":
    main()
