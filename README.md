# Optimal entry and exit for variance swaps: closed-form rules for the perpetual contract

Paper: J. Maeda, *Optimal entry and exit for variance swaps: closed-form rules for the perpetual contract*,
arXiv:2609.19102v4 [q-fin.MF], December 2026.

The repository replicates the paper's analysis of when to enter and exit a variance swap under Heston/CIR
dynamics: the degeneracy under the pricing measure (Section 2), the carry identity and exercise geometry of
the dated swap (Sections 3-4), the closed-form exit and entry thresholds of the perpetual contract
(Sections 6-7), the comparative statics in the carrying charge (Propositions 7.1, 7.6, 7.13, Theorem 7.10),
the opportunity cost of idle capital (Proposition 7.14, Table 3), the numerical free boundary of the dated
swap (Section 8.3, Figure 3) and the state-dependent carrying charge (Appendix B, Table 4).

No market data is used: every quantity is model-generated (closed forms, PDE solves, simulation of the CIR
variance). `data/generate_synthetic.py` holds the CIR path simulator.

## Layout

- `src/` - library modules (`config.py` holds every parameter; `perpetual.py` the closed-form exit/entry solvers;
  `admissible.py` the carrying-charge windows; `dated.py` and `pde.py` the dated swap and the variational-inequality
  solvers; `unwind_q.py` the Q-martingale checks; `diffusion_1d.py` the Brownian general-diffusion problem).
- `exp/` - one script per experiment (`exp1` ... `exp9`).
- `tests/` - pytest suite.
- `results/` - aggregate tables, metrics and static figures, and `RESULTS.md` (comparison with the paper).

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"     # tests (no market data is used)
python -m exp.exp1 --full                # 10^6 paths (default 2*10^5)
python -m exp.exp2                # likewise exp3 ... exp9
bash reproduce.sh                         # tests plus every experiment
```

| Experiment | Script | Paper content |
|---|---|---|
| 1 | `python -m exp.exp1 --full` | Lemma 2.1, Proposition 2.2, Corollary 2.3 |
| 2 | `python -m exp.exp2` | Propositions 3.1, 4.1, 4.3, Table 1 |
| 3 | `python -m exp.exp3` | Section 6, Figure 1 |
| 4 | `python -m exp.exp4` | Section 7.2, equations (51)-(53) |
| 5 | `python -m exp.exp5` | Propositions 7.1, 7.6, 7.13, Figure 2, Table 2 (about 11 minutes) |
| 6 | `python -m exp.exp6` | Theorem 7.10, Remarks 7.11-7.12 |
| 7 | `python -m exp.exp7` | Proposition 7.14, Table 3 |
| 8 | `python -m exp.exp8` | Section 8.3, Figure 3 (paper's grids up to 4000 x 3200) |
| 9 | `python -m exp.exp9` | Appendix B, Table 4 |

Each command overwrites its files in `results/`. Results and the paper comparison are in `results/RESULTS.md`.
