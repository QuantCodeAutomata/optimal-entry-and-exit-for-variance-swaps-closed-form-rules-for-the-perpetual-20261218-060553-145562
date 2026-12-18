# Guide for contributors

Replication of J. Maeda, *Optimal entry and exit for variance swaps: closed-form rules for the perpetual contract*
(arXiv:2609.19102v4). Heston/CIR variance, closed-form perpetual entry/exit thresholds, dated-swap free boundary.
All data are model-generated; no market-data API is used, so there is no `data/data_loader.py` and no `.env.example`.

## Layout
- `src/` flat library modules; `src/config.py` holds every parameter (module-level variables, each with unit and paper source).
- `exp/exp1.py` ... `exp/exp9.py` experiment scripts (`python -m exp.expN` from the repository root).
- `data/generate_synthetic.py` CIR path simulator (exact noncentral chi-square transitions) used by Experiments 1 and 9.
- `tests/` pytest suite (unit tests on closed forms and solvers, plus integration tests that call the pure functions of the experiments).
- `results/` aggregate CSV/JSON tables and static PNG figures plus `RESULTS.md`.

## Commands
```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"   # full suite (no test needs market data)
python -m exp.exp1 --full               # paper configuration of Experiment 1 (10^6 paths); default is 2*10^5
python -m exp.exp2                      # likewise exp3 ... exp9 (exp5 takes about 11 minutes)
bash reproduce.sh                       # tests and every experiment
```

## Conventions
- Parameters only in `src/config.py`; deviations from the paper only in `results/RESULTS.md`.
- Never commit raw or derived time series or `.html` plots; `results/` holds only aggregate tables and `.png` figures.
- Experiments overwrite their files in `results/`. After a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
- If market data is ever added, load it only through `data/data_loader.py`, keep API keys in an uncommitted `.env`.
