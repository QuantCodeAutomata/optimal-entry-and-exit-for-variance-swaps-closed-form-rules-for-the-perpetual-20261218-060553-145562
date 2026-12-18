# Results: Optimal entry and exit for variance swaps: closed-form rules for the perpetual contract

Paper: J. Maeda, *Optimal entry and exit for variance swaps: closed-form rules for the perpetual contract*, arXiv:2609.19102v4 [q-fin.MF], December 2026.

All results are model-generated (closed forms, finite-difference variational-inequality solves, Monte Carlo of the CIR variance); the paper uses no market data and neither does this replication. Units: variances in annual variance units; "bp" of a holding cost or concession means variance units / 10,000 (20 bp = 0.0020), as in Section 8.1. Verdict thresholds: *reproduced* = within the paper's reported range or within 10% of its value with the same sign and the qualitative statement holds; *not reproduced* = opposite sign or >50% off; otherwise *partially reproduced*. Percentiles are of the stationary Gamma(shape nu, rate varsigma) law under P.

Configuration actually run: every experiment at the paper's configuration. Exp 1 used `--full` (10^6 paths, 100 steps/year, exact noncentral chi-square transitions); Exp 8 used the paper's grids (500x400 and 4000x3200). Nothing was reduced for runtime.

## Experiment 1 - Degeneracy of the unwind problem under Q (`results/exp1_*`)

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| E^Q[A_t + Phi0(t,v_t)] constant in t (Lemma 2.1) | constant | max abs z-score vs M_0 over t grid = 1.16 (`exp1_martingale.csv`) | reproduced |
| E^Q[e^{-r tau} Pi_tau] equal across stopping times (Prop. 2.2, Cor. 2.3) | equal to Pi_0 | spread 2.5e-5 vs Pi_0 = 4.27e-5; max abs z = 1.47 over 8 rules (deterministic times, v hitting rules, accrued-variance hitting rule) (`exp1_stopping_times.csv`) | reproduced |
| Pathwise identity e^{-r tau}Pi_tau = e^{-rT}(N/T)(A+Phi0) | exact | max error 0 | reproduced |
| Control under P (kappa_P = 2.15) | payoffs differ across stopping times | spread 1.8e-3, z-scores -58 to -114 | reproduced |

An anticipating rule (argmax of M over the path, not a stopping time) gives a payoff 0.013 above Pi_0 (z = 1020), confirming the test has power. r = 0 and rho are not specified in the paper and do not affect the variance process; the number of paths, the step and the seed are not specified (10^6 paths, 100 steps/year, seed 12345). The hitting-rule levels (1.2 and 0.8 times theta_Q) and the accrued-variance level 0.03 are not specified in the paper.

## Experiment 2 - Carry identity and exercise geometry of the dated swap (`results/exp2_*`)

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| A Phi = eps*lambda*g_Q v + (s - c_m) (Prop. 4.1) | exact | sympy residual 0; max abs finite-difference error 9.9e-10 | reproduced |
| A Phi(t, v_c(t)) = 0 (Def. 4.2) | exact | max abs 0 | reproduced |
| Strike-free carry and PDE (Prop. 3.1 / Section 4) | independent of Sigma | max change across strikes 1.8e-11 | reproduced |
| Value minus eps*A independent of A (Prop. 3.1) | independent | value minus eps*A_0 identical across A_0 in {0, 0.05, 0.1} (long -1.72e-3, short -1.54e-3); the best-shift search gives the same optimal shift for every A_0 (`exp2_accrued_variance_independence.csv`) | reproduced |
| Containment of the exercise region (Prop. 4.3) | holds | 0 violations in all 8 regimes (`exp2_boundary_vs_myopic.csv`, `exp2_regimes.csv`) | reproduced |
| Four regimes of Table 1, immediate stop when eps*lambda<0 and s<=c_m | as stated | numerical exercise side matches theory in all 8 configurations | reproduced |

## Experiment 3 - Closed-form exit threshold of the perpetual swap (`results/exp3_*`)

| Metric | Paper (Figure 1, Section 8.2) | Replication | Verdict |
|---|---|---|---|
| Long (c_m=0) exit threshold, perpetual fair rate | about 20.3% | 20.26% | reproduced |
| Short (c_m=0.004) exit threshold, perpetual fair rate | about 20.3% | 20.29% | reproduced |
| Instantaneous volatility at b* | about 15.5% | 15.89% (long), 16.09% (short) | reproduced (2.5-3.8% above the quoted value) |
| Peak option value U - h, long | 1.5e-4 | 1.48e-4 | reproduced |
| Option value U - h, short, at the right edge of the plotted range (35% vol) | 16.4e-4 | 16.41e-4 | reproduced |
| c_m* (short, base) | 0.00304 | 0.003038 | reproduced |
| Section 8.2 rates/percentiles (c_m=0.0035: 19.7; c_m=0.008: 23.6; lambda=-0.05: 24.9 / 99th; long percentile 29; short percentile 30) | as listed | 19.74; 23.57; 24.93 / 99.1; 29.2; 30.4 (`exp3_section82_checks.csv`) | reproduced |
| Exercise region empty at lambda=-0.23 | empty | empty | reproduced |
| Smooth fit, U >= max(h,0), U = h on exercise region, unique root | holds | slope gap < 3e-7, min(U - h) over continuation > 0, one sign change of the smooth-pasting function where h>0 (`exp3_smooth_pasting_checks.json`) | reproduced |
| Closed-form b* vs a stationary variational-inequality solve | agree | long 0.02526 vs 0.02519; short 0.02590 vs 0.02589 (variance) | reproduced |
| Corollaries 6.6, 6.7, 6.9 and degenerate branches | as stated | all checks True (`exp3_corollaries.csv`) | reproduced |

The paper reports the short-panel option value only as a plot-range figure; the maximum of U - h over the solver grid grows with v (it is 99e-4 at v = 0.5), so the paper's 16.4e-4 is matched at the 35% volatility edge of the plot. Figure: `results/exp3_figure1.png`.

## Experiment 4 - Closed-form entry threshold (`results/exp4_entry_thresholds.csv`)

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| d*, c_m = 200 bp, equation (51) | 0.12161 | 0.12161 | reproduced |
| d* VI solver, c_m = 200 bp (dv = 2e-4) | 0.1216 | 0.12165 | reproduced |
| d*, c_m = 300 bp | 0.16745 | 0.16745 | reproduced |
| d* VI solver, c_m = 300 bp | 0.1674 | 0.16754 | reproduced |
| Entry contact set strictly inside {rho > 0} (Remark 7.2) | strict | True in all non-degenerate cases | reproduced |
| Proposition 7.9 branches (i) and (ii) | as stated | every branch (at-once, never, upper, lower) selected on the stated conditions; closed form vs VI within 1e-4 | reproduced |

The VI solver's time/grid scheme is not specified in the paper beyond dv = 2e-4: a monotone implicit upwind scheme with policy iteration on a grid truncated at v = 0.8 was used.

## Experiment 5 - Carrying-charge comparative statics, Figure 2, Table 2 (`results/exp5_*`)

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| c_m* at the three-point premium | 117 bp | 116.87 bp | reproduced |
| Exit threshold just above c_m* (variance) | 5e-4 (2.2% vol, 0.002nd pct) | 6.6e-4 (2.56% vol, 0.003rd pct) | partially reproduced (31% above in variance) |
| Lower edge of usable charges / window width | 122 bp / 94 bp | 122 bp / 93 bp | reproduced |
| b* and d* increasing in c_m; d > b | holds | holds; eq. (58) vs finite difference max relative error 6.8e-7 | reproduced |
| Window opens at premium (s_bar = 0.0020) | 1.04 vol pts | 1.06 | reproduced |
| Window opens at premium (s_bar = s/delta) / width at 3 pts | 2.03 / 35 bp | 2.05 / 34 bp | reproduced |
| Figure 2, premium at which a charge first admits a round trip: 100 / 200 / 300 / 400 bp | 1.8 / 2.9 / 3.8 / 4.3 | 1.76 / 2.85 / 3.80 / 4.68 | reproduced for 100-300 bp; 400 bp partially reproduced (9% above) |
| Figure 2, other edge at 100 bp | 2.4 | 2.45 | reproduced |
| Table 2, exit percentiles (1-32y) | 6.6, 6.9, 6.3, 5.5, 13.9, 13.8 | 6.58, 6.90, 6.26, 5.53, 13.88, 13.80 | reproduced |
| Table 2, entry percentiles | 94.7, 95.4, 96.6, 97.7, 98.9, 99.4 | 94.67, 95.38, 96.57, 97.74, 98.93, 99.37 | reproduced |
| Table 2, entry / exit rates (%) | 27.02/20.48 ... 23.54/23.10 | 27.02/20.48, 25.67/21.64, 24.75/22.34, 24.15/22.74, 23.80/23.01, 23.54/23.10 | reproduced |
| Entry percentile never below 90th; 90.9th at one year under the eta tolerance | 90.9 | min 94.67 (Table-2 screen); 91.17 under the eta screen at one year | reproduced (0.3 point above) |

The Figure 2 horizontal axis is read as the smallest premium at which the stated charge admits a usable pair; the paper's wording of the edges at 100 bp is reversed relative to its table, and the figure's premium grid is not specified (0.05 vol point step here). The 400 bp difference (4.68 vs 4.3) was not traced to a cause. Table 2 uses a ten-basis-point holding-cost grid offset by 5 bp (charges 135 and 145 bp); the paper reports the charges only through its results, so the offset is inferred (it reproduces all six rows). Figures: `results/exp5_thresholds_vs_charge.png`.

## Experiment 6 - General-diffusion theorem and Brownian counterexample (`results/exp6_*`)

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| b at c = 0 / 0.2 | -0.265 / -0.226 | -0.2652 / -0.2259 | reproduced |
| d at c = 0 / 0.2 | 0.210 / 0.199 | 0.2104 / 0.1991 | reproduced |
| Band d - b below ln 2 = 0.693 | holds | 0.476 -> 0.425 | reproduced |
| d - b narrows as c rises (b up, d down) | holds | holds | reproduced |
| d rho/dc = -T_b (Theorem 7.10 (ii)) | exact | max abs error 1.1e-10 | reproduced |
| Sign criterion (57) | holds | agrees in all counterexample and control cases | reproduced |
| Monotone ell(x) = x: both thresholds increase in c; reflected ell: both decrease | holds | holds | reproduced |
| Remark 7.12: db/ds_bar < 0 < dd/ds_bar; db/ds_e = 0 < dd/ds_e | holds | -0.098 < 0 < 0.130; 0 < 0.102 | reproduced |

The control payoff ell(x) = x and the c grid {0, 0.05, ..., 0.2} are not specified in the paper.

## Experiment 7 - Opportunity cost of idle capital, Table 3 (`results/exp7_*`)

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Table 3 entry rates (c_0 = 0 ... 100) | 22.62, 22.29, 21.90, 21.66, 20.44, 19.36, 18.39 | 22.62, 22.29, 21.90, 21.66, 20.44, 19.36, 18.39 | reproduced |
| Table 3 entry percentiles | 94.8, 93.0, 90.4, 88.4, 71.7, 46.2, 17.6 | 94.75, 93.04, 90.41, 88.36, 71.68, 46.15, 17.61 | reproduced |
| Unwind rates (c_0 = 0, 10, 20) / percentiles | 18.20, 17.89, 17.52 / 12.4, 5.5, 0.7 | 18.20, 17.89, 17.52 / 12.39, 5.47, 0.65 | reproduced |
| Unwind never for c_0 >= 25 | never | never | reproduced |
| Enter at once for c_0 >= 130 bp | 130 | 130 | reproduced |
| Exercise region empty from c_0 | 24.3 bp | 24.29 bp | reproduced |
| c_m* | 96 bp | 95.71 bp | reproduced |
| Proposition 7.14 equivalence | exact | max abs difference of d* between idle-charge closed form and net-charge solve 1.4e-17; an explicit VI with idle charge in the objective agrees within 4.6e-5 (d*) and 1.3e-4 (b*) | reproduced |

## Experiment 8 - Dated swap free boundary, Figure 3 (`results/exp8_*`)

Boundary strikes (vol %), paper vs replication on the 4000 x 3200 grid:

| t | long paper | long | short paper | short | Verdict |
|---|---|---|---|---|---|
| 0.0 | 23.7 | 23.68 | 17.5 | 17.68 | reproduced |
| 0.2 | 24.7 | 24.74 | 17.5 | 17.83 | reproduced |
| 0.4 | 26.4 | 26.49 | 18.2 | 18.41 | reproduced |
| 0.6 | 29.8 | 29.89 | 20.5 | 20.28 | reproduced |
| 0.7 | 33.0 | 33.09 | 23.0 | 22.38 | reproduced (2.7% below) |
| 0.8 | 38.8 | 38.89 | 27.0 | 26.49 | reproduced (1.9% below) |

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| Myopic level v_c at t = 0 and 0.8 (vol %) | 19.8, 27.0 | 19.72, 27.31 | reproduced |
| b_T(0) moves under refinement (500x400 -> 4000x3200) by less than the coarse spacing; strike by < 0.1 vol pt | holds | long 7.5e-5 vs spacing 1.2e-3, 0.007 pt; short 5.5e-4 vs 1.2e-3, 0.067 pt | reproduced |
| Independence of the truncation level | holds | strike shift 0 (long) and 1.4e-11 (short) when v_max is raised 1.5x | reproduced |
| Inception percentiles long / short | 87th / 9th | 87.1 / 8.7 | reproduced |
| lambda sweep, long trigger at |lambda| = 0.50 / 0.05 | 17.8 / 36.5 | 17.82 / 36.55 | reproduced |
| lambda sweep, long option value 0.50 / 0.05 | 0.6 / 10.9 vol pts | 0.63 / 10.95 | reproduced |
| Short exercise region empty at inception from |lambda| | about 0.28 | empty at 0.30 and above, non-empty at 0.25 | reproduced |
| Long: b and v_c diverge like 1/g_Q; held to expiry | holds | b/v_c stays 2.03-2.08 for t in [0.9, 0.95] | reproduced |
| Short: b_T up to v_c as t up to T | holds | b/v_c = 0.979 (t=0.9), 0.992 (t=0.95) | reproduced for t <= 0.95 |

For t = 0.99 the short's v_c is about 1.3 variance units, beyond the truncation level 0.6 of the grid, so the ratio there (0.45) is a truncation effect of the grid and not a statement about the boundary. Figure: `results/exp8_figure3_free_boundary.png`. The upwinding, the degenerate transport rows, v_max = 0.6, a uniform v-grid and the option-value-of-waiting conversion (value of waiting minus immediate unwind at inception, expressed through the strike's sensitivity) are choices not specified in the paper.

## Experiment 9 - State-dependent carrying charge, Table 4 (`results/exp9_*`)

| Row (c_1, c_m bp) | Paper entry / unwind rate (percentile) | Replication | Verdict |
|---|---|---|---|
| (-0.10, 40) | above 23.40 (98.9) / never | above 23.40 (98.88) / never | reproduced |
| (-0.20, 80) | above 22.54 (96.5) / below 18.46 (0.9) | 22.54 (96.49) / 18.46 (0.89) | reproduced |
| (-0.30, 120) | above 22.21 (94.7) / below 18.64 (3.1) | 22.21 (94.72) / 18.64 (3.10) | reproduced |
| (-0.50, 240) | above 22.46 (96.1) / below 19.33 (24.1) | 22.46 (96.15) / 19.33 (24.09) | reproduced |
| (+0.20, -80) | below 18.62 (2.8) / above 22.57 (96.6) | 18.62 (2.85) / 22.57 (96.62) | reproduced |
| (+0.30, -120) | below 18.82 (7.1) / above 22.31 (95.4) | 18.82 (7.10) / 22.31 (95.35) | reproduced |

| Metric | Paper | Replication | Verdict |
|---|---|---|---|
| beta = c_1/(delta+kappa_P) and alpha formula at lambda = 0; position eps drops out | holds | differences < 1e-17; long and short thresholds identical | reproduced |
| Mean time to entry / holding, c_1 = +0.30, c_m = -120 bp | 1.4 / 3.8 years | 1.40 / 3.84 (exact for the threshold rule); Monte Carlo 1.51 / 4.09 | reproduced (exact); Monte Carlo 8% / 8% above |
| Mean time to entry / holding, c_1 = -0.50, c_m = 240 bp | 3.6 / 1.2 | 3.56 / 1.20 (exact); Monte Carlo 3.81 / 1.22 | reproduced (exact); Monte Carlo 6% above on entry |
| Dated carry (73): side switch at g_Q(t*) = c_1/(eps*lambda) when same sign and c_1/(eps*lambda) < g_Q(0) | holds | t* = 0.745 and 0.451 from the formula, same sign change found numerically; no switch in other cases | reproduced |
| Premium-driven short, entry percentile at c_1 = 0 / 0.15 / 0.20 | 93 / 97 / 99 | 92.7 / 97.3 / 99.1 (c_m = 122 / 70 / 53 bp) | reproduced |
| No admissible pair for c_1 in [0.25, 0.40] | none | none (c_1 = 0.25, 0.30, 0.35, 0.40) | reproduced |
| Sign flip of beta at c_1 = 0.323; carry at the median | 0.323; 117 bp | 0.3230; 116.7 bp | reproduced |
| c_1 = 0.50 / 0.70 entry percentile and holding cost | 15th, -84 bp / 30th, -190 bp | 14.7th, -84 bp / 29.6th, -190 bp | reproduced |

Monte Carlo mean times use 5,000 paths, time step 1/1000 year and seed 2024 (not specified in the paper); the Monte Carlo values carry discretization and sampling error, and the exact values from the hitting-time formulas are the ones compared at the paper's rounding. The grid of c_m for the premium-driven analysis is the 1 bp grid.

## Deviations from the paper

- No market data is involved; the paper's analysis is model-based and so is the replication. There is no data-source difference.
- The paper gives no value for the risk-free rate r or the correlation rho. r = 0 and rho are irrelevant to the variance process and to the undiscounted/perpetual problems (Exp 1).
- Monte Carlo and numerical-scheme choices that the paper does not specify (number of paths, steps, seeds, hitting-rule levels, VI grid truncations, upwinding, the c grid and control payoff in Exp 6, the premium grid in Exp 5) are listed next to each experiment above and in `src/config.py`.
- Table 2 holding-cost grid: a ten-basis-point grid offset by 5 bp (inferred from the reported charges, which reproduce all six rows).
- Figure 2: the paper's text for the 100 bp edges is read as (smallest premium 1.8, largest 2.4); at 400 bp our smallest premium is 4.68 against the paper's 4.3 (9% higher); the cause was not identified. The exit threshold just above c_m* is 6.6e-4 in variance against the paper's 5e-4 (31% higher); the cause was not identified (the exit threshold is very sensitive to c_m near c_m*, where the root is steep, so small differences in c_m* of the paper's rounding matter, but this was not tested).
- Exp 3: the instantaneous-volatility value at b* is 15.9-16.1% against the paper's "near 15.5%" while the fair-rate (20.3%) and option-value (1.5e-4, 16.4e-4) figures match; the cause of the 2.5-3.8% difference was not identified.
- Exp 8: the short boundary at t = 0.99 cannot approach the myopic level because v_c exceeds the grid truncation (v_max = 0.6).
- In Exp 7 the paper's quoted c_m* = 96 bp and "24.3" are consistent with c_m* = 95.71 bp, which is the value used.

## Not reproduced

- Nothing in the selected experiments is omitted. The two partially reproduced items (400 bp edge of Figure 2 and the exit threshold just above c_m*) are described under Experiment 5.
