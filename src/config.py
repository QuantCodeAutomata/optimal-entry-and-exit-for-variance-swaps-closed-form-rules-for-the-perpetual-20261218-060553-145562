"""All experiment parameters (module-level variables only).

Units: variances are in annual variance units (vol^2), rates per year, "bp" quantities
are variance units / 10_000 (20 bp = 0.0020).
"""

# ----------------------------------------------------------------- common (Section 8.1)
KAPPA_Q = 2.0  # pricing-measure mean-reversion speed, 1/year (Section 8.1)
THETA_Q = 0.045  # pricing-measure long-run variance, variance units (Section 8.1; 21.2% vol)
GAMMA = 0.26  # volatility of variance (Section 8.1)
LAMBDA = -0.15  # variance risk premium lambda = kappa_Q - kappa_P, 1/year (Section 8.1)
T_MATURITY = 1.0  # maturity of the dated swap, years (Section 8.1)
SIGMA2_STRIKE = 0.0436  # strike Sigma^2 = fair strike at v0 = theta_P, variance units (Section 8.1)
SPREAD_S = 0.002  # unwind/entry spread s of the dated swap, variance units per year of remaining maturity (Section 8.1)
CARRY_SHORT = 0.004  # carrying charge c_m of the short panel, variance units per year (Section 8.1)
CARRY_LONG = 0.0  # carrying charge c_m of the long panel, variance units per year (Section 8.1)
DELTA = 0.5  # termination intensity of the perpetual, 1/year (expected life two years; Section 8.1)
S_BAR = 0.002  # perpetual tear-up concession on exit, variance units (Section 8.1)
S_BAR_E = 0.002  # perpetual tear-up concession on entry, variance units (Section 8.1)
NOTIONAL = 1.0  # variance notional N (scale invariant; not specified in the paper)
RISK_FREE_RATE = 0.0  # r; cancels in Proposition 2.2 (not specified in the paper)
ETA = 0.005  # reachability tolerance of Definition 7.5 (Section 7.1)
EXIT_PERCENTILE_FLOOR = 0.05  # Table 2 screen: exit threshold stays above this stationary percentile (Table 2)

# ----------------------------------------------------------------- calibration (43)
CAL43_THETA_P = 0.0408  # physical long-run variance (median 19% vol at shape 2.84), eq. (43)
CAL43_GAMMA = 0.2485  # volatility of variance, eq. (43)
CAL43_KAPPA_P = 2.15  # physical mean-reversion speed, 1/year, eq. (43)
CAL43_S_BAR = 0.002  # concessions 20 bp in variance units, eq. (43); unit convention follows Section 8.1
CAL43_PREMIUM_POINTS = 3.0  # premium in volatility points read at the median of v, Section 7
CAL43_KAPPA_Q_3PT = 1.503  # kappa_Q delivering three vol points, Section 7
CAL43_THETA_Q_3PT = 0.0584  # theta_Q delivering three vol points, Section 7
CAL43_LAMBDA_3PT = -0.647  # lambda delivering three vol points, Section 7

# ----------------------------------------------------------------- Section 8.2 calibration (Table 3)
CAL82_KAPPA_Q = 1.0  # Section 8.2
CAL82_THETA_Q = 0.045  # Section 8.2
CAL82_GAMMA = 0.20  # Section 8.2
CAL82_LAMBDA = -0.6  # Section 8.2
CAL82_CARRY = 0.012  # c_m = 120 bp in variance units per year, Table 3

# ----------------------------------------------------------------- exp_1
EXP1_N_PATHS = 200_000  # Monte Carlo paths (paper does not specify)
EXP1_N_STEPS = 100  # time steps per year, grid for the martingale test (paper does not specify)
EXP1_SEED = 12345  # RNG seed (paper does not specify)
EXP1_KAPPA_P = 2.15  # physical speed for the control run under P, Section 8.1
EXP1_PATHS_FULL = 1_000_000  # --full number of paths

# ----------------------------------------------------------------- exp_2
EXP2_NV = 400  # grid nodes in v for the verification solve (paper does not specify)
EXP2_NT = 400  # time steps (paper does not specify)
EXP2_VMAX = 0.6  # truncation of the variance grid (paper does not specify)
EXP2_AB_PATHS = 40_000  # Monte Carlo paths for the accrued-variance independence check (paper does not specify)

# ----------------------------------------------------------------- exp_3
EXP3_PDE_NV = 4000  # grid nodes for the stationary VI cross-check (paper does not specify)
EXP3_PDE_VMAX = 0.5  # truncation, variance units (paper does not specify)
EXP3_PLOT_EDGE_VOL = 0.35  # right edge of the Figure 1 horizontal axis, instantaneous volatility (Figure 1 table, 35%)

# ----------------------------------------------------------------- exp_4
EXP4_CARRIES_BP = (200.0, 300.0)  # carrying charges of the cross-check, bp variance per year (Section 7.2)
EXP4_VI_DV = 2e-4  # grid spacing of the VI solver, variance units (Section 7.2)
EXP4_VI_VMAX = 0.8  # truncation (paper does not specify)

# ----------------------------------------------------------------- exp_5
EXP5_CARRY_GRID_BP = 10.0  # grid step of holding costs, bp (Table 2)
EXP5_CARRY_MAX_BP = 600.0  # largest holding cost swept, bp (paper does not specify)
EXP5_PREMIA = (0.6, 1.04, 1.8, 2.4, 2.9, 3.8, 4.3)  # premia in vol points, Figure 2
EXP5_PREMIUM_GRID_STEP = 0.05  # premium grid for window edges, vol points (paper does not specify)
EXP5_GRID_OFFSET_BP = 5.0  # offset of the ten-basis-point holding-cost grid in Table 2 (grid 5, 15, ..., 135, 145; inferred from the reported charges)
EXP5_FINE_GRID_BP = 1.0  # fine holding-cost grid for window edges, bp (paper does not specify)
EXP5_PREMIUM_MAX = 6.0  # largest premium swept for Figure 2, vol points (paper does not specify)
EXP5_DELTAS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)  # Table 2: expected lives 1..32 years

# ----------------------------------------------------------------- exp_6
EXP6_SIGMA = 1.0  # Brownian volatility, Remark 7.11
EXP6_DELTA = 0.5  # killing rate, Remark 7.11
EXP6_K = 0.01  # round-trip cost k, Remark 7.11
EXP6_CARRY_GRID = (0.0, 0.05, 0.1, 0.15, 0.2)  # carrying charges swept (paper does not specify the grid)

# ----------------------------------------------------------------- exp_7
EXP7_IDLE_BP = (0.0, 10.0, 20.0, 25.0, 50.0, 75.0, 100.0, 130.0)  # Table 3 idle charges, bp
EXP7_MC_PATHS = 20_000  # paths for the policy-evaluation check (paper does not specify)

# ----------------------------------------------------------------- exp_8
EXP8_NV = 500  # coarse grid nodes (Section 8.3)
EXP8_NT = 400  # coarse time steps (Section 8.3)
EXP8_NV_FINE = 4000  # fine grid nodes (Section 8.3)
EXP8_NT_FINE = 3200  # fine time steps (Section 8.3)
EXP8_NV_SWEEP = 1000  # grid nodes for the lambda sweep (paper does not specify)
EXP8_NT_SWEEP = 800  # time steps for the lambda sweep (paper does not specify)
EXP8_VMAX = 0.6  # truncation level, variance units (paper does not specify)
EXP8_LAMBDAS = (0.50, 0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05)  # |lambda| sweep (Section 8.3; grid not specified)

# ----------------------------------------------------------------- exp_9
EXP9_TABLE4 = (  # (c_1, c_m in bp) rows of Table 4
    (-0.10, 40.0),
    (-0.20, 80.0),
    (-0.30, 120.0),
    (-0.50, 240.0),
    (0.20, -80.0),
    (0.30, -120.0),
)
EXP9_SLOPES = (0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.70)  # c_1 sweep for the premium-driven short
EXP9_MC_PATHS = 5_000  # paths of the Monte Carlo cross-check of the mean entry / holding times (paper does not specify)
EXP9_MC_DT = 1.0 / 1000.0  # time step for the threshold-rule simulation, years (paper does not specify)
EXP9_SEED = 2024  # RNG seed (paper does not specify)
EXP1_A_LEVEL = 0.03  # accrued-variance level of the hitting rule tau = inf{t: A_t > level}, variance-years (not specified in the paper)
EXP1_HI_MULT = 1.2  # upper hitting rule v > mult * theta_Q (not specified in the paper)
EXP1_LO_MULT = 0.8  # lower hitting rule v < mult * theta_Q (not specified in the paper)
EXP1_CHUNK = 50_000  # paths per simulation chunk (memory)
EXP6_BREAKS = (0.0, 0.3)  # breakpoints of the piecewise payoff rate of the Brownian counterexample, Remark 7.11
EXP6_VALUES = (-5.0, 5.0, 0.3)  # payoff rate ell on (-inf, 0), (0, 0.3), (0.3, inf), Remark 7.11
