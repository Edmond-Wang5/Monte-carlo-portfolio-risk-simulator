"""
Simulation parameters for the Monte Carlo portfolio risk model.

All randomness is seeded via RANDOM_SEED in main.py for reproducible results.
"""

# Number of Monte Carlo iterations per simulation run
N_ITERATIONS = 10_000

# Trading days in the simulation horizon (approx. one calendar year)
TIME_HORIZON_DAYS = 252

# Starting portfolio value in GBP
INITIAL_PORTFOLIO_VALUE = 100_000

# Annual risk-free rate (decimal) — used for Sharpe ratio calculations
RISK_FREE_RATE = 0.04

# Confidence level for Value-at-Risk (e.g. 0.95 → 95th percentile loss)
CONFIDENCE_LEVEL = 0.95

# Random seed for numpy — ensures identical results across runs
RANDOM_SEED = 42

# Number of simulation paths to plot on the path chart
N_PATHS_TO_PLOT = 200

# Number of random weight combinations for the efficient frontier scatter
N_FRONTIER_PORTFOLIOS = 500

# Iterations per frontier portfolio (lower than main run for chart runtime)
N_FRONTIER_ITERATIONS = 2_000

# Output directory and filename for the combined chart figure
OUTPUT_DIR = "output"
OUTPUT_FILENAME = "portfolio_analysis.png"
