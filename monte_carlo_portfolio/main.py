"""
Entry point — runs the Monte Carlo simulation, prints metrics, and saves charts.

Usage (from project root):
    python -m monte_carlo_portfolio.main
"""

from pathlib import Path

import numpy as np
import pandas as pd

from monte_carlo_portfolio import config
from monte_carlo_portfolio.assets import (
    CORRELATION_MATRIX,
    get_asset_vectors,
)
from monte_carlo_portfolio.metrics import (
    expected_return,
    sharpe_ratio,
    simulated_portfolio_volatility,
    value_at_risk,
)
from monte_carlo_portfolio.simulation import run_simulation
from monte_carlo_portfolio.visualisation import create_dashboard


# Default portfolio: 40% equities, 20% bonds, 20% PE, 15% RE, 5% cash
DEFAULT_WEIGHTS = np.array([0.40, 0.20, 0.20, 0.15, 0.05])


def print_summary(exp_ret, var_loss, sharpe):
    """
    Print a formatted risk summary table to the console.

    Uses pandas internally to assemble the table, then prints the
    layout specified in the project brief.

    Parameters
    ----------
    exp_ret : float
        Expected return as a decimal.
    var_loss : float
        VaR loss amount in currency units.
    sharpe : float
        Sharpe ratio.
    """
    # Build summary as a DataFrame for easy extension / export later
    summary = pd.DataFrame(
        {
            "Metric": [
                "Expected Return",
                f"Value-at-Risk ({config.CONFIDENCE_LEVEL:.0%})",
                "Sharpe Ratio",
            ],
            "Value": [
                f"{exp_ret * 100:.1f}%",
                f"-£{var_loss:,.0f}",
                f"{sharpe:.2f}",
            ],
        }
    )

    print()
    print("=== Portfolio Risk Summary ===")
    for _, row in summary.iterrows():
        print(f"{row['Metric']:<22} {row['Value']}")
    print("==============================")


def main():
    """Run the full Monte Carlo portfolio risk analysis pipeline."""
    # Reproducible random draws across all modules
    np.random.seed(config.RANDOM_SEED)

    annual_returns, annual_volatilities = get_asset_vectors()
    weights = DEFAULT_WEIGHTS

    # Sanity check — weights must sum to 1
    assert np.isclose(weights.sum(), 1.0), "Portfolio weights must sum to 1."

    # Core simulation: 10,000 terminal portfolio values
    simulated_values = run_simulation(
        weights,
        annual_returns,
        annual_volatilities,
        CORRELATION_MATRIX,
        config.N_ITERATIONS,
        config.TIME_HORIZON_DAYS,
        config.INITIAL_PORTFOLIO_VALUE,
    )

    # Risk metrics
    exp_ret = expected_return(simulated_values, config.INITIAL_PORTFOLIO_VALUE)
    var_loss = value_at_risk(
        simulated_values,
        config.INITIAL_PORTFOLIO_VALUE,
        confidence=config.CONFIDENCE_LEVEL,
    )
    port_vol = simulated_portfolio_volatility(
        simulated_values, config.INITIAL_PORTFOLIO_VALUE
    )
    sharpe = sharpe_ratio(exp_ret, config.RISK_FREE_RATE, port_vol)

    print_summary(exp_ret, var_loss, sharpe)

    # Build and save the 2×2 chart dashboard
    output_path = Path(config.OUTPUT_DIR) / config.OUTPUT_FILENAME
    create_dashboard(
        weights,
        annual_returns,
        annual_volatilities,
        CORRELATION_MATRIX,
        simulated_values,
        output_path,
    )
    print(f"\nCharts saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
