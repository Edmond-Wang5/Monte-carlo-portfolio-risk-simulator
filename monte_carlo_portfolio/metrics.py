"""
Portfolio risk and return metrics derived from simulated terminal values.
"""

import numpy as np


def expected_return(simulated_values, initial_value):
    """
    Compute the mean simulated return as a percentage gain over initial value.

    Parameters
    ----------
    simulated_values : np.ndarray
        Terminal portfolio values from Monte Carlo simulation.
    initial_value : float
        Starting portfolio value.

    Returns
    -------
    float
        Expected return as a decimal (e.g. 0.094 for 9.4%).
    """
    mean_final = np.mean(simulated_values)
    return (mean_final - initial_value) / initial_value


def value_at_risk(simulated_values, initial_value, confidence=0.95):
    """
    Estimate Value-at-Risk as a loss relative to the initial investment.

    Uses the (1 - confidence) percentile of terminal values; the loss is
    initial_value minus that percentile outcome.

    Parameters
    ----------
    simulated_values : np.ndarray
        Terminal portfolio values.
    initial_value : float
        Starting portfolio value.
    confidence : float, optional
        Confidence level (default 0.95 → 95% VaR).

    Returns
    -------
    float
        VaR as a positive loss amount in currency units (e.g. 8230.0 for £8,230).
    """
    var_threshold = np.percentile(simulated_values, (1 - confidence) * 100)
    return initial_value - var_threshold


def sharpe_ratio(expected_return_annual, risk_free_rate, portfolio_volatility):
    """
    Compute the annualised Sharpe ratio.

    Sharpe = (expected_return - risk_free_rate) / portfolio_volatility

    Parameters
    ----------
    expected_return_annual : float
        Expected annual return as a decimal.
    risk_free_rate : float
        Annual risk-free rate as a decimal.
    portfolio_volatility : float
        Annualised portfolio volatility as a decimal.

    Returns
    -------
    float
        Sharpe ratio. Returns 0.0 if volatility is zero.
    """
    if portfolio_volatility == 0:
        return 0.0
    return (expected_return_annual - risk_free_rate) / portfolio_volatility


def simulated_portfolio_volatility(simulated_values, initial_value):
    """
    Estimate annual portfolio volatility from the distribution of total returns.

    For a one-year horizon, the standard deviation of simulated total returns
    is already an annualised volatility estimate.

    Parameters
    ----------
    simulated_values : np.ndarray
        Terminal portfolio values.
    initial_value : float
        Starting portfolio value.

    Returns
    -------
    float
        Annualised volatility as a decimal.
    """
    total_returns = simulated_values / initial_value - 1.0
    return float(np.std(total_returns, ddof=1))
