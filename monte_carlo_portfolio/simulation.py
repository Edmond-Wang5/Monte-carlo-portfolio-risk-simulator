"""
Core Monte Carlo simulation engine.

Generates correlated multi-asset daily returns via Cholesky decomposition
of the covariance matrix, then compounds portfolio value over the horizon.
"""

import numpy as np

from monte_carlo_portfolio.assets import get_covariance_matrix


def _build_cholesky_factor(corr_matrix, volatilities, trading_days=252):
    """
    Compute the Cholesky factor for daily returns from annual assumptions.

    Daily covariance = annual covariance / trading_days, so simulated
    shocks are correctly scaled for a one-day step.

    Parameters
    ----------
    corr_matrix : np.ndarray
        Asset correlation matrix, shape (n_assets, n_assets).
    volatilities : np.ndarray
        Annual volatilities per asset, shape (n_assets,).
    trading_days : int
        Trading days per year used to scale covariance to a daily step.

    Returns
    -------
    np.ndarray
        Lower Cholesky factor L for daily correlated shocks.
    """
    cov_matrix = corr_matrix * np.outer(volatilities, volatilities)
    cov_daily = cov_matrix / trading_days
    return np.linalg.cholesky(cov_daily)


def _daily_parameters(annual_returns, annual_volatilities, trading_days=252):
    """
    Convert annual return/volatility assumptions to per-trading-day values.

    Parameters
    ----------
    annual_returns : np.ndarray
        Expected annual returns (decimals).
    annual_volatilities : np.ndarray
        Annual volatilities (decimals).
    trading_days : int
        Number of trading days in one year.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (daily_drifts, daily_volatilities).
    """
    # Simple scaling: drift is linear, volatility scales with sqrt(time)
    daily_drifts = annual_returns / trading_days
    daily_volatilities = annual_volatilities / np.sqrt(trading_days)
    return daily_drifts, daily_volatilities


def run_simulation(
    weights,
    annual_returns,
    annual_volatilities,
    corr_matrix,
    n_iterations,
    time_horizon_days,
    initial_value,
):
    """
    Run a Monte Carlo simulation and return final portfolio values.

    For each iteration, simulates correlated daily asset returns over the
    full horizon and compounds them into a single terminal portfolio value.

    Parameters
    ----------
    weights : array-like
        Portfolio weights; must sum to 1. Shape (n_assets,).
    annual_returns : np.ndarray
        Expected annual returns per asset.
    annual_volatilities : np.ndarray
        Annual volatilities per asset.
    corr_matrix : np.ndarray
        Asset correlation matrix.
    n_iterations : int
        Number of Monte Carlo paths.
    time_horizon_days : int
        Simulation length in trading days.
    initial_value : float
        Starting portfolio value.

    Returns
    -------
    np.ndarray
        Final portfolio values, shape (n_iterations,).
    """
    weights = np.asarray(weights, dtype=float)
    n_assets = len(weights)

    # Cholesky factor for correlated daily shocks (daily covariance)
    L = _build_cholesky_factor(
        corr_matrix, annual_volatilities, trading_days=time_horizon_days
    )
    daily_drifts, _ = _daily_parameters(
        annual_returns, annual_volatilities, trading_days=time_horizon_days
    )

    portfolio_values = np.full(n_iterations, initial_value, dtype=float)

    # Step through each trading day and compound portfolio returns
    for _ in range(time_horizon_days):
        # Independent standard normals → correlated daily shocks via Cholesky
        z = np.random.standard_normal((n_iterations, n_assets))
        correlated_shocks = z @ L.T

        # Daily simple returns: drift plus correlated random component
        asset_daily_returns = daily_drifts + correlated_shocks

        # Weighted portfolio return for this day
        portfolio_daily_returns = asset_daily_returns @ weights
        portfolio_values *= 1.0 + portfolio_daily_returns

    return portfolio_values


def simulate_paths(
    weights,
    annual_returns,
    annual_volatilities,
    corr_matrix,
    n_paths,
    time_horizon_days,
    initial_value,
):
    """
    Simulate portfolio value paths for visualisation.

    Parameters
    ----------
    weights : array-like
        Portfolio weights summing to 1.
    annual_returns : np.ndarray
        Expected annual returns per asset.
    annual_volatilities : np.ndarray
        Annual volatilities per asset.
    corr_matrix : np.ndarray
        Asset correlation matrix.
    n_paths : int
        Number of paths to generate (e.g. 200 for plotting).
    time_horizon_days : int
        Horizon in trading days.
    initial_value : float
        Starting portfolio value.

    Returns
    -------
    np.ndarray
        Portfolio values of shape (n_paths, time_horizon_days + 1).
        Column 0 is the initial value; column -1 is the terminal value.
    """
    weights = np.asarray(weights, dtype=float)
    n_assets = len(weights)

    L = _build_cholesky_factor(
        corr_matrix, annual_volatilities, trading_days=time_horizon_days
    )
    daily_drifts, _ = _daily_parameters(
        annual_returns, annual_volatilities, trading_days=time_horizon_days
    )

    paths = np.zeros((n_paths, time_horizon_days + 1), dtype=float)
    paths[:, 0] = initial_value

    for day in range(time_horizon_days):
        z = np.random.standard_normal((n_paths, n_assets))
        correlated_shocks = z @ L.T
        asset_daily_returns = daily_drifts + correlated_shocks
        portfolio_daily_returns = asset_daily_returns @ weights
        paths[:, day + 1] = paths[:, day] * (1.0 + portfolio_daily_returns)

    return paths


def portfolio_annual_volatility(weights, corr_matrix, annual_volatilities):
    """
    Analytical annualised portfolio volatility from weights and covariance.

    sigma_p = sqrt(w^T * Sigma * w)

    Parameters
    ----------
    weights : array-like
        Portfolio weights.
    corr_matrix : np.ndarray
        Correlation matrix.
    annual_volatilities : np.ndarray
        Per-asset annual volatilities.

    Returns
    -------
    float
        Annualised portfolio volatility (decimal).
    """
    weights = np.asarray(weights, dtype=float)
    cov_matrix = corr_matrix * np.outer(annual_volatilities, annual_volatilities)
    variance = weights @ cov_matrix @ weights
    return float(np.sqrt(variance))
