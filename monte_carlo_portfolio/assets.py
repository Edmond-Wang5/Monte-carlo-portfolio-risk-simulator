"""
Asset class definitions, return/volatility assumptions, and correlation matrix.

All assumptions are hardcoded proxies — no external market data is fetched.
Private equity and real estate use listed-index proxies (liquid stand-ins).
"""

import numpy as np

# Ordered list of asset keys — row/column order for the correlation matrix
ASSET_NAMES = [
    "global_equities",
    "bonds",
    "private_equity",
    "real_estate",
    "cash",
]

# Annualised return and volatility assumptions (decimals, e.g. 0.08 = 8%)
ASSET_ASSUMPTIONS = {
    "global_equities": {"return": 0.08, "volatility": 0.15},
    "bonds": {"return": 0.03, "volatility": 0.05},
    "private_equity": {"return": 0.11, "volatility": 0.20},
    "real_estate": {"return": 0.06, "volatility": 0.12},
    "cash": {"return": 0.04, "volatility": 0.005},
}

# Human-readable labels for charts and console output
ASSET_LABELS = {
    "global_equities": "Global Equities (MSCI World)",
    "bonds": "Bonds (Bloomberg Agg)",
    "private_equity": "Private Equity (Listed PE Proxy)",
    "real_estate": "Real Estate (REITs Proxy)",
    "cash": "Cash (Risk-Free)",
}

# Correlation matrix aligned with ASSET_NAMES order:
#   Equities | Bonds | PE | RE | Cash
CORRELATION_MATRIX = np.array([
    [1.00, -0.20,  0.85,  0.60,  0.00],  # Global Equities
    [-0.20,  1.00, -0.10,  0.10,  0.10],  # Bonds
    [0.85, -0.10,  1.00,  0.50,  0.00],  # Private Equity
    [0.60,  0.10,  0.50,  1.00,  0.00],  # Real Estate
    [0.00,  0.10,  0.00,  0.00,  1.00],  # Cash
])


def get_asset_vectors():
    """
    Extract annual return and volatility vectors in ASSET_NAMES order.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (annual_returns, annual_volatilities) each of shape (n_assets,).
    """
    annual_returns = np.array(
        [ASSET_ASSUMPTIONS[name]["return"] for name in ASSET_NAMES]
    )
    annual_volatilities = np.array(
        [ASSET_ASSUMPTIONS[name]["volatility"] for name in ASSET_NAMES]
    )
    return annual_returns, annual_volatilities


def get_covariance_matrix():
    """
    Build the annual covariance matrix from volatilities and correlations.

    Cov(i, j) = corr(i, j) * vol_i * vol_j

    Returns
    -------
    np.ndarray
        Symmetric covariance matrix of shape (n_assets, n_assets).
    """
    _, volatilities = get_asset_vectors()
    return CORRELATION_MATRIX * np.outer(volatilities, volatilities)
