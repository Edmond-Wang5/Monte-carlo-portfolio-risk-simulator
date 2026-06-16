"""
Matplotlib / Seaborn chart functions for portfolio risk analysis.

All four charts are composed into a single 2×2 figure by create_dashboard().
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from monte_carlo_portfolio import config
from monte_carlo_portfolio.metrics import (
    expected_return,
    sharpe_ratio,
    simulated_portfolio_volatility,
    value_at_risk,
)
from monte_carlo_portfolio.simulation import (
    portfolio_annual_volatility,
    run_simulation,
    simulate_paths,
)


def plot_simulation_paths(ax, paths, initial_value):
    """
    Plot randomly sampled simulation paths with the mean path highlighted.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    paths : np.ndarray
        Portfolio values, shape (n_paths, n_days + 1).
    initial_value : float
        Starting portfolio value (reference line).
    """
    n_days = paths.shape[1] - 1
    day_axis = np.arange(n_days + 1)

    # Individual paths — faint lines so the mean stands out
    for i in range(paths.shape[0]):
        ax.plot(day_axis, paths[i], color="steelblue", alpha=0.08, linewidth=0.6)

    mean_path = paths.mean(axis=0)
    ax.plot(day_axis, mean_path, color="crimson", linewidth=2.5, label="Mean path", zorder=5)
    ax.axhline(initial_value, color="gray", linestyle=":", linewidth=1, alpha=0.7)

    ax.set_title("Simulation Paths (200 samples)")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Portfolio Value (£)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)


def plot_final_value_distribution(ax, simulated_values, initial_value, confidence):
    """
    Histogram of terminal values with KDE overlay and VaR threshold line.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    simulated_values : np.ndarray
        Terminal portfolio values from the main simulation.
    initial_value : float
        Starting portfolio value.
    confidence : float
        VaR confidence level.
    """
    var_loss = value_at_risk(simulated_values, initial_value, confidence=confidence)
    var_threshold = initial_value - var_loss

    sns.histplot(
        simulated_values,
        bins=60,
        kde=True,
        stat="density",
        color="steelblue",
        edgecolor="white",
        alpha=0.65,
        ax=ax,
    )

    ax.axvline(
        var_threshold,
        color="crimson",
        linestyle="--",
        linewidth=2,
        label=f"VaR ({confidence:.0%}): -£{var_loss:,.0f}",
    )
    ax.set_title("Final Portfolio Value Distribution")
    ax.set_xlabel("Final Value (£)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_efficient_frontier(
    ax,
    annual_returns,
    annual_volatilities,
    corr_matrix,
    risk_free_rate,
    n_portfolios,
    n_iterations,
    time_horizon_days,
    initial_value,
    highlight_weights,
):
    """
    Scatter of random portfolios coloured by Sharpe ratio; max-Sharpe highlighted.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    annual_returns : np.ndarray
        Per-asset annual returns.
    annual_volatilities : np.ndarray
        Per-asset annual volatilities.
    corr_matrix : np.ndarray
        Asset correlation matrix.
    risk_free_rate : float
        Annual risk-free rate.
    n_portfolios : int
        Number of random weight combinations to evaluate.
    n_iterations : int
        Monte Carlo iterations per portfolio.
    time_horizon_days : int
        Simulation horizon in days.
    initial_value : float
        Starting portfolio value.
    highlight_weights : array-like
        Default portfolio weights to mark as the reference point.
    """
    n_assets = len(annual_returns)
    vols = []
    rets = []
    sharpes = []

    for _ in range(n_portfolios):
        # Random positive weights normalised to sum to 1 (Dirichlet-like)
        raw = np.random.rand(n_assets)
        weights = raw / raw.sum()

        simulated = run_simulation(
            weights,
            annual_returns,
            annual_volatilities,
            corr_matrix,
            n_iterations,
            time_horizon_days,
            initial_value,
        )

        exp_ret = expected_return(simulated, initial_value)
        port_vol = simulated_portfolio_volatility(simulated, initial_value)
        sr = sharpe_ratio(exp_ret, risk_free_rate, port_vol)

        vols.append(port_vol)
        rets.append(exp_ret)
        sharpes.append(sr)

    vols = np.array(vols)
    rets = np.array(rets)
    sharpes = np.array(sharpes)

    scatter = ax.scatter(
        vols * 100,
        rets * 100,
        c=sharpes,
        cmap="viridis",
        s=28,
        alpha=0.75,
        edgecolors="none",
    )

    # Identify and highlight the maximum-Sharpe portfolio in the sample
    max_idx = int(np.argmax(sharpes))
    ax.scatter(
        vols[max_idx] * 100,
        rets[max_idx] * 100,
        s=180,
        facecolors="none",
        edgecolors="crimson",
        linewidths=2.5,
        label=f"Max Sharpe ({sharpes[max_idx]:.2f})",
        zorder=5,
    )

    # Mark the default portfolio using analytical vol and simulated return
    default_sim = run_simulation(
        highlight_weights,
        annual_returns,
        annual_volatilities,
        corr_matrix,
        n_iterations,
        time_horizon_days,
        initial_value,
    )
    default_ret = expected_return(default_sim, initial_value)
    default_vol = portfolio_annual_volatility(
        highlight_weights, corr_matrix, annual_volatilities
    )
    ax.scatter(
        default_vol * 100,
        default_ret * 100,
        marker="*",
        s=220,
        color="gold",
        edgecolors="black",
        linewidths=0.8,
        label="Default portfolio",
        zorder=6,
    )

    plt.colorbar(scatter, ax=ax, label="Sharpe Ratio")
    ax.set_title(f"Efficient Frontier ({n_portfolios} random portfolios)")
    ax.set_xlabel("Annualised Volatility (%)")
    ax.set_ylabel("Expected Return (%)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_diversification_effect(ax, corr_matrix, annual_volatilities):
    """
    Bar chart comparing portfolio volatility across diversification levels.

    Compares: (a) equities only, (b) equities + bonds, (c) full multi-asset mix.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    annual_volatilities : np.ndarray
        Per-asset annual volatilities (ASSET_NAMES order).
    corr_matrix : np.ndarray
        Asset correlation matrix.
    """
    n_assets = len(annual_volatilities)

    # Three diversification scenarios — weights aligned with ASSET_NAMES order
    scenarios = {
        "Equities Only": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
        "Equities + Bonds": np.array([0.60, 0.40, 0.0, 0.0, 0.0]),
        "Equities + Bonds\n+ Alternatives": np.array([0.40, 0.20, 0.20, 0.15, 0.05]),
    }

    labels = list(scenarios.keys())
    volatilities_pct = [
        portfolio_annual_volatility(w, corr_matrix, annual_volatilities) * 100
        for w in scenarios.values()
    ]

    colours = ["#e74c3c", "#f39c12", "#27ae60"]
    bars = ax.bar(labels, volatilities_pct, color=colours, edgecolor="white", linewidth=1.2)

    for bar, vol in zip(bars, volatilities_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.15,
            f"{vol:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Diversification Effect on Portfolio Volatility")
    ax.set_ylabel("Annualised Volatility (%)")
    ax.set_ylim(0, max(volatilities_pct) * 1.2)
    ax.grid(True, axis="y", alpha=0.3)


def create_dashboard(
    weights,
    annual_returns,
    annual_volatilities,
    corr_matrix,
    simulated_values,
    output_path,
):
    """
    Build the full 2×2 analysis figure and save to disk.

    Parameters
    ----------
    weights : array-like
        Default portfolio weights.
    annual_returns : np.ndarray
        Per-asset annual returns.
    annual_volatilities : np.ndarray
        Per-asset annual volatilities.
    corr_matrix : np.ndarray
        Asset correlation matrix.
    simulated_values : np.ndarray
        Terminal values from the main simulation run.
    output_path : str | Path
        File path for the saved PNG.
    """
    initial_value = config.INITIAL_PORTFOLIO_VALUE

    # Fixed seed so chart randomness is reproducible regardless of prior draws
    np.random.seed(config.RANDOM_SEED)

    # Generate path data for the top-left chart
    paths = simulate_paths(
        weights,
        annual_returns,
        annual_volatilities,
        corr_matrix,
        config.N_PATHS_TO_PLOT,
        config.TIME_HORIZON_DAYS,
        initial_value,
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Monte Carlo Portfolio Risk Analysis", fontsize=14, fontweight="bold", y=1.02)

    plot_simulation_paths(axes[0, 0], paths, initial_value)
    plot_final_value_distribution(
        axes[0, 1], simulated_values, initial_value, config.CONFIDENCE_LEVEL
    )
    plot_efficient_frontier(
        axes[1, 0],
        annual_returns,
        annual_volatilities,
        corr_matrix,
        config.RISK_FREE_RATE,
        config.N_FRONTIER_PORTFOLIOS,
        config.N_FRONTIER_ITERATIONS,
        config.TIME_HORIZON_DAYS,
        initial_value,
        weights,
    )
    plot_diversification_effect(axes[1, 1], corr_matrix, annual_volatilities)

    plt.tight_layout()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
