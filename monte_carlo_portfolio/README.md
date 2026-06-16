# Monte Carlo Portfolio Risk Simulator

A Python-based Monte Carlo simulation framework for portfolio risk analysis, featuring Cholesky decomposition, Value at Risk (VaR) calculations, Sharpe Ratio optimization, and efficient frontier visualization.

## Features

- **Monte Carlo Simulation**: Generate thousands of portfolio return scenarios using correlated asset movements
- **Cholesky Decomposition**: Model realistic asset correlations to generate correlated random returns
- **Value at Risk (VaR)**: Calculate portfolio risk metrics at various confidence levels (95%, 99%)
- **Sharpe Ratio Analysis**: Identify optimal risk-adjusted portfolio weightings
- **Efficient Frontier**: Visualize the risk-return trade-off across portfolio allocations
- **Correlation Analysis**: Understand asset relationships and diversification benefits
- **Performance Metrics**: Track cumulative returns, volatility, and risk-adjusted performance

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Edmond-Wang5/Monte-carlo-portfolio-risk-simulator.git
cd monte_carlo_portfolio
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

Required packages:
- numpy
- pandas
- matplotlib
- seaborn
- scipy

## Usage

Run the main simulation:
```bash
python main.py
```

The simulator will:
1. Load historical asset data
2. Calculate correlation matrix
3. Run Monte Carlo simulations
4. Generate risk metrics and visualizations
5. Output results to `results/` directory

## Project Structure

```
monte_carlo_portfolio/
├── main.py              # Entry point for the simulator
├── assets.py            # Asset data management
├── config.py            # Configuration settings
├── simulation.py        # Monte Carlo simulation engine
├── metrics.py           # Risk metrics calculations
├── visualisation.py     # Plotting and visualization
└── __init__.py          # Package initialization
```

## Key Components

### Simulation Engine (`simulation.py`)
- Implements Cholesky decomposition for correlated asset movements
- Runs parallel Monte Carlo simulations
- Generates portfolio paths and returns

### Metrics (`metrics.py`)
- Calculates Value at Risk (VaR) at multiple confidence levels
- Computes Sharpe Ratio for risk-adjusted returns
- Computes volatility, mean returns, and drawdown analysis

### Visualization (`visualisation.py`)
- Efficient frontier plots
- Portfolio return distributions
- Correlation heatmaps
- Cumulative return trajectories

## Configuration

Edit `config.py` to customize:
- Number of simulation paths
- Time horizons
- Asset allocations
- Risk-free rates
- Confidence levels for VaR

## Example Output

The simulator generates:
- **VaR Reports**: Maximum expected loss at confidence levels
- **Efficient Frontier**: Optimal portfolio combinations
- **Risk Metrics**: Sharpe ratio, volatility, correlation matrices
- **Visualizations**: Charts showing risk-return relationships

## Technical Details

### Monte Carlo Method
Uses daily returns with Cholesky decomposition to generate correlated asset paths:
1. Calculate historical correlation matrix
2. Decompose correlation via Cholesky
3. Generate random scenarios with correlated movements
4. Calculate portfolio metrics across all scenarios

### Risk Metrics
- **VaR (Value at Risk)**: Maximum loss expected with given confidence (e.g., 5th percentile)
- **Sharpe Ratio**: (Return - Risk-Free Rate) / Volatility
- **Efficient Frontier**: Optimal risk-return combinations

## Results Interpretation

- **Efficient Frontier**: Points on this curve represent optimal portfolios
- **VaR**: Portfolio could lose this amount or more with 5% probability over the period
- **Sharpe Ratio**: Higher values indicate better risk-adjusted returns
- **Correlation Heatmap**: Shows which assets move together (diversification opportunities)

## License

MIT License - See LICENSE file for details

## Author

Edmond Wang
