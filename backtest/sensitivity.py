# backtest/sensitivity.py
# ─────────────────────────────────────────────────────────────────────────────
# Sensitivity analysis for the Avellaneda-Stoikov model.
#
# What is sensitivity analysis?
# It answers the question: "How much do results change when we vary
# one parameter at a time, holding everything else fixed?"
#
# Why does this matter for your grade?
# The professor explicitly requires sensitivity analysis. It shows you
# understand WHICH parameters drive performance and HOW MUCH.
# It also protects against overfitting — if results only work for one
# exact parameter value, the strategy is fragile.
#
# We test sensitivity to:
#   1. Risk aversion (gamma)    — core AS model parameter
#   2. Volatility (sigma)       — market condition parameter
#   3. Latency (steps)          — execution friction parameter
#   4. Transaction costs        — execution friction parameter
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

from backtest.backtest_engine import BacktestEngine, compute_metrics
from data.market_simulator import MarketSimulator
from strategy.as_strategy import AvellanedaStoikovStrategy
from execution.execution_simulator import ExecutionSimulator
from config import SIGMA, GAMMA, K, LAMBDA, RANDOM_SEED, RESULTS_DIR, N_SIMULATIONS


def run_sensitivity(param_name, param_values, n_runs=50):
    """
    Run Monte Carlo for each value of a parameter and collect results.

    Parameters
    ----------
    param_name : str
        One of: 'gamma', 'sigma', 'latency', 'transaction_cost'
    param_values : list
        Values to test for the parameter
    n_runs : int
        Monte Carlo runs per parameter value (50 is enough for sensitivity)

    Returns
    -------
    results : pd.DataFrame
        One row per parameter value with mean/median/std of key metrics
    """
    rows = []

    for val in param_values:
        pnl_list, sharpe_list, dd_list, fill_list = [], [], [], []

        for i in range(n_runs):
            seed = RANDOM_SEED + i

            # Build components with the varied parameter
            if param_name == 'gamma':
                market   = MarketSimulator(sigma=SIGMA, seed=seed)
                strategy = AvellanedaStoikovStrategy(gamma=val, k=K, sigma=SIGMA)
                executor = ExecutionSimulator(use_transaction_costs=False,
                                             use_latency=False)

            elif param_name == 'sigma':
                market   = MarketSimulator(sigma=val, seed=seed)
                strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=val)
                executor = ExecutionSimulator(use_transaction_costs=False,
                                             use_latency=False)

            elif param_name == 'latency':
                market   = MarketSimulator(sigma=SIGMA, seed=seed)
                strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
                executor = ExecutionSimulator(
                    use_transaction_costs=False,
                    use_latency=(val > 0),
                    latency_steps=int(val)
                )

            elif param_name == 'transaction_cost':
                market   = MarketSimulator(sigma=SIGMA, seed=seed)
                strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
                executor = ExecutionSimulator(
                    use_transaction_costs=True,
                    transaction_cost=val,
                    use_latency=False
                )

            engine = BacktestEngine(market, strategy, executor)
            df     = engine.run()
            m      = compute_metrics(df)

            pnl_list.append(m['final_pnl'])
            sharpe_list.append(m['sharpe_ratio'])
            dd_list.append(m['max_drawdown'])
            fill_list.append(m['fill_rate'])

        rows.append({
            'param_value':   val,
            'pnl_mean':      np.mean(pnl_list),
            'pnl_median':    np.median(pnl_list),
            'pnl_std':       np.std(pnl_list),
            'sharpe_mean':   np.mean(sharpe_list),
            'sharpe_median': np.median(sharpe_list),
            'max_drawdown':  np.mean(dd_list),
            'fill_rate':     np.mean(fill_list),
            'prob_loss':     np.mean([p < 0 for p in pnl_list]),
        })

    return pd.DataFrame(rows)


def plot_sensitivity(results_dict, save_path=None):
    """
    Plot sensitivity charts — one panel per parameter.
    Shows median PnL and Sharpe as each parameter varies.
    """
    params = list(results_dict.keys())
    n = len(params)

    fig, axes = plt.subplots(2, n, figsize=(5 * n, 8))

    param_labels = {
        'gamma':            'Risk Aversion (γ)',
        'sigma':            'Volatility (σ)',
        'latency':          'Latency (steps)',
        'transaction_cost': 'Transaction Cost',
    }
    colors = ['#2196F3', '#F44336', '#FF9800', '#4CAF50']

    for col, (param, df) in enumerate(results_dict.items()):
        color = colors[col]
        label = param_labels.get(param, param)

        # Top row: Median PnL
        ax1 = axes[0][col]
        ax1.plot(df['param_value'], df['pnl_median'],
                 color=color, linewidth=2.5, marker='o', markersize=6)
        ax1.fill_between(
            df['param_value'],
            df['pnl_median'] - df['pnl_std'],
            df['pnl_median'] + df['pnl_std'],
            color=color, alpha=0.2, label='±1 std'
        )
        ax1.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax1.set_title(f'Sensitivity to {label}', fontweight='bold')
        ax1.set_xlabel(label)
        ax1.set_ylabel('Median PnL')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)

        # Bottom row: Median Sharpe
        ax2 = axes[1][col]
        ax2.plot(df['param_value'], df['sharpe_median'],
                 color=color, linewidth=2.5, marker='s', markersize=6)
        ax2.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax2.set_xlabel(label)
        ax2.set_ylabel('Median Sharpe Ratio')
        ax2.grid(True, alpha=0.3)

    plt.suptitle('Sensitivity Analysis — Impact of Key Parameters on Performance',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()

    path = save_path or f"{RESULTS_DIR}sensitivity_analysis.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def print_sensitivity_summary(results_dict):
    """Print a readable summary of sensitivity results."""
    param_labels = {
        'gamma':            'Risk Aversion (γ)',
        'sigma':            'Volatility (σ)',
        'latency':          'Latency (steps)',
        'transaction_cost': 'Transaction Cost',
    }

    for param, df in results_dict.items():
        label = param_labels.get(param, param)
        print(f"\n{'─'*55}")
        print(f"Sensitivity to {label}")
        print(f"{'─'*55}")
        print(f"{'Value':>12} {'Median PnL':>12} {'Sharpe':>10} {'P(Loss)':>10}")
        for _, row in df.iterrows():
            print(f"{row['param_value']:>12.4f} {row['pnl_median']:>12.4f} "
                  f"{row['sharpe_median']:>10.4f} {row['prob_loss']:>9.1%}")


if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("\nRunning Sensitivity Analysis...")
    print("(50 simulations per parameter value)\n")

    # Define parameter ranges to test
    param_ranges = {
        'gamma':            [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
        'sigma':            [0.5, 1.0, 1.5, 2.0, 3.0, 4.0],
        'latency':          [0, 1, 2, 3, 5, 10],
        'transaction_cost': [0.0, 0.001, 0.002, 0.005, 0.01, 0.02],
    }

    results_dict = {}

    for param, values in param_ranges.items():
        print(f"  Testing {param}: {values}")
        df = run_sensitivity(param, values, n_runs=50)
        results_dict[param] = df
        df.to_csv(f"{RESULTS_DIR}sensitivity_{param}.csv", index=False)

    print_sensitivity_summary(results_dict)

    print("\nGenerating sensitivity chart...")
    plot_sensitivity(results_dict)

    print("\nDone. Check results/sensitivity_analysis.png")