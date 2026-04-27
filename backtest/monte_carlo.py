# backtest/monte_carlo.py
# ─────────────────────────────────────────────────────────────────────────────
# Monte Carlo analysis for the Avellaneda-Stoikov model.
#
# Why Monte Carlo?
# A single backtest run is heavily influenced by one random price path.
# One lucky run can make a bad strategy look great.
# One unlucky run can make a good strategy look terrible.
#
# Monte Carlo runs N independent simulations, each with a different random
# seed, and shows the DISTRIBUTION of outcomes. This gives us:
#   - Median PnL across all runs (more reliable than a single run)
#   - Confidence intervals (how consistent is the strategy?)
#   - Probability of loss (what % of runs end negative?)
#   - Worst case drawdown (what's the tail risk?)
#
# This is what separates research-grade analysis from a single backtest.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

from backtest.backtest_engine import BacktestEngine, compute_metrics
from extensions.extensions import (
    build_baseline,
    build_with_transaction_costs,
    build_with_latency,
    build_with_regime_switching,
    build_full_frictions,
)
from config import N_SIMULATIONS, RANDOM_SEED, RESULTS_DIR


def run_monte_carlo(builder_fn, n_runs=N_SIMULATIONS, base_seed=RANDOM_SEED):
    """
    Run N independent simulations for a given scenario.

    Each run uses a different random seed so price paths and order
    arrivals are independent. This gives a proper distribution of outcomes.

    Parameters
    ----------
    builder_fn : callable
        One of the builder functions from extensions.py
    n_runs : int
        Number of independent simulations to run
    base_seed : int
        Base random seed. Run i uses seed base_seed + i.

    Returns
    -------
    all_pnl_curves : list of np.ndarray
        PnL time series from every run
    summary : pd.DataFrame
        One row per run with all performance metrics
    """
    all_pnl_curves = []
    summary_rows = []

    for i in range(n_runs):
        # Fresh components with different seed each run
        market, strategy, executor = builder_fn(seed=base_seed + i)
        engine = BacktestEngine(market, strategy, executor)
        df = engine.run()

        all_pnl_curves.append(df['pnl'].values)
        metrics = compute_metrics(df)
        metrics['run'] = i
        metrics['seed'] = base_seed + i
        summary_rows.append(metrics)

    summary = pd.DataFrame(summary_rows)
    return all_pnl_curves, summary


def compute_mc_statistics(summary):
    """
    Compute aggregate statistics across all Monte Carlo runs.

    Parameters
    ----------
    summary : pd.DataFrame
        Output from run_monte_carlo

    Returns
    -------
    stats : dict
        Summary statistics across all runs
    """
    pnl = summary['final_pnl']
    sharpe = summary['sharpe_ratio']
    drawdown = summary['max_drawdown']

    stats = {
        # PnL statistics
        'pnl_mean':         round(pnl.mean(), 4),
        'pnl_median':       round(pnl.median(), 4),
        'pnl_std':          round(pnl.std(), 4),
        'pnl_5th':          round(pnl.quantile(0.05), 4),
        'pnl_95th':         round(pnl.quantile(0.95), 4),
        'pnl_min':          round(pnl.min(), 4),
        'pnl_max':          round(pnl.max(), 4),
        'prob_of_loss':     round((pnl < 0).mean(), 4),

        # Sharpe statistics
        'sharpe_mean':      round(sharpe.mean(), 4),
        'sharpe_median':    round(sharpe.median(), 4),
        'sharpe_std':       round(sharpe.std(), 4),

        # Drawdown statistics
        'worst_drawdown':   round(drawdown.min(), 4),
        'avg_drawdown':     round(drawdown.mean(), 4),

        # Fill rate
        'avg_fill_rate':    round(summary['fill_rate'].mean(), 4),

        # Inventory
        'avg_inv_variance': round(summary['inventory_variance'].mean(), 4),
    }
    return stats


def run_all_scenarios_mc(n_runs=N_SIMULATIONS):
    """
    Run Monte Carlo for all 5 scenarios and return comparison.

    Returns
    -------
    all_curves : dict
        Scenario name -> list of PnL curves
    all_summaries : dict
        Scenario name -> per-run DataFrame
    all_stats : dict
        Scenario name -> aggregate statistics dict
    """
    scenarios = {
        'Baseline':          build_baseline,
        'Transaction Costs': build_with_transaction_costs,
        'Latency':           build_with_latency,
        'Regime Switching':  build_with_regime_switching,
        'Full Frictions':    build_full_frictions,
    }

    all_curves    = {}
    all_summaries = {}
    all_stats     = {}

    for name, builder in scenarios.items():
        print(f"  Running Monte Carlo: {name} ({n_runs} simulations)...")
        curves, summary = run_monte_carlo(builder, n_runs=n_runs)
        stats = compute_mc_statistics(summary)

        all_curves[name]    = curves
        all_summaries[name] = summary
        all_stats[name]     = stats

        print(f"    Median PnL: {stats['pnl_median']:.4f} | "
              f"Sharpe: {stats['sharpe_median']:.4f} | "
              f"P(loss): {stats['prob_of_loss']:.1%}")

    return all_curves, all_summaries, all_stats


def print_mc_comparison(all_stats):
    """Print a clean comparison table of Monte Carlo results."""
    print("\n" + "="*75)
    print("MONTE CARLO RESULTS — SCENARIO COMPARISON")
    print(f"{'Scenario':<22} {'Median PnL':>11} {'Mean PnL':>10} "
          f"{'Sharpe':>8} {'P(Loss)':>9} {'Worst DD':>10}")
    print("-"*75)
    for name, stats in all_stats.items():
        print(f"{name:<22} {stats['pnl_median']:>11.4f} {stats['pnl_mean']:>10.4f} "
              f"{stats['sharpe_median']:>8.4f} {stats['prob_of_loss']:>8.1%} "
              f"{stats['worst_drawdown']:>10.4f}")
    print("="*75)


def plot_mc_pnl_distributions(all_summaries, save_path=None):
    """
    Plot PnL distribution (histogram) for each scenario side by side.
    Shows clearly how frictions shift and widen the distribution.
    """
    fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=False)
    colors = ['#2196F3', '#FF9800', '#F44336', '#4CAF50', '#9C27B0']

    for ax, (name, summary), color in zip(axes, all_summaries.items(), colors):
        pnl = summary['final_pnl']
        ax.hist(pnl, bins=25, color=color, alpha=0.75, edgecolor='white')
        ax.axvline(pnl.median(), color='black', linestyle='--',
                   linewidth=1.5, label=f'Median: {pnl.median():.2f}')
        ax.axvline(0, color='red', linestyle='-', linewidth=0.8, alpha=0.5)
        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.set_xlabel('Final PnL')
        ax.set_ylabel('Frequency')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('PnL Distribution Across 100 Monte Carlo Simulations',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = save_path or f"{RESULTS_DIR}mc_pnl_distributions.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_mc_pnl_curves(all_curves, save_path=None):
    """
    Plot all PnL time series for each scenario — the 'fan chart'.
    Shows median path with confidence band (5th-95th percentile).
    """
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=False)
    colors = ['#2196F3', '#FF9800', '#F44336', '#4CAF50', '#9C27B0']
    n_steps = len(list(all_curves.values())[0][0])
    time = np.linspace(0, 1, n_steps)

    for ax, (name, curves), color in zip(axes, all_curves.items(), colors):
        curves_arr = np.array(curves)  # shape: (n_runs, n_steps)

        median = np.median(curves_arr, axis=0)
        p5     = np.percentile(curves_arr, 5, axis=0)
        p95    = np.percentile(curves_arr, 95, axis=0)

        # Plot individual runs (faint)
        for curve in curves_arr[:20]:  # Show first 20 only
            ax.plot(time, curve, color=color, alpha=0.08, linewidth=0.5)

        # Plot confidence band
        ax.fill_between(time, p5, p95, color=color, alpha=0.25,
                        label='5th-95th %ile')

        # Plot median
        ax.plot(time, median, color=color, linewidth=2,
                label=f'Median')

        ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.set_xlabel('Time')
        ax.set_ylabel('PnL')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('PnL Paths — Median with 90% Confidence Band',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()

    path = save_path or f"{RESULTS_DIR}mc_pnl_curves.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def plot_mc_summary_bars(all_stats, save_path=None):
    """
    Bar chart comparing median PnL and Sharpe across all scenarios.
    Clean visual for the presentation.
    """
    names   = list(all_stats.keys())
    medians = [all_stats[n]['pnl_median'] for n in names]
    sharpes = [all_stats[n]['sharpe_median'] for n in names]
    colors  = ['#2196F3', '#FF9800', '#F44336', '#4CAF50', '#9C27B0']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Median PnL
    bars = ax1.bar(names, medians, color=colors, edgecolor='white', linewidth=0.5)
    ax1.axhline(0, color='black', linewidth=0.8)
    ax1.set_title('Median PnL by Scenario', fontweight='bold')
    ax1.set_ylabel('Median Final PnL')
    ax1.tick_params(axis='x', rotation=15)
    ax1.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, medians):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=9)

    # Median Sharpe
    bars2 = ax2.bar(names, sharpes, color=colors, edgecolor='white', linewidth=0.5)
    ax2.axhline(0, color='black', linewidth=0.8)
    ax2.set_title('Median Sharpe Ratio by Scenario', fontweight='bold')
    ax2.set_ylabel('Median Sharpe Ratio')
    ax2.tick_params(axis='x', rotation=15)
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars2, sharpes):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.05,
                 f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    plt.suptitle('Monte Carlo Summary — 100 Simulations', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()

    path = save_path or f"{RESULTS_DIR}mc_summary_bars.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("\nRunning Monte Carlo Analysis...")
    print(f"({N_SIMULATIONS} simulations per scenario)\n")

    all_curves, all_summaries, all_stats = run_all_scenarios_mc(N_SIMULATIONS)

    print_mc_comparison(all_stats)

    print("\nGenerating charts...")
    plot_mc_pnl_distributions(all_summaries)
    plot_mc_pnl_curves(all_curves)
    plot_mc_summary_bars(all_stats)

    # Save full summary to CSV
    for name, summary in all_summaries.items():
        fname = name.replace(' ', '_').lower()
        summary.to_csv(f"{RESULTS_DIR}mc_{fname}.csv", index=False)

    print("\nDone. Check the results/ folder for charts and CSVs.")