# main.py
# ─────────────────────────────────────────────────────────────────────────────
# Main entry point. Runs all 5 scenarios, prints a comparison table,
# and saves results to the results/ directory.
#
# Usage:
#   python main.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from backtest.backtest_engine import BacktestEngine, compute_metrics
from extensions.extensions import (
    build_baseline,
    build_with_transaction_costs,
    build_with_latency,
    build_with_regime_switching,
    build_full_frictions,
)
from config import RESULTS_DIR

os.makedirs(RESULTS_DIR, exist_ok=True)

SCENARIOS = {
    'Baseline':             build_baseline,
    'Transaction Costs':    build_with_transaction_costs,
    'Latency':              build_with_latency,
    'Regime Switching':     build_with_regime_switching,
    'Full Frictions':       build_full_frictions,
}


def run_all_scenarios():
    results   = {}
    summaries = {}

    for name, builder in SCENARIOS.items():
        print(f"Running: {name}...")
        market, strategy, executor = builder()
        engine = BacktestEngine(market, strategy, executor)
        df = engine.run()
        metrics = compute_metrics(df)

        results[name]   = df
        summaries[name] = metrics

        # Save to CSV
        df.to_csv(f"{RESULTS_DIR}{name.replace(' ', '_').lower()}.csv", index=False)
        print(f"  Final PnL: {metrics['final_pnl']:.4f} | "
              f"Sharpe: {metrics['sharpe_ratio']:.4f} | "
              f"Max DD: {metrics['max_drawdown']:.4f}")

    return results, summaries


def print_comparison_table(summaries):
    df = pd.DataFrame(summaries).T
    print("\n" + "="*70)
    print("SCENARIO COMPARISON")
    print("="*70)
    print(df[['final_pnl', 'sharpe_ratio', 'max_drawdown',
              'fill_rate', 'inventory_variance', 'total_transaction_costs']].to_string())
    print("="*70)


def plot_pnl_comparison(results):
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, df in results.items():
        ax.plot(df['time'], df['pnl'], label=name, linewidth=1.5)

    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.set_xlabel('Time')
    ax.set_ylabel('PnL')
    ax.set_title('PnL Comparison Across Scenarios')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}pnl_comparison.png", dpi=150)
    print(f"\nPnL chart saved to {RESULTS_DIR}pnl_comparison.png")


def plot_baseline_detail(df):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    # Price + quotes
    axes[0].plot(df['time'], df['price'], label='Mid Price', color='black', linewidth=1)
    axes[0].plot(df['time'], df['bid'], label='Bid', color='green', alpha=0.7, linewidth=0.8)
    axes[0].plot(df['time'], df['ask'], label='Ask', color='red', alpha=0.7, linewidth=0.8)
    axes[0].plot(df['time'], df['reservation_price'], label='Reservation Price',
                 color='blue', linestyle='--', linewidth=0.8)
    axes[0].set_ylabel('Price')
    axes[0].legend(fontsize=8)
    axes[0].set_title('Baseline: Price, Quotes, Reservation Price')
    axes[0].grid(True, alpha=0.3)

    # Inventory
    axes[1].plot(df['time'], df['inventory'], color='purple', linewidth=1)
    axes[1].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axes[1].set_ylabel('Inventory')
    axes[1].set_title('Inventory Over Time')
    axes[1].grid(True, alpha=0.3)

    # PnL
    axes[2].plot(df['time'], df['pnl'], color='darkblue', linewidth=1)
    axes[2].axhline(0, color='black', linewidth=0.5, linestyle='--')
    axes[2].set_ylabel('PnL')
    axes[2].set_xlabel('Time')
    axes[2].set_title('Mark-to-Market PnL')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}baseline_detail.png", dpi=150)
    print(f"Baseline detail chart saved to {RESULTS_DIR}baseline_detail.png")


if __name__ == '__main__':
    results, summaries = run_all_scenarios()
    print_comparison_table(summaries)
    plot_pnl_comparison(results)
    plot_baseline_detail(results['Baseline'])
    print("\nDone. Check the results/ folder.")
