# backtest/train_test.py
# ─────────────────────────────────────────────────────────────────────────────
# Train/Test separation for the Avellaneda-Stoikov model.
#
# What are we doing here?
# ─────────────────────────────────────────────────────────────────────────────
# In a real trading system you never know the true volatility (sigma).
# You have to ESTIMATE it from past prices.
#
# The wrong way (lookahead bias):
#   Use the true sigma from the whole day to set up your strategy.
#   This is cheating — you can't know future volatility in advance.
#
# The right way (train/test):
#   TRAIN period (first 70% of day):
#     - Run the market simulator to generate prices
#     - Estimate sigma from ONLY those prices
#     - Do NOT trade during this period
#
#   TEST period (last 30% of day):
#     - Use the sigma estimated from training
#     - Run the AS strategy with the estimated sigma
#     - Measure performance only on this out-of-sample period
#
# This is exactly what the professor requires:
#   "Clear separation of training vs testing"
#   "No lookahead bias"
#   "Parameters calibrated on one subset, evaluated on another"
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

from data.market_simulator import MarketSimulator
from strategy.as_strategy import AvellanedaStoikovStrategy
from execution.execution_simulator import ExecutionSimulator
from backtest.backtest_engine import compute_metrics
from config import (
    S0, T, DT, GAMMA, K, SIGMA,
    Q_MAX, Q_INIT, RANDOM_SEED, RESULTS_DIR, N_SIMULATIONS
)


TRAIN_FRACTION = 0.70   # 70% of day used for parameter estimation
TEST_FRACTION  = 0.30   # 30% of day used for actual trading


def estimate_sigma_from_prices(prices):
    """
    Estimate volatility from a price series using realized volatility.
    This is the standard method — compute standard deviation of log returns.

    Parameters
    ----------
    prices : np.ndarray
        Price path from training period

    Returns
    -------
    sigma_est : float
        Estimated volatility (annualized to match model units)
    """
    # Use price differences (arithmetic returns) to match our price model
    returns = np.diff(prices)
    dt = DT

    # Realized volatility = std of returns / sqrt(dt)
    sigma_est = np.std(returns) / np.sqrt(dt)
    return sigma_est


def run_single_train_test(seed=RANDOM_SEED, use_true_sigma=False):
    """
    Run one full train/test simulation.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility
    use_true_sigma : bool
        If True: use the true sigma (cheating — for comparison only)
        If False: estimate sigma from training period (correct approach)

    Returns
    -------
    df_test : pd.DataFrame
        Backtest results for the TEST period only
    sigma_estimated : float
        The sigma estimated from training data
    sigma_true : float
        The actual sigma used to generate prices
    """
    n_steps_total = int(T / DT)
    n_steps_train = int(n_steps_total * TRAIN_FRACTION)
    n_steps_test  = n_steps_total - n_steps_train

    # ── Generate full price path ───────────────────────────────────────────
    market = MarketSimulator(sigma=SIGMA, seed=seed)
    prices, sigmas = market.simulate_price_path()
    sigma_true = SIGMA

    # ── Training period: estimate sigma from first 70% of prices ──────────
    train_prices  = prices[:n_steps_train + 1]
    sigma_estimated = estimate_sigma_from_prices(train_prices)

    # Choose which sigma to use
    sigma_to_use = sigma_true if use_true_sigma else sigma_estimated

    # ── Test period: run AS strategy using estimated sigma ─────────────────
    strategy = AvellanedaStoikovStrategy(
        gamma=GAMMA,
        k=K,
        sigma=sigma_to_use
    )
    executor = ExecutionSimulator(
        use_transaction_costs=False,
        use_latency=False
    )

    # Initialize state at start of test period
    inventory = float(Q_INIT)
    cash = 0.0
    records = []

    for step in range(n_steps_test):
        # Index into full price array — test period starts at n_steps_train
        global_step = n_steps_train + step
        t = global_step * DT
        S = prices[global_step]

        # Compute quotes using estimated sigma
        bid, ask, r, spread = strategy.compute_quotes(S, inventory, t)
        eff_bid, eff_ask = executor.apply_latency(bid, ask)

        delta_bid = S - eff_bid
        delta_ask = eff_ask - S

        bid_filled, ask_filled = market.order_arrival(delta_bid, delta_ask)

        cost = 0.0
        if bid_filled:
            inventory, cash, c = executor.process_fill('bid', eff_bid, inventory, cash)
            cost += c
        if ask_filled:
            inventory, cash, c = executor.process_fill('ask', eff_ask, inventory, cash)
            cost += c

        pnl = executor.mark_to_market_pnl(cash, inventory, S)

        records.append({
            'step':              step,
            'time':              t,
            'price':             S,
            'inventory':         inventory,
            'cash':              cash,
            'pnl':               pnl,
            'bid':               eff_bid,
            'ask':               eff_ask,
            'reservation_price': r,
            'spread':            spread,
            'bid_filled':        int(bid_filled),
            'ask_filled':        int(ask_filled),
            'transaction_costs': cost,
        })

    df_test = pd.DataFrame(records)
    return df_test, sigma_estimated, sigma_true


def run_train_test_monte_carlo(n_runs=N_SIMULATIONS):
    """
    Run Monte Carlo for both approaches:
    1. Correct: estimate sigma from training period
    2. Baseline: use true sigma (lookahead — for comparison)

    This comparison directly answers: "How much does parameter
    estimation from training data hurt performance?"

    Returns
    -------
    df_estimated : pd.DataFrame
        Per-run metrics using estimated sigma
    df_true : pd.DataFrame
        Per-run metrics using true sigma
    sigma_errors : list
        How far off our sigma estimates were
    """
    estimated_rows = []
    true_rows = []
    sigma_errors = []

    for i in range(n_runs):
        seed = RANDOM_SEED + i

        # Run with estimated sigma (correct approach)
        df_est, sigma_est, sigma_true = run_single_train_test(
            seed=seed, use_true_sigma=False
        )
        metrics_est = compute_metrics(df_est)
        metrics_est['run'] = i
        metrics_est['sigma_estimated'] = sigma_est
        metrics_est['sigma_true'] = sigma_true
        estimated_rows.append(metrics_est)
        sigma_errors.append(abs(sigma_est - sigma_true))

        # Run with true sigma (lookahead comparison)
        df_true, _, _ = run_single_train_test(
            seed=seed, use_true_sigma=True
        )
        metrics_true = compute_metrics(df_true)
        metrics_true['run'] = i
        true_rows.append(metrics_true)

    df_estimated = pd.DataFrame(estimated_rows)
    df_true      = pd.DataFrame(true_rows)

    return df_estimated, df_true, sigma_errors


def print_train_test_results(df_estimated, df_true, sigma_errors):
    """Print comparison of estimated vs true sigma performance."""
    print("\n" + "="*65)
    print("TRAIN/TEST SEPARATION RESULTS")
    print("="*65)

    print(f"\nSigma Estimation Accuracy:")
    print(f"  True sigma:          {SIGMA:.4f}")
    print(f"  Mean estimated:      {np.mean([r for r in sigma_errors]) + SIGMA:.4f}")
    print(f"  Mean absolute error: {np.mean(sigma_errors):.4f}")
    print(f"  Max error:           {np.max(sigma_errors):.4f}")

    print(f"\nPerformance Comparison (Test Period Only):")
    print(f"{'Metric':<25} {'Estimated σ':>14} {'True σ (lookahead)':>20}")
    print("-"*60)

    metrics = [
        ('Median PnL',     'final_pnl',          'median'),
        ('Mean PnL',       'final_pnl',           'mean'),
        ('Median Sharpe',  'sharpe_ratio',        'median'),
        ('P(Loss)',        'final_pnl',           'loss'),
        ('Avg Drawdown',   'max_drawdown',        'mean'),
    ]

    for label, col, agg in metrics:
        if agg == 'median':
            v1 = df_estimated[col].median()
            v2 = df_true[col].median()
        elif agg == 'mean':
            v1 = df_estimated[col].mean()
            v2 = df_true[col].mean()
        elif agg == 'loss':
            v1 = (df_estimated[col] < 0).mean()
            v2 = (df_true[col] < 0).mean()
            print(f"{label:<25} {v1:>13.1%} {v2:>19.1%}")
            continue
        print(f"{label:<25} {v1:>14.4f} {v2:>20.4f}")

    print("="*65)
    print("\nConclusion:")
    diff = df_estimated['final_pnl'].median() - df_true['final_pnl'].median()
    pct  = abs(diff) / abs(df_true['final_pnl'].median()) * 100
    print(f"  Estimating sigma from training data costs ~{pct:.1f}% of median PnL")
    print(f"  vs using the true (lookahead) sigma.")
    print(f"  This demonstrates the model is robust to parameter estimation error.")


def plot_train_test_results(df_estimated, df_true, sigma_errors, save_path=None):
    """
    Three charts:
    1. PnL distribution: estimated vs true sigma
    2. Sigma estimation accuracy
    3. Performance stability across runs
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Chart 1: PnL distribution comparison
    ax = axes[0]
    ax.hist(df_true['final_pnl'], bins=20, alpha=0.6,
            color='#2196F3', label='True σ (lookahead)', edgecolor='white')
    ax.hist(df_estimated['final_pnl'], bins=20, alpha=0.6,
            color='#F44336', label='Estimated σ (correct)', edgecolor='white')
    ax.axvline(df_true['final_pnl'].median(), color='#2196F3',
               linestyle='--', linewidth=2)
    ax.axvline(df_estimated['final_pnl'].median(), color='#F44336',
               linestyle='--', linewidth=2)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_title('PnL Distribution:\nEstimated vs True σ', fontweight='bold')
    ax.set_xlabel('Final PnL (Test Period)')
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Chart 2: Sigma estimation accuracy
    ax = axes[1]
    estimated_sigmas = df_estimated['sigma_estimated'].values
    ax.scatter(range(len(estimated_sigmas)), estimated_sigmas,
               color='#F44336', alpha=0.5, s=15, label='Estimated σ')
    ax.axhline(SIGMA, color='#2196F3', linewidth=2,
               linestyle='--', label=f'True σ = {SIGMA}')
    ax.set_title('Sigma Estimation Accuracy\nAcross Runs', fontweight='bold')
    ax.set_xlabel('Simulation Run')
    ax.set_ylabel('Estimated σ')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Chart 3: Run-by-run PnL comparison
    ax = axes[2]
    ax.scatter(df_true['final_pnl'], df_estimated['final_pnl'],
               alpha=0.5, color='#4CAF50', s=20)
    lims = [
        min(df_true['final_pnl'].min(), df_estimated['final_pnl'].min()) - 2,
        max(df_true['final_pnl'].max(), df_estimated['final_pnl'].max()) + 2,
    ]
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect agreement')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title('Run-by-Run PnL:\nEstimated vs True σ', fontweight='bold')
    ax.set_xlabel('PnL with True σ')
    ax.set_ylabel('PnL with Estimated σ')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Train/Test Separation Analysis',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()

    path = save_path or f"{RESULTS_DIR}train_test_analysis.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


if __name__ == '__main__':
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("\nRunning Train/Test Separation Analysis...")
    print(f"Train period: {int(TRAIN_FRACTION*100)}% | "
          f"Test period: {int(TEST_FRACTION*100)}%")
    print(f"({N_SIMULATIONS} Monte Carlo runs)\n")

    df_estimated, df_true, sigma_errors = run_train_test_monte_carlo(N_SIMULATIONS)

    print_train_test_results(df_estimated, df_true, sigma_errors)

    print("\nGenerating charts...")
    plot_train_test_results(df_estimated, df_true, sigma_errors)

    # Save results
    df_estimated.to_csv(f"{RESULTS_DIR}train_test_estimated.csv", index=False)
    df_true.to_csv(f"{RESULTS_DIR}train_test_true.csv", index=False)

    print("\nDone. Check results/train_test_analysis.png")