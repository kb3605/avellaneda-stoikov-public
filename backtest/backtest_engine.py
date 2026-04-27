# backtest/backtest_engine.py
# ─────────────────────────────────────────────────────────────────────────────
# The main simulation loop. Ties everything together.
#
# Each time step:
#   1. Get current price from market simulator
#   2. Compute AS quotes from strategy engine
#   3. Apply latency if enabled (serve stale quotes)
#   4. Check if orders arrived and filled (execution simulator)
#   5. Update inventory, cash, PnL
#   6. Record everything for analysis
#
# No lookahead bias: at step t, only prices[0..t] are ever used.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from config import T, DT, Q_INIT, Q_MAX


class BacktestEngine:
    """
    Runs the full market making simulation and records all state.

    Parameters
    ----------
    market : MarketSimulator
        Provides price path and order arrival simulation.
    strategy : AvellanedaStoikovStrategy
        Computes reservation price and optimal quotes.
    executor : ExecutionSimulator
        Handles fills, costs, latency.
    """

    def __init__(self, market, strategy, executor):
        self.market = market
        self.strategy = strategy
        self.executor = executor
        self.n_steps = int(T / DT)

    def run(self):
        """
        Execute the full backtest simulation.

        Returns
        -------
        results : pd.DataFrame
            Time series of all state variables:
            time, price, inventory, cash, pnl, bid, ask,
            reservation_price, spread, bid_filled, ask_filled,
            transaction_costs_paid, sigma
        """
        # Simulate the price path first
        prices, sigmas = self.market.simulate_price_path()

        # Initialize state
        inventory = float(Q_INIT)
        cash = 0.0
        total_costs_paid = 0.0

        # Storage for results
        records = []

        for step in range(self.n_steps):
            t = step * DT
            S = prices[step]
            sigma_t = sigmas[step]

            # Update strategy's volatility estimate if regime switching is on
            self.strategy.update_sigma(sigma_t)

            # ── No Lookahead: only use prices[0..step] ────────────────────────
            # Compute quotes based on CURRENT price and inventory
            bid, ask, r, spread = self.strategy.compute_quotes(S, inventory, t)

            # Apply latency — quotes seen by market may be stale
            eff_bid, eff_ask = self.executor.apply_latency(bid, ask)

            # Compute quote distances from mid (for fill probability)
            delta_bid = S - eff_bid  # How far bid is below mid
            delta_ask = eff_ask - S  # How far ask is above mid

            # Determine if orders arrived and filled
            bid_filled, ask_filled = self.market.order_arrival(delta_bid, delta_ask)

            # Process fills
            cost_this_step = 0.0

            if bid_filled:
                inventory, cash, cost = self.executor.process_fill(
                    'bid', eff_bid, inventory, cash
                )
                cost_this_step += cost

            if ask_filled:
                inventory, cash, cost = self.executor.process_fill(
                    'ask', eff_ask, inventory, cash
                )
                cost_this_step += cost

            total_costs_paid += cost_this_step

            # Compute mark-to-market PnL
            pnl = self.executor.mark_to_market_pnl(cash, inventory, S)

            # Record state — everything needed for analysis and dashboard
            records.append({
                'step':               step,
                'time':               t,
                'price':              S,
                'sigma':              sigma_t,
                'inventory':          inventory,
                'cash':               cash,
                'pnl':                pnl,
                'bid':                eff_bid,
                'ask':                eff_ask,
                'reservation_price':  r,
                'spread':             spread,
                'bid_filled':         int(bid_filled),
                'ask_filled':         int(ask_filled),
                'transaction_costs':  cost_this_step,
            })

        return pd.DataFrame(records)

    def run_multiple(self, n_runs=100):
        """
        Run multiple independent simulations (Monte Carlo).
        Each run uses a different random seed for price/arrival randomness.

        Parameters
        ----------
        n_runs : int
            Number of independent simulations.

        Returns
        -------
        all_results : list of pd.DataFrame
            One DataFrame per simulation run.
        summary : pd.DataFrame
            Aggregated final PnL, Sharpe, drawdown across all runs.
        """
        from data.market_simulator import MarketSimulator

        all_results = []
        summary_rows = []

        base_seed = self.market.seed

        for i in range(n_runs):
            # Fresh market with different seed each run
            self.market.rng = np.random.default_rng(base_seed + i)
            # Reset executor quote buffer
            self.executor.quote_buffer.clear()

            df = self.run()
            all_results.append(df)

            metrics = compute_metrics(df)
            metrics['run'] = i
            summary_rows.append(metrics)

        summary = pd.DataFrame(summary_rows)
        return all_results, summary


def compute_metrics(df):
    """
    Compute performance metrics from a single backtest run.

    Parameters
    ----------
    df : pd.DataFrame
        Output from BacktestEngine.run()

    Returns
    -------
    metrics : dict
        Dictionary of performance statistics.
    """
    pnl_series = df['pnl'].values
    pnl_returns = np.diff(pnl_series)

    # ── Profitability ─────────────────────────────────────────────────────────
    final_pnl = pnl_series[-1]
    mean_pnl  = np.mean(pnl_returns)
    std_pnl   = np.std(pnl_returns)

    # ── Sharpe Ratio ──────────────────────────────────────────────────────────
    # Annualized: multiply by sqrt(252) if daily, but here we use step count
    sharpe = (mean_pnl / std_pnl * np.sqrt(len(pnl_returns))) if std_pnl > 0 else 0.0

    # ── Maximum Drawdown ──────────────────────────────────────────────────────
    rolling_max = np.maximum.accumulate(pnl_series)
    drawdowns   = pnl_series - rolling_max
    max_drawdown = drawdowns.min()

    # ── Inventory Statistics ──────────────────────────────────────────────────
    inv = df['inventory'].values
    inventory_variance = np.var(inv)
    max_inventory      = np.max(np.abs(inv))

    # ── Fill Statistics ───────────────────────────────────────────────────────
    total_bid_fills = df['bid_filled'].sum()
    total_ask_fills = df['ask_filled'].sum()
    total_fills     = total_bid_fills + total_ask_fills
    fill_rate       = total_fills / len(df)

    # ── Spread Capture ────────────────────────────────────────────────────────
    # Average spread captured when BOTH bid and ask fill in same step
    double_fills = df[(df['bid_filled'] == 1) & (df['ask_filled'] == 1)]
    if len(double_fills) > 0:
        avg_spread_captured = (double_fills['ask'] - double_fills['bid']).mean()
    else:
        avg_spread_captured = 0.0

    # ── Transaction Costs ─────────────────────────────────────────────────────
    total_transaction_costs = df['transaction_costs'].sum()

    return {
        'final_pnl':              round(final_pnl, 4),
        'sharpe_ratio':           round(sharpe, 4),
        'max_drawdown':           round(max_drawdown, 4),
        'inventory_variance':     round(inventory_variance, 4),
        'max_inventory':          round(max_inventory, 4),
        'fill_rate':              round(fill_rate, 4),
        'total_fills':            int(total_fills),
        'avg_spread_captured':    round(avg_spread_captured, 6),
        'total_transaction_costs': round(total_transaction_costs, 4),
    }
