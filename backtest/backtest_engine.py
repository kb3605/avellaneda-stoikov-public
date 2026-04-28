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


# ─────────────────────────────────────────────────────────────────────────────
# TAQ-based vectorised backtest (real market data)
# ─────────────────────────────────────────────────────────────────────────────

def _rolling_sigma(mid: np.ndarray, window: int = 1800) -> np.ndarray:
    """
    Per-second volatility using a rolling window over absolute price changes.
    Returns array of length N (same as mid).
    """
    changes = np.diff(mid)                          # length N-1
    s = (pd.Series(changes)
           .rolling(window, min_periods=1)
           .std()
           .bfill()
           .values)
    return np.concatenate([[s[0]], s])              # prepend so shape == (N,)


def run_backtest(
    nbbo_df,
    symbol_params: dict,
    gamma: float           = 5.0,
    spread_multiplier: int = 13,
    q_max: int             = 10,
    commission_bps: float  = 0.0,
    latency_seconds: int   = 0,
    vol_regime: str        = 'static',
    seed: int              = 42,
) -> dict:
    """
    Vectorised Avellaneda-Stoikov backtest on real NBBO data.

    Vectorised pre-computation
    --------------------------
    Outside the inventory loop we precompute:
      - sigma array (static scalar or rolling 30-min window)
      - gamma * sigma^2 array                          [N]
      - time-remaining array tau                       [N]
      - latency-shifted bid/ask price arrays           [N]
      - all random draws                               [N], [N]

    Inside the loop: inventory-adjusted bid/ask prices are computed, then
    fill probabilities are derived from the EFFECTIVE distance of each quoted
    price from the current mid.  This correctly models adverse selection under
    latency (stale quotes near current mid fill at higher rates).

    Parameters
    ----------
    nbbo_df          : 1-second NBBO bars (DatetimeIndex, cols: best_bid, best_ask, mid)
    symbol_params    : dict with keys 'k', 'A', 'avg_spread_bps'
    gamma            : risk-aversion coefficient
    spread_multiplier: quote half-spread = multiplier × median NBBO half-spread
    q_max            : inventory limit (±q_max shares)
    commission_bps   : one-way transaction cost in basis points
    latency_seconds  : quote staleness (steps)
    vol_regime       : 'static' (full-day σ) or 'rolling' (30-min window σ)
    seed             : RNG seed for reproducibility

    Returns
    -------
    dict with keys: pnl, sharpe, max_drawdown, fills,
                    inv_var, spread_capture, inventory_cost
    """
    mid = nbbo_df['mid'].values
    N   = len(mid)

    # ── 0. Data-quality guard ─────────────────────────────────────────────────
    # Replace any non-finite or non-positive mid values with forward-fill so
    # the inventory loop sees only clean prices.
    mid = mid.copy().astype(float)
    bad = ~np.isfinite(mid) | (mid <= 0)
    if bad.any():
        # forward-fill bad entries
        for i in np.where(bad)[0]:
            mid[i] = mid[i - 1] if i > 0 else np.nan
        # back-fill any leading NaNs
        first_good = np.where(~bad)[0]
        if len(first_good):
            mid[:first_good[0]] = mid[first_good[0]]

    # ── 1. Volatility ─────────────────────────────────────────────────────────
    if vol_regime == 'rolling':
        sigma_arr = _rolling_sigma(mid, window=1800)
    else:
        diffs = np.diff(mid)
        # Winsorise: remove diffs more than 10 MADs from the median before
        # computing sigma.  A single erroneous price tick can otherwise inflate
        # sigma by 100×, making inv_adj enormous and fill prices go haywire.
        med_diff = np.nanmedian(diffs)
        mad      = np.nanmedian(np.abs(diffs - med_diff))
        if mad > 0:
            clean_mask = np.abs(diffs - med_diff) <= 10 * mad
        else:
            clean_mask = np.isfinite(diffs)
        diffs_clean = diffs[clean_mask & np.isfinite(diffs)]
        sigma  = float(np.std(diffs_clean)) if len(diffs_clean) > 10 else 1e-6
        sigma  = sigma or 1e-6
        sigma_arr = np.full(N, sigma)

    if np.any(np.isnan(sigma_arr)):
        sigma_arr = np.nan_to_num(sigma_arr, nan=1e-6)

    # Precompute γσ²  (varies only under rolling vol)
    gamma_sig2 = gamma * sigma_arr ** 2                 # (N,)

    # ── 2. Half-spread ────────────────────────────────────────────────────────
    # Use per-symbol optimal_half_width (calibrated to ~300 fills/day) when
    # available; fall back to spread_multiplier × median NBBO half-spread.
    if symbol_params.get('optimal_half_width', 0.0) > 0.0:
        half_spread = float(symbol_params['optimal_half_width'])
    else:
        nbbo_spread   = nbbo_df['best_ask'].values - nbbo_df['best_bid'].values
        median_spread = float(np.median(nbbo_spread))
        half_spread   = spread_multiplier * median_spread / 2.0

    # ── 3. Fill-rate parameters ────────────────────────────────────────────────
    k = float(symbol_params['k'])
    A = float(symbol_params['A'])
    # p_base is the reference fill probability at the nominal half_spread.
    # It is NOT used directly in the inventory loop — fill probs are recomputed
    # from the effective distance of each quoted price from the current mid.
    # (Retained here for the inventory_cost metric below.)
    p_base = A * np.exp(-k * half_spread)

    # ── 4. Time remaining (normalised to [1/N … 1]) ───────────────────────────
    tau = np.linspace(1.0, 1.0 / N, N)                 # (N,)

    # ── 5. Latency-shifted quoted prices (q=0 baseline) ───────────────────────
    bid_q0 = mid - half_spread
    ask_q0 = mid + half_spread

    if latency_seconds > 0:
        lag         = latency_seconds
        bid_quoted  = np.roll(bid_q0, lag)
        ask_quoted  = np.roll(ask_q0, lag)
        # Find first finite entry at or after lag to avoid seeding with NaN
        seed_idx = lag
        while seed_idx < N and not np.isfinite(bid_q0[seed_idx]):
            seed_idx += 1
        seed_idx = min(seed_idx, N - 1)
        bid_quoted[:lag] = bid_q0[seed_idx]
        ask_quoted[:lag] = ask_q0[seed_idx]
    else:
        bid_quoted = bid_q0
        ask_quoted = ask_q0

    # ── 6. Commission (price terms) ────────────────────────────────────────────
    avg_mid    = float(mid.mean())
    commission = avg_mid * commission_bps / 10_000

    # ── 7. Random draws (all at once) ─────────────────────────────────────────
    rng      = np.random.default_rng(seed)
    rand_bid = rng.random(N)
    rand_ask = rng.random(N)

    # ── 8. Inventory loop (path-dependent — cannot be vectorised) ─────────────
    q         = 0
    cash      = 0.0
    bid_fills = 0
    ask_fills = 0
    ask_rev   = 0.0    # total ask revenue (what we received selling)
    bid_cost  = 0.0    # total bid cost   (what we paid buying)

    inventory  = np.empty(N + 1, dtype=np.int32)
    pnl_series = np.empty(N + 1)
    inventory[0]  = q
    pnl_series[0] = 0.0

    # Capital-at-risk cap: force-liquidate at mid if position value doubles
    capital_limit = q_max * avg_mid * 2.0

    for t in range(N):
        S = mid[t]

        # Skip malformed bars (already cleaned above, but guard for safety)
        if not (np.isfinite(S) and S > 0):
            inventory[t + 1]  = q
            pnl_series[t + 1] = pnl_series[t]
            continue

        # ── Inventory adjustment (two roles, kept separate) ───────────────────
        # inv_adj_prob: drives probability skew — uses full magnitude so the
        #   model correctly steers inventory toward zero.
        # inv_adj_price: drives quote skew — CLAMPED to [-half_spread, half_spread]
        #   so that our ask never drops below mid and bid never rises above mid.
        #   Without this clamp, a bad sigma estimate makes fill prices negative.
        inv_adj_prob  = q * gamma_sig2[t] * tau[t]
        inv_adj_price = float(np.clip(inv_adj_prob, -half_spread, half_spread))

        # Inventory-adjusted quoted prices
        # After clamping, ask_t ∈ [mid, mid+2·hs] and bid_t ∈ [mid-2·hs, mid]
        bid_t = bid_quoted[t] - inv_adj_price
        ask_t = ask_quoted[t] - inv_adj_price

        # Fill probabilities from effective distance of each quoted price from
        # the CURRENT mid.  This is the key latency fix:
        #
        #   No latency : bid_t = S - hs - inv_adj_price
        #                delta_bid = hs + inv_adj_price  ← same as old formula
        #
        #   Latency=30s: bid_t = mid[t-30] - hs - inv_adj_price
        #                delta_bid = (S - mid[t-30]) + hs + inv_adj_price
        #                If price drifted UP (S > mid[t-30]):  delta_bid > hs
        #                  → lower fill prob (bid farther from market) ✓
        #                If price drifted DOWN (S < mid[t-30]): delta_bid < hs
        #                  → higher fill prob (adverse selection) ✓
        #
        # The old approach used p_base × exp(±k·inv_adj_prob) which ignored the
        # latency-induced drift in quote distance, producing artificially high
        # fill probabilities when stale asks drifted close to the current mid.
        delta_bid = max(float(S - bid_t), 1e-6)
        delta_ask = max(float(ask_t - S), 1e-6)
        p_bid_t   = min(A * np.exp(-k * delta_bid), 1.0)
        p_ask_t   = min(A * np.exp(-k * delta_ask), 1.0)

        # Strict one-sided inventory cap: never deepen the breaching side
        can_bid = (q < q_max)
        can_ask = (q > -q_max)

        # Determine whether each side would fill independently
        bid_would_fill = (rand_bid[t] < p_bid_t) and can_bid
        ask_would_fill = (rand_ask[t] < p_ask_t) and can_ask

        # Single-fill-per-step: a real exchange processes one order per event.
        # When both sides trigger simultaneously, keep only the more aggressive
        # quote (smaller distance from mid = closer to the market).
        if bid_would_fill and ask_would_fill:
            if delta_bid <= delta_ask:
                ask_would_fill = False
            else:
                bid_would_fill = False

        # Fill events (commission is a one-way cost: buy costs more, sell yields less)
        if bid_would_fill:
            cost      = bid_t + commission   # what we pay
            cash     -= cost
            bid_cost += cost
            q         += 1
            bid_fills += 1

        if ask_would_fill:
            proceeds  = ask_t - commission   # what we receive
            cash     += proceeds
            ask_rev  += proceeds
            q         -= 1
            ask_fills += 1

        # Position-value safety cap: force-liquidate at mid if breached.
        # Should never trigger with correct data; guards against model blow-ups.
        if abs(q * S) > capital_limit:
            cash += q * S   # settle at current mid
            q     = 0

        inventory[t + 1]  = q
        pnl_series[t + 1] = cash + q * S

    # ── 9. Summary metrics ────────────────────────────────────────────────────
    final_pnl = float(cash + q * mid[-1])

    # Per-day Sharpe proxy: final PnL normalised by expected daily vol.
    # The true cross-date Sharpe is computed in summarize.py from the
    # 'pnl' column across all 10 dates (mean/std * sqrt(252)).
    returns_std = float(np.std(np.diff(pnl_series)))
    daily_vol   = returns_std * np.sqrt(N)     # σ_per_sec × √N = expected daily σ
    sharpe      = round(final_pnl / daily_vol, 4) if daily_vol > 1e-12 else 0.0

    # Max drawdown
    running_max  = np.maximum.accumulate(pnl_series)
    max_drawdown = float((running_max - pnl_series).max())

    total_fills = bid_fills + ask_fills

    # Spread capture: avg revenue per fill relative to avg mid, in bps
    if total_fills > 0:
        spread_capture = (ask_rev - bid_cost) / total_fills / avg_mid * 10_000
    else:
        spread_capture = 0.0

    # Inventory cost proxy: γ/2 · σ̄² · Var(q)
    inv_var       = float(np.var(inventory[1:]))
    inventory_cost = 0.5 * gamma * float(sigma_arr.mean() ** 2) * inv_var * N

    return {
        'pnl':            round(final_pnl, 4),
        'sharpe':         round(sharpe, 4),
        'max_drawdown':   round(max_drawdown, 4),
        'fills':          total_fills,
        'inv_var':        round(inv_var, 4),
        'spread_capture': round(spread_capture, 4),
        'inventory_cost': round(inventory_cost, 4),
    }
