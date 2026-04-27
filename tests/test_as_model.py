# tests/test_as_model.py
# ─────────────────────────────────────────────────────────────────────────────
# Unit tests for the Avellaneda-Stoikov model.
#
# Each test verifies one specific mathematical claim from the paper.
# We compute expected values BY HAND first, then check the code matches.
# If any test fails, we know exactly which equation is wrong.
# ─────────────────────────────────────────────────────────────────────────────

import sys
import os
import math
import numpy as np

# Add parent directory to path so imports work from tests/ folder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from strategy.as_strategy import AvellanedaStoikovStrategy
from data.market_simulator import MarketSimulator
from execution.execution_simulator import ExecutionSimulator
from backtest.backtest_engine import compute_metrics
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 1: Reservation Price
# Formula: r = S - q * gamma * sigma^2 * (T - t)
# ─────────────────────────────────────────────────────────────────────────────

def test_reservation_price_zero_inventory():
    """
    When inventory q=0, reservation price must equal mid price exactly.
    Economic meaning: no inventory, no adjustment needed.
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    S, q, t = 100.0, 0, 0.5

    r = strategy.reservation_price(S, q, t)

    assert r == S, (
        f"With zero inventory, reservation price should equal mid price.\n"
        f"Expected: {S}, Got: {r}"
    )
    print(f"  PASS: Zero inventory → r = S = {r:.4f}")


def test_reservation_price_long_inventory():
    """
    When long (q > 0), reservation price must be BELOW mid price.
    Economic meaning: we hold too much stock, so we value it less.
    We lower our quotes to encourage people to buy from us.

    Hand calculation:
    r = 100 - 5 * 0.01 * 4.0 * 0.5 = 100 - 0.1 = 99.9
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    S, q, t = 100.0, 5, 0.5
    T = 1.0
    time_remaining = T - t  # = 0.5

    r = strategy.reservation_price(S, q, t)

    # Hand computed expected value
    expected = S - q * strategy.gamma * strategy.sigma**2 * time_remaining
    # = 100 - 5 * 0.01 * 4.0 * 0.5
    # = 100 - 0.1
    # = 99.9

    assert r < S, f"Long inventory should push r below mid. Got r={r:.4f}, S={S}"
    assert abs(r - expected) < 1e-10, f"Expected {expected:.6f}, Got {r:.6f}"
    print(f"  PASS: Long inventory (q=5) → r = {r:.4f} < S = {S} ✓")
    print(f"        Hand calc: 100 - 5×0.01×4×0.5 = {expected:.4f}")


def test_reservation_price_short_inventory():
    """
    When short (q < 0), reservation price must be ABOVE mid price.
    Economic meaning: we're short stock, we value it more, raise quotes
    to encourage people to sell to us.

    Hand calculation:
    r = 100 - (-5) * 0.01 * 4.0 * 0.5 = 100 + 0.1 = 100.1
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    S, q, t = 100.0, -5, 0.5
    T = 1.0
    time_remaining = T - t

    r = strategy.reservation_price(S, q, t)
    expected = S - q * strategy.gamma * strategy.sigma**2 * time_remaining
    # = 100 - (-5) * 0.01 * 4.0 * 0.5 = 100.1

    assert r > S, f"Short inventory should push r above mid. Got r={r:.4f}, S={S}"
    assert abs(r - expected) < 1e-10, f"Expected {expected:.6f}, Got {r:.6f}"
    print(f"  PASS: Short inventory (q=-5) → r = {r:.4f} > S = {S} ✓")
    print(f"        Hand calc: 100 - (-5)×0.01×4×0.5 = {expected:.4f}")


def test_reservation_price_at_horizon():
    """
    At t=T (end of trading day), time_remaining = 0.
    Reservation price must equal mid price regardless of inventory.
    Economic meaning: at end of day, no more time to rebalance,
    the inventory adjustment term drops to zero.
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    S, q, t = 100.0, 8, 1.0  # t = T = 1.0

    r = strategy.reservation_price(S, q, t)

    assert abs(r - S) < 1e-10, (
        f"At t=T, reservation price should equal mid price. Got {r:.6f}"
    )
    print(f"  PASS: At horizon (t=T), r = S = {r:.4f} regardless of inventory ✓")


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 2: Optimal Spread
# Formula: delta* = (1/gamma)*ln(1 + gamma/k) + gamma*sigma^2*(T-t)/2
# ─────────────────────────────────────────────────────────────────────────────

def test_optimal_spread_positive():
    """Spread must always be positive."""
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)

    for t in [0.0, 0.25, 0.5, 0.75, 0.99]:
        spread = strategy.optimal_spread(t)
        assert spread > 0, f"Spread must be positive at t={t}. Got {spread:.6f}"

    print(f"  PASS: Spread is positive at all time steps ✓")


def test_optimal_spread_decreases_over_time():
    """
    Spread must decrease as time approaches T.
    Economic meaning: less time remaining = less inventory risk to hedge.
    The risk component (gamma*sigma^2*(T-t)/2) shrinks to zero at t=T.
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)

    spread_early = strategy.optimal_spread(0.0)
    spread_mid   = strategy.optimal_spread(0.5)
    spread_late  = strategy.optimal_spread(0.99)

    assert spread_early > spread_mid > spread_late, (
        f"Spread should decrease over time.\n"
        f"t=0: {spread_early:.6f}, t=0.5: {spread_mid:.6f}, t=0.99: {spread_late:.6f}"
    )
    print(f"  PASS: Spread decreases over time ✓")
    print(f"        t=0.0: {spread_early:.4f} | t=0.5: {spread_mid:.4f} | t=0.99: {spread_late:.4f}")


def test_optimal_spread_hand_calculation():
    """
    Verify spread formula against hand calculation.

    Parameters: gamma=0.01, k=1.5, sigma=2.0, t=0.0

    Base component:  (1/0.01) * ln(1 + 0.01/1.5)
                   = 100 * ln(1.006667)
                   = 100 * 0.006645
                   = 0.6645

    Risk component:  0.01 * 4.0 * 1.0 / 2
                   = 0.02

    Total spread: 0.6645 + 0.02 = 0.6845 (approx)
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    t = 0.0
    T = 1.0

    spread = strategy.optimal_spread(t)

    # Hand calculation
    base = (1.0 / 0.01) * math.log(1 + 0.01 / 1.5)
    risk = (0.01 * 4.0 * (T - t)) / 2.0
    expected = base + risk

    assert abs(spread - expected) < 1e-10, (
        f"Spread formula mismatch.\nExpected: {expected:.8f}, Got: {spread:.8f}"
    )
    print(f"  PASS: Spread hand calc verified ✓")
    print(f"        Base: {base:.6f} + Risk: {risk:.6f} = Total: {expected:.6f}")


def test_spread_widens_with_volatility():
    """
    Higher volatility must produce wider spreads.
    Economic meaning: more volatile market = more risk per fill = wider quotes needed.
    """
    strategy_low  = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=1.0)
    strategy_high = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=4.0)

    spread_low  = strategy_low.optimal_spread(0.5)
    spread_high = strategy_high.optimal_spread(0.5)

    assert spread_high > spread_low, (
        f"Higher volatility should widen spread.\n"
        f"sigma=1: {spread_low:.4f}, sigma=4: {spread_high:.4f}"
    )
    print(f"  PASS: Higher volatility → wider spread ✓")
    print(f"        sigma=1.0: {spread_low:.4f} | sigma=4.0: {spread_high:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 3: Optimal Quotes
# bid = r - delta*/2,  ask = r + delta*/2
# ─────────────────────────────────────────────────────────────────────────────

def test_quotes_symmetric_around_reservation_price():
    """
    Bid and ask must be equidistant from reservation price.
    The spread must equal ask - bid exactly.
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    S, q, t = 100.0, 0, 0.5

    bid, ask, r, spread = strategy.compute_quotes(S, q, t)

    assert abs((r - bid) - (ask - r)) < 1e-10, (
        f"Quotes not symmetric around reservation price.\n"
        f"r={r:.4f}, bid={bid:.4f}, ask={ask:.4f}"
    )
    assert abs((ask - bid) - spread) < 1e-10, (
        f"ask - bid should equal spread.\n"
        f"ask-bid={ask-bid:.6f}, spread={spread:.6f}"
    )
    print(f"  PASS: Quotes symmetric around r={r:.4f} ✓")
    print(f"        bid={bid:.4f} | r={r:.4f} | ask={ask:.4f} | spread={ask-bid:.4f}")


def test_bid_always_below_ask():
    """Bid must always be strictly below ask."""
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)

    for q in [-5, -1, 0, 1, 5]:
        for t in [0.0, 0.5, 0.9]:
            bid, ask, r, spread = strategy.compute_quotes(100.0, q, t)
            if not (bid == float('-inf') or ask == float('inf')):
                assert bid < ask, (
                    f"Bid must be below ask. q={q}, t={t}: bid={bid:.4f}, ask={ask:.4f}"
                )
    print(f"  PASS: Bid always below ask across all inventory levels ✓")


def test_quotes_skew_with_inventory():
    """
    When long, both bid and ask should be below their zero-inventory values.
    When short, both should be above.
    This is the core inventory management mechanism.
    """
    strategy = AvellanedaStoikovStrategy(gamma=0.01, k=1.5, sigma=2.0)
    S, t = 100.0, 0.5

    bid_neutral, ask_neutral, _, _ = strategy.compute_quotes(S, 0, t)
    bid_long,    ask_long,    _, _ = strategy.compute_quotes(S, 5, t)
    bid_short,   ask_short,   _, _ = strategy.compute_quotes(S, -5, t)

    assert bid_long < bid_neutral, "Long inventory should lower bid quote"
    assert ask_long < ask_neutral, "Long inventory should lower ask quote"
    assert bid_short > bid_neutral, "Short inventory should raise bid quote"
    assert ask_short > ask_neutral, "Short inventory should raise ask quote"

    print(f"  PASS: Quote skewing works correctly ✓")
    print(f"        Short:   bid={bid_short:.4f}, ask={ask_short:.4f}")
    print(f"        Neutral: bid={bid_neutral:.4f}, ask={ask_neutral:.4f}")
    print(f"        Long:    bid={bid_long:.4f}, ask={ask_long:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 4: Execution Simulator
# ─────────────────────────────────────────────────────────────────────────────

def test_bid_fill_increases_inventory():
    """When bid is filled, inventory increases by exactly 1."""
    executor = ExecutionSimulator(use_transaction_costs=False)
    inventory, cash, cost = executor.process_fill('bid', 99.5, 0, 1000.0)

    assert inventory == 1, f"Inventory should be 1 after bid fill. Got {inventory}"
    assert cash == 1000.0 - 99.5, f"Cash should decrease by fill price. Got {cash}"
    print(f"  PASS: Bid fill → inventory +1, cash -{99.5} ✓")


def test_ask_fill_decreases_inventory():
    """When ask is filled, inventory decreases by exactly 1."""
    executor = ExecutionSimulator(use_transaction_costs=False)
    inventory, cash, cost = executor.process_fill('ask', 100.5, 0, 1000.0)

    assert inventory == -1, f"Inventory should be -1 after ask fill. Got {inventory}"
    assert cash == 1000.0 + 100.5, f"Cash should increase by fill price. Got {cash}"
    print(f"  PASS: Ask fill → inventory -1, cash +{100.5} ✓")


def test_transaction_cost_applied():
    """
    With transaction costs enabled, every fill should deduct
    transaction_cost * fill_price from cash.
    """
    executor = ExecutionSimulator(
        transaction_cost=0.001,
        use_transaction_costs=True
    )
    fill_price = 100.0
    expected_cost = 0.001 * fill_price  # = 0.10

    _, cash_after, cost_paid = executor.process_fill('bid', fill_price, 0, 1000.0)

    expected_cash = 1000.0 - fill_price - expected_cost
    assert abs(cost_paid - expected_cost) < 1e-10, (
        f"Transaction cost wrong. Expected {expected_cost}, Got {cost_paid}"
    )
    assert abs(cash_after - expected_cash) < 1e-10, (
        f"Cash after fill wrong. Expected {expected_cash}, Got {cash_after}"
    )
    print(f"  PASS: Transaction cost = {cost_paid:.4f} correctly deducted ✓")


def test_inventory_constraint_respected():
    """
    At maximum inventory (Q_MAX), bid fills should be refused.
    At minimum inventory (-Q_MAX), ask fills should be refused.
    """
    from config import Q_MAX
    executor = ExecutionSimulator(use_transaction_costs=False)

    # At max long — should refuse bid fill
    inv_before = Q_MAX
    inv_after, cash_after, _ = executor.process_fill('bid', 100.0, inv_before, 1000.0)
    assert inv_after == inv_before, (
        f"Bid fill at Q_MAX should be refused. Inventory changed: {inv_before} → {inv_after}"
    )

    # At max short — should refuse ask fill
    inv_before = -Q_MAX
    inv_after, cash_after, _ = executor.process_fill('ask', 100.0, inv_before, 1000.0)
    assert inv_after == inv_before, (
        f"Ask fill at -Q_MAX should be refused. Inventory changed: {inv_before} → {inv_after}"
    )
    print(f"  PASS: Inventory constraints respected at ±{Q_MAX} ✓")


def test_mark_to_market_pnl():
    """
    PnL = cash + inventory * price.
    Verify this computes correctly for known values.
    """
    executor = ExecutionSimulator()

    cash = 500.0
    inventory = 3
    price = 100.0
    expected_pnl = 500.0 + 3 * 100.0  # = 800.0

    pnl = executor.mark_to_market_pnl(cash, inventory, price)
    assert abs(pnl - expected_pnl) < 1e-10, (
        f"PnL calculation wrong. Expected {expected_pnl}, Got {pnl}"
    )
    print(f"  PASS: PnL = cash + inventory×price = {pnl:.2f} ✓")


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 5: Market Simulator
# ─────────────────────────────────────────────────────────────────────────────

def test_price_path_starts_at_S0():
    """Price path must start exactly at S0."""
    from config import S0
    sim = MarketSimulator(seed=42)
    prices, _ = sim.simulate_price_path()

    assert prices[0] == S0, (
        f"Price path should start at S0={S0}. Got {prices[0]}"
    )
    print(f"  PASS: Price path starts at S0={S0} ✓")


def test_price_path_always_positive():
    """Stock prices must always stay positive (GBM property)."""
    sim = MarketSimulator(seed=42)
    prices, _ = sim.simulate_price_path()

    assert np.all(prices > 0), (
        f"All prices must be positive. Min price: {prices.min():.4f}"
    )
    print(f"  PASS: All prices positive. Min={prices.min():.4f}, Max={prices.max():.4f} ✓")


def test_fill_probability_decreases_with_distance():
    """
    Fill probability should be highest when quote is at mid,
    and decrease as quote moves further away.
    We test this by checking that closer quotes fill more often.
    """
    sim = MarketSimulator(seed=42)
    n_trials = 10000

    close_fills = sum(
        sim.order_arrival(0.01, 0.01)[0] for _ in range(n_trials)
    )
    far_fills = sum(
        sim.order_arrival(2.0, 2.0)[0] for _ in range(n_trials)
    )

    assert close_fills > far_fills, (
        f"Closer quotes should fill more. Close: {close_fills}, Far: {far_fills}"
    )
    print(f"  PASS: Fill rate decreases with distance ✓")
    print(f"        Close quotes: {close_fills/n_trials:.1%} fill rate")
    print(f"        Far quotes:   {far_fills/n_trials:.1%} fill rate")


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL TESTS
# ─────────────────────────────────────────────────────────────────────────────

def run_all_tests():
    tests = [
        # Reservation price
        ("Reservation Price: Zero inventory",       test_reservation_price_zero_inventory),
        ("Reservation Price: Long inventory",        test_reservation_price_long_inventory),
        ("Reservation Price: Short inventory",       test_reservation_price_short_inventory),
        ("Reservation Price: At horizon",            test_reservation_price_at_horizon),
        # Optimal spread
        ("Optimal Spread: Always positive",          test_optimal_spread_positive),
        ("Optimal Spread: Decreases over time",      test_optimal_spread_decreases_over_time),
        ("Optimal Spread: Hand calculation",         test_optimal_spread_hand_calculation),
        ("Optimal Spread: Widens with volatility",   test_spread_widens_with_volatility),
        # Quotes
        ("Quotes: Symmetric around r",               test_quotes_symmetric_around_reservation_price),
        ("Quotes: Bid always below ask",             test_bid_always_below_ask),
        ("Quotes: Skew with inventory",              test_quotes_skew_with_inventory),
        # Execution
        ("Execution: Bid fill increases inventory",  test_bid_fill_increases_inventory),
        ("Execution: Ask fill decreases inventory",  test_ask_fill_decreases_inventory),
        ("Execution: Transaction cost applied",      test_transaction_cost_applied),
        ("Execution: Inventory constraint",          test_inventory_constraint_respected),
        ("Execution: Mark-to-market PnL",            test_mark_to_market_pnl),
        # Market simulator
        ("Market: Price starts at S0",               test_price_path_starts_at_S0),
        ("Market: Prices always positive",           test_price_path_always_positive),
        ("Market: Fill probability vs distance",     test_fill_probability_decreases_with_distance),
    ]

    passed = 0
    failed = 0
    failures = []

    print("\n" + "="*65)
    print("AVELLANEDA-STOIKOV MODEL — UNIT TESTS")
    print("="*65)

    for name, test_fn in tests:
        print(f"\n▸ {name}")
        try:
            test_fn()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL: {e}")
            failed += 1
            failures.append(name)
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            failed += 1
            failures.append(name)

    print("\n" + "="*65)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)} tests")

    if failures:
        print("\nFailed tests:")
        for f in failures:
            print(f"  ✗ {f}")
    else:
        print("All tests passed. Math verified. ✓")
    print("="*65)


if __name__ == '__main__':
    run_all_tests()