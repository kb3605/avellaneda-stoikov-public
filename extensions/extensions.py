# extensions/extensions.py
# ─────────────────────────────────────────────────────────────────────────────
# Pre-built experiment configurations for each extension.
# Each function returns a fully configured (market, strategy, executor) tuple
# ready to plug into BacktestEngine.
#
# This is the key to your "before vs after" story in the presentation:
# run baseline(), then run with_transaction_costs(), compare results.
# ─────────────────────────────────────────────────────────────────────────────

from data.market_simulator import MarketSimulator
from strategy.as_strategy import AvellanedaStoikovStrategy
from execution.execution_simulator import ExecutionSimulator
from config import GAMMA, K, SIGMA, RANDOM_SEED


def build_baseline(seed=RANDOM_SEED):
    """
    Baseline AS model — clean, no frictions.
    This is the pure reproduction of the 2008 paper.
    """
    market   = MarketSimulator(sigma=SIGMA, seed=seed, regime_switching=False)
    strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
    executor = ExecutionSimulator(
        use_transaction_costs=False,
        use_latency=False
    )
    return market, strategy, executor


def build_with_transaction_costs(seed=RANDOM_SEED):
    """
    Extension 1: Add transaction costs.
    Every fill deducts 0.1% of fill price from cash.
    Expected result: lower PnL, same inventory behavior.
    """
    market   = MarketSimulator(sigma=SIGMA, seed=seed, regime_switching=False)
    strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
    executor = ExecutionSimulator(
        use_transaction_costs=True,
        use_latency=False
    )
    return market, strategy, executor


def build_with_latency(seed=RANDOM_SEED):
    """
    Extension 2: Add latency.
    Quotes are delayed by LATENCY_STEPS time steps.
    Stale quotes mean we're quoting wrong prices — fills happen at bad levels.
    Expected result: higher adverse selection, worse PnL.
    """
    market   = MarketSimulator(sigma=SIGMA, seed=seed, regime_switching=False)
    strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
    executor = ExecutionSimulator(
        use_transaction_costs=False,
        use_latency=True
    )
    return market, strategy, executor


def build_with_regime_switching(seed=RANDOM_SEED):
    """
    Extension 3: Volatility regime switching.
    Market alternates between low-vol (sigma=0.01) and high-vol (sigma=0.04).
    Strategy dynamically updates its sigma estimate each step.
    Expected result: performance degrades in high-vol periods.
    """
    market   = MarketSimulator(sigma=SIGMA, seed=seed, regime_switching=True)
    strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
    executor = ExecutionSimulator(
        use_transaction_costs=False,
        use_latency=False
    )
    return market, strategy, executor


def build_full_frictions(seed=RANDOM_SEED):
    """
    All extensions combined: transaction costs + latency + regime switching.
    This is the most realistic scenario.
    Expected result: substantially lower PnL than baseline.
    """
    market   = MarketSimulator(sigma=SIGMA, seed=seed, regime_switching=True)
    strategy = AvellanedaStoikovStrategy(gamma=GAMMA, k=K, sigma=SIGMA)
    executor = ExecutionSimulator(
        use_transaction_costs=True,
        use_latency=True
    )
    return market, strategy, executor
