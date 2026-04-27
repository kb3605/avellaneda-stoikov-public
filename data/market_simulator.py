# data/market_simulator.py
# ─────────────────────────────────────────────────────────────────────────────
# Simulates the market environment the market maker operates in.
#
# Two things are simulated here:
#   1. The mid price process — how the stock price moves over time
#      We use Geometric Brownian Motion (GBM): the standard model for stock prices.
#      dS = sigma * S * dW  (no drift — market maker is neutral on direction)
#
#   2. Order arrivals — whether a buy or sell order hits our quotes
#      We use a Poisson process: orders arrive randomly, but the further our
#      quote is from the mid price, the less likely it is to get filled.
#      This is the key link between quote placement and fill probability.
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from pathlib import Path
from config import (
    S0, SIGMA, T, DT, LAMBDA, K,
    SIGMA_LOW, SIGMA_HIGH, REGIME_SWITCH_PROB, RANDOM_SEED
)


class MarketSimulator:
    """
    Simulates stock price path and stochastic order arrivals.

    Parameters
    ----------
    sigma : float
        Volatility. Defaults to config value.
    seed : int
        Random seed for reproducibility.
    regime_switching : bool
        If True, volatility switches between low and high regimes randomly.
    """

    def __init__(self, sigma=SIGMA, seed=RANDOM_SEED, regime_switching=False):
        self.sigma = sigma
        self.seed = seed
        self.regime_switching = regime_switching
        self.n_steps = int(T / DT)
        self.rng = np.random.default_rng(seed)

    def simulate_price_path(self):
        """
        Generate a BM price path.

        Returns
        -------
        prices : np.ndarray of shape (n_steps + 1,)
            Simulated mid prices from t=0 to t=T.
        sigmas : np.ndarray of shape (n_steps + 1,)
            Volatility at each step (constant or regime-switched).
        """
        prices = np.zeros(self.n_steps + 1)
        sigmas = np.zeros(self.n_steps + 1)
        prices[0] = S0

        # Starting regime: always begin in low-vol
        current_sigma = SIGMA_LOW if self.regime_switching else self.sigma
        sigmas[0] = current_sigma

        for t in range(self.n_steps):
            # Regime switching: randomly flip between low and high vol
            if self.regime_switching:
                if self.rng.random() < REGIME_SWITCH_PROB:
                    current_sigma = (
                        SIGMA_HIGH if current_sigma == SIGMA_LOW else SIGMA_LOW
                    )
            sigmas[t + 1] = current_sigma

            # GBM step: S_{t+1} = S_t * exp(sigma * sqrt(dt) * Z)
            # where Z ~ N(0,1)
            dW = self.rng.standard_normal()
            prices[t + 1] = prices[t] + current_sigma * np.sqrt(DT) * dW

        return prices, sigmas

    def order_arrival(self, delta_bid, delta_ask):
        """
        Determine whether a bid fill, ask fill, both, or neither occurs at this step.

        The fill probability follows an exponential decay model from AS (2008):
            P(fill at bid) = lambda * exp(-k * delta_bid) * dt
            P(fill at ask) = lambda * exp(-k * delta_ask) * dt

        where delta_bid and delta_ask are the distances of our quotes from mid.
        Further from mid = lower fill probability.

        Parameters
        ----------
        delta_bid : float
            Distance of bid quote below the mid price (positive number).
        delta_ask : float
            Distance of ask quote above the mid price (positive number).

        Returns
        -------
        bid_filled : bool
        ask_filled : bool
        """
        # Clamp distances to avoid numerical issues
        delta_bid = max(delta_bid, 1e-8)
        delta_ask = max(delta_ask, 1e-8)

        # Fill probabilities from AS exponential model
        prob_bid = LAMBDA * np.exp(-K * delta_bid) * DT
        prob_ask = LAMBDA * np.exp(-K * delta_ask) * DT

        # Clamp to valid probability range
        prob_bid = min(prob_bid, 1.0)
        prob_ask = min(prob_ask, 1.0)

        bid_filled = self.rng.random() < prob_bid
        ask_filled = self.rng.random() < prob_ask

        return bool(bid_filled), bool(ask_filled)


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader — reads WRDS TAQ parquet files produced by pull_taq_data.py
# ─────────────────────────────────────────────────────────────────────────────

class DataLoader:
    """
    Loads WRDS TAQ parquet files and provides liquidity statistics.

    Parameters
    ----------
    data_dir : str or Path
        Root directory containing per-symbol subdirectories.
        Defaults to 'data/raw' relative to the working directory.
    """

    _TRADING_MINUTES = 6.5 * 60   # 390 minutes per regular session

    def __init__(self, data_dir: str = 'data/raw'):
        self.data_dir = Path(data_dir)

    def load_nbbo(self, symbol: str, date_str: str) -> pd.DataFrame:
        """
        Return 1-second NBBO bars for symbol on date_str.

        Columns: best_bid, best_ask, mid.
        Index:   DatetimeIndex (UTC-naive, Eastern market time).
        """
        path = self.data_dir / symbol / f'nbbo_{date_str}.parquet'
        if not path.exists():
            raise FileNotFoundError(f'NBBO not found: {path}')
        return pd.read_parquet(path)

    def load_trades(self, symbol: str, date_str: str) -> pd.DataFrame:
        """
        Return tick-level trades for symbol on date_str.

        Columns: price, size.
        Index:   DatetimeIndex (UTC-naive, Eastern market time).
        """
        path = self.data_dir / symbol / f'trades_{date_str}.parquet'
        if not path.exists():
            raise FileNotFoundError(f'Trades not found: {path}')
        return pd.read_parquet(path)

    def available_dates(self, symbol: str) -> list:
        """Return sorted list of date strings for which NBBO data exists."""
        sym_dir = self.data_dir / symbol
        if not sym_dir.exists():
            return []
        return sorted(
            p.stem.replace('nbbo_', '')
            for p in sym_dir.glob('nbbo_*.parquet')
        )

    def liquidity_stats(self, symbol: str, date_str: str) -> dict:
        """
        Return a dict of liquidity metrics useful for calibrating k and A.

        Keys
        ----
        avg_spread_bps  : time-averaged quoted spread in basis points
        trades_per_min  : average trades per minute over the session
        avg_trade_size  : mean trade size in shares
        """
        nbbo   = self.load_nbbo(symbol, date_str)
        trades = self.load_trades(symbol, date_str)

        spread_bps = (nbbo['best_ask'] - nbbo['best_bid']) / nbbo['mid'] * 10_000

        return {
            'avg_spread_bps': round(float(spread_bps.mean()), 4),
            'trades_per_min': round(len(trades) / self._TRADING_MINUTES, 2),
            'avg_trade_size': round(float(trades['size'].mean()), 1),
        }
