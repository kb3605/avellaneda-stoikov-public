"""
Calibrate Avellaneda-Stoikov fill parameters (A, k) from TAQ trade data.

For each symbol:
  - Load all 10 trading days
  - Sample 3,000 seconds per day (30,000 total)
  - For each distance δ in [0.001, 0.10] compute empirical fill rate:
      fraction of sampled seconds where trade_min <= mid-δ OR trade_max >= mid+δ
  - Fit A * exp(-k * δ) via nonlinear least squares
  - Save results/calibration.json

Usage
-----
    python backtest/calibration.py
    python backtest/calibration.py --force
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

# Allow running from project root or from backtest/
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.market_simulator import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

SYMBOLS = ['AAPL', 'MSFT', 'AMD', 'PLUG']
DATES   = [
    '20230201', '20230202', '20230322', '20230323', '20230301',
    '20230302', '20230510', '20230511', '20230613', '20230614',
]

DISTANCES        = np.arange(0.001, 0.101, 0.001)   # 100 distance levels
SAMPLES_PER_DAY  = 3_000
RESULTS_PATH     = Path('results/calibration.json')

# Target fill rate: ~300 fills/day per side  →  300 / 23400 ≈ 0.01282 per second
# Solve A * exp(-k * d) = target_p  →  d = ln(A / target_p) / k
_TARGET_FILLS_PER_DAY = 300.0
_TARGET_P             = _TARGET_FILLS_PER_DAY / 23_400.0


# ── Core computation ───────────────────────────────────────────────────────────

def _fill_rate_curve(nbbo, trades, n_samples: int,
                     rng: np.random.Generator) -> np.ndarray:
    """
    Compute empirical fill rate at each distance for one trading day.

    Parameters
    ----------
    nbbo   : DataFrame with DatetimeIndex, column 'mid' (1-second bars)
    trades : DataFrame with DatetimeIndex, columns 'price', 'size'
    n_samples : number of seconds to sample
    rng    : random generator for reproducible sampling

    Returns
    -------
    fill_rates : ndarray of shape (len(DISTANCES),)
    """
    # Per-second trade min/max — seconds with no trades give NaN
    by_sec = trades.resample('1s')['price'].agg(['min', 'max'])

    # Sample seconds from the NBBO index (always fully populated after ffill)
    n = len(nbbo)
    idx_ints = rng.choice(n, size=min(n_samples, n), replace=False)
    sampled_ts = nbbo.index[idx_ints]

    mid_s = nbbo['mid'].iloc[idx_ints].to_numpy(dtype=float)              # (S,)
    tmin  = by_sec.reindex(sampled_ts)['min'].to_numpy(dtype=float)      # (S,)
    tmax  = by_sec.reindex(sampled_ts)['max'].to_numpy(dtype=float)      # (S,)

    # Vectorised across all 100 distances simultaneously
    # bid_hit[i, j] = True iff trade_min[i] <= mid[i] - dist[j]
    # NaN comparisons evaluate to False, correctly treating no-trade seconds as misses
    bid_hit = tmin[:, np.newaxis] <= (mid_s[:, np.newaxis] - DISTANCES[np.newaxis, :])
    ask_hit = tmax[:, np.newaxis] >= (mid_s[:, np.newaxis] + DISTANCES[np.newaxis, :])

    return (bid_hit | ask_hit).mean(axis=0)   # (100,)


def _fit_model(distances: np.ndarray, fill_rates: np.ndarray):
    """Fit A * exp(-k * x) to (distances, fill_rates). Returns (A, k)."""
    def model(x, A, k):
        return A * np.exp(-k * x)

    try:
        p0   = [float(fill_rates[0]), 10.0]
        popt, _ = curve_fit(
            model, distances, fill_rates,
            p0=p0, bounds=([0, 0.1], [np.inf, np.inf]),
            maxfev=10_000,
        )
        return float(popt[0]), float(popt[1])
    except Exception:
        log.warning('curve_fit failed — using fallback A=fill_rates[0], k=10')
        return float(fill_rates[0]), 10.0


# ── Public API ────────────────────────────────────────────────────────────────

def calibrate(data_dir: str = 'data/raw') -> dict:
    """Run calibration from scratch. Returns dict of per-symbol params."""
    loader = DataLoader(data_dir)
    rng    = np.random.default_rng(42)
    out    = {}

    for symbol in SYMBOLS:
        log.info(f'Calibrating {symbol} …')
        curves, spread_bps_list, tps_list, mid_prices = [], [], [], []

        for date in DATES:
            try:
                nbbo   = loader.load_nbbo(symbol, date)
                trades = loader.load_trades(symbol, date)
            except FileNotFoundError:
                log.warning(f'  missing {symbol} {date} — skipped')
                continue

            curves.append(_fill_rate_curve(nbbo, trades, SAMPLES_PER_DAY, rng))

            sp = ((nbbo['best_ask'] - nbbo['best_bid']) / nbbo['mid'] * 10_000).mean()
            spread_bps_list.append(float(sp))
            tps_list.append(len(trades) / (6.5 * 3600))
            mid_prices.append(float(nbbo['mid'].median()))

        if not curves:
            log.warning(f'  no data for {symbol} — skipped')
            continue

        avg_curve = np.mean(curves, axis=0)
        A, k      = _fit_model(DISTANCES, avg_curve)

        # 50% fill distance: A*exp(-k*d) = 0.5 → d = ln(2A)/k (only if 2A > 1)
        d50 = float(np.log(2 * A) / k) if (A > 0 and k > 0 and 2 * A > 1) else 0.0

        # Optimal half-width that targets ~300 fills/day per side
        # Derived from: A * exp(-k * d) = target_p  →  d = ln(A / target_p) / k
        if A > _TARGET_P and k > 0:
            optimal_half_width = float(np.log(A / _TARGET_P) / k)
        else:
            optimal_half_width = d50   # fallback: use 50% fill distance

        # Cap optimal_half_width at 3× the median NBBO half-spread in dollars.
        # Without this cap, illiquid quotes (JPM: $0.1021) far exceed the actual
        # NBBO spread ($0.028) and produce near-zero fill rates that cause the
        # inventory-adjustment to blow up the simulation.
        avg_nbbo_bps = float(np.mean(spread_bps_list))
        mid_price    = float(np.median(mid_prices))
        median_dollar_spread = avg_nbbo_bps / 10_000 * mid_price
        # max_hw = 3.0 * median_dollar_spread / 2.0   # cap at 2× the NBBO half-spread
        # if optimal_half_width > max_hw > 0:
        #     log.info(
        #         f'  {symbol}: capping opt_hw from {optimal_half_width:.4f} '
        #         f'to {max_hw:.4f} (3× NBBO half-spread)'
        #     )
        #     optimal_half_width = max_hw

        out[symbol] = {
            'k':                       round(k, 4),
            'A':                       round(A, 6),
            'avg_spread_bps':          round(avg_nbbo_bps, 4),
            'mid_price':               round(mid_price, 4),
            'trades_per_sec':          round(float(np.mean(tps_list)), 4),
            'implied_50pct_fill_dist': round(d50, 6),
            'optimal_half_width':      round(optimal_half_width, 6),
        }
        log.info(
            f'  {symbol}: A={A:.4f}  k={k:.2f}  '
            f'd50={d50:.4f}  opt_hw={optimal_half_width:.4f}  '
            f'spread={avg_nbbo_bps:.2f}bps  mid=${mid_price:.2f}'
        )

    return out


def run(force: bool = False, data_dir: str = 'data/raw') -> dict:
    """
    Return calibration params, loading from cache if available.

    Parameters
    ----------
    force    : if True, recompute even if cache exists
    data_dir : path to data/raw
    """
    if not force and RESULTS_PATH.exists():
        log.info(f'Loading cached calibration from {RESULTS_PATH}')
        return json.loads(RESULTS_PATH.read_text())

    params = calibrate(data_dir)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(params, indent=2))
    log.info(f'Saved calibration → {RESULTS_PATH}')
    return params


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if cache exists')
    args = parser.parse_args()
    run(force=args.force)
