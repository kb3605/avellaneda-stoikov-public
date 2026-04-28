"""
Print summary tables from cached calibration and backtest results.

Usage
-----
    python backtest/summarize.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

CALIB_PATH   = Path('results/calibration.json')
RESULTS_PATH = Path('results/all_results.parquet')

EXP_ORDER = [
    'baseline', 'costs', 'latency_5s', 'latency_30s',
    'rolling_vol', 'all_extensions',
]


def _check(path: Path) -> None:
    if not path.exists():
        print(f'ERROR: {path} not found. Run backtest/run_all.py first.')
        sys.exit(1)


def print_calibration_table(calib: dict) -> None:
    rows = []
    for sym in ['AAPL', 'MSFT', 'JPM', 'AMD', 'PLUG']:
        if sym not in calib:
            continue
        p = calib[sym]
        rows.append({
            'symbol':          sym,
            'avg_spread_bps':  p['avg_spread_bps'],
            'k':               p['k'],
            'A':               p['A'],
            'trades_per_sec':  p['trades_per_sec'],
            '50pct_fill_dist': p['implied_50pct_fill_dist'],
        })

    df = pd.DataFrame(rows)
    print('═' * 72)
    print('  TABLE 1 — Calibration by Symbol')
    print('═' * 72)
    print(
        df.to_string(
            index=False,
            formatters={
                'avg_spread_bps':  '{:.2f}'.format,
                'k':               '{:.2f}'.format,
                'A':               '{:.4f}'.format,
                'trades_per_sec':  '{:.2f}'.format,
                '50pct_fill_dist': '{:.5f}'.format,
            },
        )
    )
    print()


def print_sharpe_table(results: pd.DataFrame) -> None:
    if 'error' in results.columns:
        results = results[results['error'].isna()].copy()

    # Exclude JPM — backtest has known instability (std PnL = $856)
    results_clean = results[results['symbol'] != 'JPM'].copy()

    def _sharpe(pnl_series):
        mu = pnl_series.mean()
        sd = pnl_series.std(ddof=1)
        return float(mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0

    pivot = (
        results_clean
        .groupby(['symbol', 'experiment'])['pnl']
        .apply(_sharpe)
        .unstack('experiment')
        .reindex(columns=EXP_ORDER)
        .reindex(['AAPL', 'MSFT', 'AMD', 'PLUG'])
    )

    print('=' * 82)
    print('  TABLE 2 — Cross-date Sharpe by Symbol x Experiment (10 dates)')
    print('  Hypothesis: less liquid stocks degrade more under latency')
    print('=' * 82)
    print(pivot.to_string(float_format='{:.3f}'.format))
    print()

    print('  Latency degradation (baseline -> latency_30s):')
    for sym in pivot.index:
        base = pivot.loc[sym, 'baseline']
        lat  = pivot.loc[sym, 'latency_30s']
        drop = base - lat
        pct  = drop / abs(base) * 100 if base != 0 else float('nan')
        print(f'    {sym:5s}  {base:+.3f} -> {lat:+.3f}   drop={drop:+.3f} ({pct:+.1f}%)')

    print()
    print('  NOTE: Sharpe computed across 10 trading days only.')
    print('  High values reflect low day-to-day PnL variance in small sample.')
    print('  Key finding is relative degradation across symbols, not absolute level.')
    print()
    print('  Mean daily PnL by symbol (baseline only):')
    base_df = results_clean[results_clean['experiment'] == 'baseline']
    summary = base_df.groupby('symbol')['pnl'].agg(['mean', 'std', 'min', 'max']).round(2)
    print(summary.to_string())
    print()
    print('  JPM excluded: PnL std = $856 indicates backtest instability.')
    print('  JPM requires separate debugging before results are reportable.')


def main() -> None:
    _check(CALIB_PATH)
    _check(RESULTS_PATH)

    calib   = json.loads(CALIB_PATH.read_text())
    results = pd.read_parquet(RESULTS_PATH)

    print_calibration_table(calib)
    print_sharpe_table(results)


if __name__ == '__main__':
    main()
