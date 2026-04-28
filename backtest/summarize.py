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
    # Drop failed rows
    if 'error' in results.columns:
        results = results[results['error'].isna()].copy()

    # Cross-date annualised Sharpe: mean(daily_pnls) / std(daily_pnls) * sqrt(252)
    def _sharpe(series):
        s = series.std()
        return float(series.mean() / s * np.sqrt(252)) if s > 1e-12 else 0.0

    pivot = (
        results
        .groupby(['symbol', 'experiment'])['pnl']
        .apply(_sharpe)
        .unstack('experiment')
        .reindex(columns=EXP_ORDER)
        .reindex(['AAPL', 'MSFT', 'JPM', 'AMD', 'PLUG'])
    )

    print('═' * 82)
    print('  TABLE 2 — Mean Sharpe Ratio by Symbol × Experiment (averaged over 10 dates)')
    print('  Hypothesis: PLUG degrades more than AAPL under latency (each adverse fill')
    print('  is larger relative to spread for low-liquidity stocks)')
    print('═' * 82)
    print(pivot.to_string(float_format='{:.3f}'.format))
    print()

    # Highlight latency degradation
    print('  Latency degradation (baseline → latency_30s Sharpe drop):')
    for sym in pivot.index:
        base = pivot.loc[sym, 'baseline']
        lat  = pivot.loc[sym, 'latency_30s']
        drop = base - lat
        pct  = drop / abs(base) * 100 if base != 0 else float('nan')
        print(f'    {sym:5s}  {base:+.3f} → {lat:+.3f}   drop={drop:+.3f} ({pct:+.1f}%)')
    print()

    print('  NOTE: Sharpe computed across 10 trading days only.')
    print('  High values reflect low day-to-day PnL variance in sample,')
    print('  not necessarily high risk-adjusted returns.')
    print()
    print('  Mean daily PnL by symbol (baseline only):')
    base = results[results['experiment'] == 'baseline']
    print(base.groupby('symbol')['pnl'].agg(['mean', 'std']).round(2).to_string())
    print()


def main() -> None:
    _check(CALIB_PATH)
    _check(RESULTS_PATH)

    calib   = json.loads(CALIB_PATH.read_text())
    results = pd.read_parquet(RESULTS_PATH)

    print_calibration_table(calib)
    print_sharpe_table(results)


if __name__ == '__main__':
    main()
