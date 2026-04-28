"""
One-at-a-time (OAT) sensitivity analysis on the A-S model using AAPL TAQ data.

Parameters swept (one at a time, all others held at baseline):
  gamma, spread_multiplier, q_max, latency_seconds

Outputs
-------
  results/sensitivity_results.parquet
  results/sensitivity_analysis.png

Usage
-----
    python backtest/sensitivity.py
    python backtest/sensitivity.py --force
"""

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from backtest.backtest_engine import run_backtest
from data.market_simulator import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

SYMBOL   = 'AAPL'
DATES    = [
    '20230201', '20230202', '20230322', '20230323', '20230301',
    '20230302', '20230510', '20230511', '20230613', '20230614',
]
DATA_DIR    = 'data/raw'
CALIB_PATH  = Path('results/calibration.json')
OUT_DIR     = Path('results')
OUT_PARQUET = OUT_DIR / 'sensitivity_results.parquet'
OUT_PNG     = OUT_DIR / 'sensitivity_analysis.png'

BASELINE = dict(gamma=5.0, spread_multiplier=13, q_max=10, latency_seconds=0)

SWEEPS = {
    'gamma':             [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    'spread_multiplier': [5, 7, 9, 11, 13, 15, 18, 22],
    'q_max':             [3, 5, 7, 10, 15, 20],
    'latency_seconds':   [0, 1, 5, 10, 20, 30, 45, 60],
}

_PARAM_LABELS = {
    'gamma':             'Risk-Aversion  γ',
    'spread_multiplier': 'Spread Multiplier',
    'q_max':             'Inventory Limit  q_max',
    'latency_seconds':   'Latency  (seconds)',
}


def _cross_date_sharpe(pnl_list: list) -> float:
    arr = np.array(pnl_list, dtype=float)
    mu  = arr.mean()
    sd  = arr.std(ddof=1)
    return float(mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


def _run_sweep(
    param_name: str,
    values: list,
    sym_params: dict,
    nbbo_by_date: dict,
) -> list:
    rows = []
    for val in values:
        kwargs = dict(BASELINE)
        kwargs[param_name] = val

        # optimal_half_width overrides spread_multiplier in the engine;
        # clear it so the spread_multiplier sweep actually varies the half-spread.
        sp = dict(sym_params)
        if param_name == 'spread_multiplier':
            sp['optimal_half_width'] = 0.0

        pnl_list     = []
        fills_list   = []
        inv_var_list = []

        for date, nbbo in nbbo_by_date.items():
            r = run_backtest(nbbo, sp, **kwargs)
            pnl_list.append(r['pnl'])
            fills_list.append(r['fills'])
            inv_var_list.append(r['inv_var'])

        sharpe = _cross_date_sharpe(pnl_list)
        rows.append({
            'parameter':    param_name,
            'value':        float(val),
            'mean_pnl':     float(np.mean(pnl_list)),
            'sharpe':       sharpe,
            'mean_fills':   float(np.mean(fills_list)),
            'mean_inv_var': float(np.mean(inv_var_list)),
        })
        log.info(f'  {param_name}={val:>6}: sharpe={sharpe:+.3f}  pnl=${rows[-1]["mean_pnl"]:,.2f}')

    return rows


def _plot(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes_flat = axes.ravel()

    for ax, param in zip(axes_flat, SWEEPS):
        sub = df[df['parameter'] == param].sort_values('value')
        ax2 = ax.twinx()

        l1, = ax.plot(sub['value'], sub['sharpe'],
                      'o-', color='#1565C0', linewidth=2, markersize=6,
                      label='Cross-date Sharpe')
        l2, = ax2.plot(sub['value'], sub['mean_pnl'],
                       's--', color='#2E7D32', linewidth=2, markersize=6,
                       label='Mean Daily PnL ($)')

        baseline_val = BASELINE.get(param)
        if baseline_val is not None:
            ax.axvline(baseline_val, color='#E53935', linestyle='--',
                       linewidth=1.4, alpha=0.8, label=f'Baseline = {baseline_val}')

        ax.axhline(0, color='black', linewidth=0.5, alpha=0.35)
        ax.set_title(_PARAM_LABELS[param], fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel(_PARAM_LABELS[param], fontsize=9)
        ax.set_ylabel('Cross-date Sharpe', color='#1565C0', fontsize=9)
        ax2.set_ylabel('Mean Daily PnL ($)', color='#2E7D32', fontsize=9)
        ax.tick_params(axis='y', labelcolor='#1565C0')
        ax2.tick_params(axis='y', labelcolor='#2E7D32')
        ax.grid(alpha=0.3, linewidth=0.6)
        ax.spines[['top']].set_visible(False)
        ax2.spines[['top']].set_visible(False)

        handles = [l1, l2]
        ax.legend(handles, [h.get_label() for h in handles], fontsize=8)

    bl = BASELINE
    fig.suptitle(
        f'One-at-a-Time Sensitivity Analysis — {SYMBOL}\n'
        f'Baseline: γ={bl["gamma"]}, spread_mult={bl["spread_multiplier"]}, '
        f'q_max={bl["q_max"]}, latency={bl["latency_seconds"]}s',
        fontsize=12, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f'Saved: {OUT_PNG}')


def run(force: bool = False) -> pd.DataFrame:
    if not force and OUT_PARQUET.exists():
        log.info(f'Loading cached sensitivity results from {OUT_PARQUET}')
        df = pd.read_parquet(OUT_PARQUET)
        _plot(df)
        return df

    if not CALIB_PATH.exists():
        log.error(f'{CALIB_PATH} not found. Run backtest/run_all.py first.')
        sys.exit(1)

    calib      = json.loads(CALIB_PATH.read_text())
    sym_params = calib[SYMBOL]

    loader       = DataLoader(DATA_DIR)
    nbbo_by_date = {}
    for date in DATES:
        try:
            nbbo_by_date[date] = loader.load_nbbo(SYMBOL, date)
        except FileNotFoundError:
            log.warning(f'Missing NBBO for {SYMBOL} {date} — skipped')

    if not nbbo_by_date:
        log.error(f'No {SYMBOL} data found in {DATA_DIR}')
        sys.exit(1)

    log.info(f'Loaded {len(nbbo_by_date)} AAPL dates. Running {sum(len(v) for v in SWEEPS.values())} backtests...')

    all_rows = []
    for param_name, values in SWEEPS.items():
        log.info(f'Sweeping {param_name} → {values}')
        all_rows.extend(_run_sweep(param_name, values, sym_params, nbbo_by_date))

    df = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    log.info(f'Saved {len(df)} rows → {OUT_PARQUET}')

    _plot(df)
    return df


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run OAT sensitivity analysis on AAPL')
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if cache exists')
    args = parser.parse_args()
    run(force=args.force)
