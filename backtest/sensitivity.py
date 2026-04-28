"""
One-at-a-time (OAT) sensitivity analysis across all 4 symbols.

Each symbol uses its own calibrated k, A, and optimal_half_width.
Sweeps: gamma, spread_multiplier, q_max, latency_seconds.

Outputs
-------
  results/sensitivity_results.parquet    symbol, parameter, value, sharpe, …
  results/sensitivity_{SYM}.png          per-symbol 2×2 dual-axis chart
  results/sensitivity_comparison.png     4 subplots × 4 symbol lines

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

SYMBOLS = ['AAPL', 'MSFT', 'AMD', 'PLUG']
DATES   = [
    '20230201', '20230202', '20230322', '20230323', '20230301',
    '20230302', '20230510', '20230511', '20230613', '20230614',
]
DATA_DIR    = 'data/raw'
CALIB_PATH  = Path('results/calibration.json')
OUT_DIR     = Path('results')
OUT_PARQUET = OUT_DIR / 'sensitivity_results.parquet'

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
_SYM_COLORS  = {'AAPL': '#1565C0', 'MSFT': '#2E7D32', 'AMD': '#E65100', 'PLUG': '#880E4F'}
_SYM_MARKERS = {'AAPL': 'o',       'MSFT': 's',       'AMD': '^',       'PLUG': 'D'}


# ── Core helpers ──────────────────────────────────────────────────────────────

def _cross_date_sharpe(pnl_list: list) -> float:
    arr = np.array(pnl_list, dtype=float)
    mu  = arr.mean()
    sd  = arr.std(ddof=1)
    return float(mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


def _run_sweep(
    symbol: str,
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

        pnl_list, fills_list, inv_var_list = [], [], []
        for date, nbbo in nbbo_by_date.items():
            r = run_backtest(nbbo, sp, **kwargs)
            pnl_list.append(r['pnl'])
            fills_list.append(r['fills'])
            inv_var_list.append(r['inv_var'])

        sharpe = _cross_date_sharpe(pnl_list)
        rows.append({
            'symbol':       symbol,
            'parameter':    param_name,
            'value':        float(val),
            'mean_pnl':     float(np.mean(pnl_list)),
            'sharpe':       sharpe,
            'mean_fills':   float(np.mean(fills_list)),
            'mean_inv_var': float(np.mean(inv_var_list)),
        })
        log.info(f'  [{symbol}] {param_name}={val:>6}: sharpe={sharpe:+.3f}  pnl=${rows[-1]["mean_pnl"]:,.2f}')

    return rows


def _run_symbol(symbol: str, calib: dict, loader: DataLoader) -> list:
    sym_params   = calib[symbol]
    nbbo_by_date = {}
    for date in DATES:
        try:
            nbbo_by_date[date] = loader.load_nbbo(symbol, date)
        except FileNotFoundError:
            log.warning(f'Missing NBBO for {symbol} {date} — skipped')

    if not nbbo_by_date:
        log.warning(f'No data found for {symbol} — skipped entirely')
        return []

    n_bt = sum(len(v) for v in SWEEPS.values()) * len(nbbo_by_date)
    log.info(f'Sweeping {symbol} ({len(nbbo_by_date)} dates, ~{n_bt} backtests) …')
    rows = []
    for param_name, values in SWEEPS.items():
        rows.extend(_run_sweep(symbol, param_name, values, sym_params, nbbo_by_date))
    return rows


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_symbol(df: pd.DataFrame, symbol: str) -> None:
    """2×2 dual-axis OAT chart for a single symbol."""
    out    = OUT_DIR / f'sensitivity_{symbol}.png'
    sub_df = df[df['symbol'] == symbol]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, param in zip(axes.ravel(), SWEEPS):
        sub = sub_df[sub_df['parameter'] == param].sort_values('value')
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
        ax.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=8)

    bl = BASELINE
    fig.suptitle(
        f'One-at-a-Time Sensitivity Analysis — {symbol}\n'
        f'Baseline: γ={bl["gamma"]}, spread_mult={bl["spread_multiplier"]}, '
        f'q_max={bl["q_max"]}, latency={bl["latency_seconds"]}s',
        fontsize=12, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f'Saved: {out}')


def _plot_comparison(df: pd.DataFrame) -> None:
    """4-subplot comparison chart: one subplot per parameter, 4 symbol lines each."""
    out = OUT_DIR / 'sensitivity_comparison.png'

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, param in zip(axes.ravel(), SWEEPS):
        for sym in SYMBOLS:
            sub = df[(df['symbol'] == sym) & (df['parameter'] == param)].sort_values('value')
            if sub.empty:
                continue
            ax.plot(
                sub['value'], sub['sharpe'],
                marker=_SYM_MARKERS[sym], linewidth=2, markersize=6,
                color=_SYM_COLORS[sym], label=sym,
            )

        baseline_val = BASELINE.get(param)
        if baseline_val is not None:
            ax.axvline(baseline_val, color='black', linestyle='--',
                       linewidth=1.0, alpha=0.45, label=f'Baseline = {baseline_val}')

        ax.axhline(0, color='black', linewidth=0.5, alpha=0.3)
        ax.set_title(_PARAM_LABELS[param], fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel(_PARAM_LABELS[param], fontsize=9)
        ax.set_ylabel('Cross-date Sharpe', fontsize=9)
        ax.grid(alpha=0.3, linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8)

    fig.suptitle(
        'Sensitivity Analysis — Cross-date Sharpe by Symbol\n'
        'How does each liquidity tier respond to parameter changes?',
        fontsize=12, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f'Saved: {out}')


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(force: bool = False) -> pd.DataFrame:
    if not force and OUT_PARQUET.exists():
        df = pd.read_parquet(OUT_PARQUET)
        if 'symbol' in df.columns:
            log.info(f'Loading cached sensitivity results from {OUT_PARQUET}')
            for sym in SYMBOLS:
                if sym in df['symbol'].values:
                    _plot_symbol(df, sym)
            _plot_comparison(df)
            return df

    if not CALIB_PATH.exists():
        log.error(f'{CALIB_PATH} not found. Run backtest/run_all.py first.')
        sys.exit(1)

    calib  = json.loads(CALIB_PATH.read_text())
    loader = DataLoader(DATA_DIR)

    all_rows = []
    for sym in SYMBOLS:
        if sym not in calib:
            log.warning(f'{sym} not in calibration — skipped')
            continue
        all_rows.extend(_run_symbol(sym, calib, loader))

    if not all_rows:
        log.error('No results computed — check that data/raw/ is populated.')
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_PARQUET, index=False)
    log.info(f'Saved {len(df)} rows → {OUT_PARQUET}')

    for sym in SYMBOLS:
        if sym in df['symbol'].values:
            _plot_symbol(df, sym)
    _plot_comparison(df)
    return df


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run OAT sensitivity analysis for all symbols')
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if cache exists')
    args = parser.parse_args()
    run(force=args.force)
