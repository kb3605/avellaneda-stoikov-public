"""
Monte Carlo analysis for the Avellaneda-Stoikov model.

ANALYSIS 1 — Parameter uncertainty (100 simulations)
  Sample gamma ~ Uniform(0.5, 8.0), spread_multiplier ~ Uniform(9, 18),
  q_max ~ Uniform(7, 15) [round to int].
  Run each draw on all 10 AAPL dates; record mean_pnl, cross-date Sharpe, etc.
  Plots: gamma vs Sharpe scatter coloured by spread_multiplier; PnL histogram.

ANALYSIS 2 — Bootstrap Sharpe confidence intervals (1000 bootstraps)
  For each symbol's baseline experiment, resample the 10 daily PnL values
  1000 times with replacement and compute Sharpe each time.
  Plots: horizontal bar chart with 90% CI error bars.
  Prints: summary table.

Outputs
-------
  results/mc_parameter_uncertainty.png
  results/mc_bootstrap_sharpe.png
  results/mc_bootstrap_results.parquet

Usage
-----
    python backtest/monte_carlo.py
    python backtest/monte_carlo.py --force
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
SYMBOLS  = ['AAPL', 'MSFT', 'AMD', 'PLUG']
DATES    = [
    '20230201', '20230202', '20230322', '20230323', '20230301',
    '20230302', '20230510', '20230511', '20230613', '20230614',
]
DATA_DIR        = 'data/raw'
CALIB_PATH      = Path('results/calibration.json')
RESULTS_PATH    = Path('results/all_results.parquet')
OUT_DIR         = Path('results')
OUT_UNCERTAINTY = OUT_DIR / 'mc_parameter_uncertainty.png'
OUT_BOOTSTRAP   = OUT_DIR / 'mc_bootstrap_sharpe.png'
OUT_BOOTSTRAP_PQ = OUT_DIR / 'mc_bootstrap_results.parquet'

N_UNCERTAINTY = 100
N_BOOTSTRAP   = 1000
RNG_SEED      = 42


def _sharpe(arr) -> float:
    arr = np.asarray(arr, dtype=float)
    mu  = arr.mean()
    sd  = arr.std(ddof=1)
    return float(mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


# ── Analysis 1: Parameter uncertainty ────────────────────────────────────────

def _run_parameter_uncertainty(calib: dict, loader: DataLoader) -> pd.DataFrame:
    # Clear optimal_half_width so spread_multiplier is actually applied.
    sp_base = dict(calib[SYMBOL])
    sp_base['optimal_half_width'] = 0.0

    nbbo_by_date = {}
    for date in DATES:
        try:
            nbbo_by_date[date] = loader.load_nbbo(SYMBOL, date)
        except FileNotFoundError:
            log.warning(f'Missing AAPL {date} — skipped')

    rng  = np.random.default_rng(RNG_SEED)
    rows = []

    for i in range(N_UNCERTAINTY):
        gamma   = float(rng.uniform(0.5, 8.0))
        spmult  = int(round(float(rng.uniform(9, 18))))
        qmax    = int(round(float(rng.uniform(7, 15))))

        pnl_list   = []
        dd_list    = []
        fills_list = []

        for date, nbbo in nbbo_by_date.items():
            r = run_backtest(
                nbbo, sp_base,
                gamma=gamma, spread_multiplier=spmult, q_max=qmax,
                commission_bps=0.0, latency_seconds=0, vol_regime='static',
            )
            pnl_list.append(r['pnl'])
            dd_list.append(r['max_drawdown'])
            fills_list.append(r['fills'])

        rows.append({
            'sim':           i,
            'gamma':         gamma,
            'spread_mult':   spmult,
            'q_max':         qmax,
            'mean_pnl':      float(np.mean(pnl_list)),
            'sharpe':        _sharpe(pnl_list),
            'mean_drawdown': float(np.mean(dd_list)),
            'mean_fills':    float(np.mean(fills_list)),
            'all_pnl':       pnl_list,
        })

        if (i + 1) % 25 == 0:
            log.info(f'  MC1: {i + 1}/{N_UNCERTAINTY} done')

    return pd.DataFrame(rows)


def _plot_parameter_uncertainty(df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f'Monte Carlo: Parameter Uncertainty — AAPL  ({N_UNCERTAINTY} simulations)',
        fontsize=12, fontweight='bold',
    )

    # Scatter: gamma vs cross-date Sharpe, coloured by spread_multiplier
    sc = ax1.scatter(
        df['gamma'], df['sharpe'],
        c=df['spread_mult'], cmap='plasma',
        s=60, alpha=0.75, edgecolors='white', linewidths=0.4,
    )
    plt.colorbar(sc, ax=ax1, label='Spread Multiplier', fraction=0.04)
    ax1.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.4)
    ax1.set_xlabel('Risk Aversion  γ', fontsize=10)
    ax1.set_ylabel('Cross-date Sharpe', fontsize=10)
    ax1.set_title('γ vs Sharpe  (coloured by spread_multiplier)', fontsize=10, fontweight='bold')
    ax1.grid(alpha=0.3)
    ax1.spines[['top', 'right']].set_visible(False)

    # Histogram of every individual daily PnL across all simulations
    all_pnls = [p for row_pnls in df['all_pnl'] for p in row_pnls]
    n_obs    = len(all_pnls)
    mean_val = float(np.mean(all_pnls))

    ax2.hist(all_pnls, bins=40, color='#1565C0', edgecolor='white',
             linewidth=0.5, alpha=0.8)
    ax2.axvline(0, color='black', linewidth=1.0, linestyle='--', alpha=0.5)
    ax2.axvline(mean_val, color='#E53935', linewidth=1.5,
                label=f'Mean = ${mean_val:,.2f}')
    ax2.set_xlabel('Daily PnL ($)', fontsize=10)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title(
        f'Distribution of Daily PnL Outcomes\n'
        f'({n_obs:,} obs = {N_UNCERTAINTY} sims × {n_obs // N_UNCERTAINTY} dates)',
        fontsize=10, fontweight='bold',
    )
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    plt.savefig(OUT_UNCERTAINTY, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f'Saved: {OUT_UNCERTAINTY}')


# ── Analysis 2: Bootstrap Sharpe CIs ─────────────────────────────────────────

def _run_bootstrap_sharpe(results: pd.DataFrame) -> pd.DataFrame:
    rng  = np.random.default_rng(RNG_SEED)
    rows = []

    for sym in SYMBOLS:
        pnl = results[
            (results['symbol'] == sym) & (results['experiment'] == 'baseline')
        ]['pnl'].values

        if len(pnl) < 2:
            log.warning(f'  {sym}: only {len(pnl)} baseline rows — skipping')
            continue

        boot = np.array([
            _sharpe(rng.choice(pnl, size=len(pnl), replace=True))
            for _ in range(N_BOOTSTRAP)
        ])

        rows.append({
            'symbol':      sym,
            'mean_sharpe': float(boot.mean()),
            'p5':          float(np.percentile(boot, 5)),
            'p95':         float(np.percentile(boot, 95)),
            'significant': bool(float(np.percentile(boot, 5)) > 0),
        })
        log.info(
            f'  {sym}: mean={rows[-1]["mean_sharpe"]:.3f} '
            f'90%CI=[{rows[-1]["p5"]:.3f}, {rows[-1]["p95"]:.3f}]'
        )

    return pd.DataFrame(rows)


def _plot_bootstrap_sharpe(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    y_pos  = np.arange(len(df))
    xerr   = np.array([
        df['mean_sharpe'].values - df['p5'].values,
        df['p95'].values - df['mean_sharpe'].values,
    ])
    colors = ['#2E7D32' if sig else '#C62828' for sig in df['significant']]

    ax.barh(
        y_pos, df['mean_sharpe'],
        xerr=xerr, color=colors, alpha=0.75,
        edgecolor='white', linewidth=0.8,
        error_kw=dict(ecolor='black', capsize=6, linewidth=1.5),
    )
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['symbol'].tolist(), fontsize=12)
    ax.set_xlabel('Annualised Cross-date Sharpe', fontsize=10)
    ax.set_title(
        f'Bootstrap Sharpe with 90% Confidence Intervals\n'
        f'({N_BOOTSTRAP:,} resamples per symbol, baseline experiment)',
        fontsize=11, fontweight='bold',
    )
    ax.grid(axis='x', alpha=0.3, linewidth=0.6)
    ax.spines[['top', 'right']].set_visible(False)

    x_range = max(abs(df['p5'].min()), abs(df['p95'].max()), 0.5)
    for i, row in df.iterrows():
        sig_tag = ' ✓' if row['significant'] else ''
        ax.text(
            row['p95'] + 0.03 * x_range,
            i,
            f"{row['mean_sharpe']:.2f}  [{row['p5']:.2f}, {row['p95']:.2f}]{sig_tag}",
            va='center', fontsize=8,
        )

    plt.tight_layout()
    plt.savefig(OUT_BOOTSTRAP, dpi=150, bbox_inches='tight')
    plt.close()
    log.info(f'Saved: {OUT_BOOTSTRAP}')


def _print_bootstrap_table(df: pd.DataFrame) -> None:
    print()
    print('═' * 64)
    print('  Bootstrap Sharpe Confidence Intervals  (1000 resamples)')
    print('═' * 64)
    print(f"  {'Symbol':6s}  {'Mean Sharpe':>12}  {'p5':>8}  {'p95':>8}  {'Significant?':>14}")
    print('  ' + '─' * 58)
    for _, row in df.iterrows():
        sig = 'YES (p5 > 0)' if row['significant'] else 'no'
        print(
            f"  {row['symbol']:6s}  {row['mean_sharpe']:>12.3f}  "
            f"{row['p5']:>8.3f}  {row['p95']:>8.3f}  {sig:>14}"
        )
    print()


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(force: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    missing = [str(p) for p in [CALIB_PATH, RESULTS_PATH] if not p.exists()]
    if missing:
        for m in missing:
            log.error(f'{m} not found. Run backtest/run_all.py first.')
        sys.exit(1)

    calib   = json.loads(CALIB_PATH.read_text())
    results = pd.read_parquet(RESULTS_PATH)
    if 'error' in results.columns:
        results = results[results['error'].isna()].copy()

    loader = DataLoader(DATA_DIR)

    # Analysis 1
    log.info(f'Running MC Analysis 1: {N_UNCERTAINTY} parameter-uncertainty simulations on AAPL …')
    mc1 = _run_parameter_uncertainty(calib, loader)
    _plot_parameter_uncertainty(mc1)

    # Analysis 2
    log.info(f'Running MC Analysis 2: {N_BOOTSTRAP:,} bootstrap Sharpe resamples per symbol …')
    mc2 = _run_bootstrap_sharpe(results)
    _plot_bootstrap_sharpe(mc2)
    _print_bootstrap_table(mc2)

    mc2.to_parquet(OUT_BOOTSTRAP_PQ, index=False)
    log.info(f'Saved bootstrap results → {OUT_BOOTSTRAP_PQ}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Run Monte Carlo analysis')
    parser.add_argument('--force', action='store_true',
                        help='Recompute even if cache exists')
    args = parser.parse_args()
    run(force=args.force)
