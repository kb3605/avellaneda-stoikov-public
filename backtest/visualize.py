"""
Generate 4 publication-quality plots from cached backtest results.

Usage
-----
    python backtest/visualize.py

Outputs (all saved to results/)
--------------------------------
    calibration_comparison.png  — bar charts of k, A, avg_spread_bps
    sharpe_heatmap.png          — experiment × symbol Sharpe heatmap
    latency_degradation.png     — Sharpe drop % from baseline → latency_30s
    daily_pnl_boxplot.png       — PnL distribution per symbol (baseline)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, str(Path(__file__).parent.parent))

CALIB_PATH   = Path('results/calibration.json')
RESULTS_PATH = Path('results/all_results.parquet')
OUT_DIR      = Path('results')

SYMBOLS  = ['AAPL', 'MSFT', 'AMD', 'PLUG']
EXP_ORDER = [
    'baseline', 'costs', 'latency_5s', 'latency_30s',
    'rolling_vol', 'all_extensions',
]

_PALETTE = ['#1565C0', '#2E7D32', '#E65100', '#880E4F']   # blue/green/orange/pink


def _check(path: Path) -> None:
    if not path.exists():
        print(f'ERROR: {path} not found. Run backtest/run_all.py first.')
        sys.exit(1)


def _sharpe(pnl_series: pd.Series) -> float:
    mu = pnl_series.mean()
    sd = pnl_series.std(ddof=1)
    return float(mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


# ── Plot 1: Calibration comparison ────────────────────────────────────────────

def plot_calibration(calib: dict) -> None:
    syms   = [s for s in SYMBOLS if s in calib]
    colors = _PALETTE[: len(syms)]
    x      = np.arange(len(syms))
    w      = 0.55

    metrics = [
        ('k',              'Fill-Rate Decay  k',        'k  (1 / dollar)'),
        ('A',              'Arrival Rate  A',            'A  (fills / sec at δ=0)'),
        ('avg_spread_bps', 'Avg NBBO Spread',            'Spread  (bps)'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle('Fill Rate Calibration by Liquidity Tier',
                 fontsize=13, fontweight='bold', y=1.01)

    for ax, (key, title, ylabel) in zip(axes, metrics):
        vals = [calib[s][key] for s in syms]
        bars = ax.bar(x, vals, width=w, color=colors, edgecolor='white', linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(syms, fontsize=11)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis='y', alpha=0.3, linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.02,
                f'{val:.3g}',
                ha='center', va='bottom', fontsize=9,
            )

    plt.tight_layout()
    out = OUT_DIR / 'calibration_comparison.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


# ── Plot 2: Sharpe heatmap ─────────────────────────────────────────────────────

def plot_sharpe_heatmap(results: pd.DataFrame) -> None:
    if 'error' in results.columns:
        results = results[results['error'].isna()].copy()

    pivot = (
        results
        .groupby(['symbol', 'experiment'])['pnl']
        .apply(_sharpe)
        .unstack('experiment')
        .reindex(columns=EXP_ORDER)
        .reindex(SYMBOLS)
    )

    # Rows = experiments, Cols = symbols  (transpose the pivot)
    mat = pivot.T.values.astype(float)
    row_labels = [e.replace('_', ' ') for e in EXP_ORDER]
    col_labels = list(pivot.index)

    vabs = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 0.5)
    cmap = plt.cm.RdYlGn

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(mat, cmap=cmap, vmin=-vabs, vmax=vabs, aspect='auto')

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, fontsize=11)
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_title('Cross-date Sharpe by Symbol × Experiment',
                 fontsize=12, fontweight='bold', pad=10)

    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            val = mat[i, j]
            if np.isfinite(val):
                # dark text on light cells, white text on dark cells
                norm_val = (val + vabs) / (2 * vabs)
                rgba = cmap(norm_val)
                lum  = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                txt_color = 'black' if lum > 0.5 else 'white'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=9, color=txt_color, fontweight='bold')

    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04, label='Annualised Sharpe')
    plt.tight_layout()
    out = OUT_DIR / 'sharpe_heatmap.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


# ── Plot 3: Latency degradation ────────────────────────────────────────────────

def plot_latency_degradation(results: pd.DataFrame) -> None:
    if 'error' in results.columns:
        results = results[results['error'].isna()].copy()

    pivot = (
        results
        .groupby(['symbol', 'experiment'])['pnl']
        .apply(_sharpe)
        .unstack('experiment')
        .reindex(SYMBOLS)
    )

    syms  = [s for s in SYMBOLS if s in pivot.index]
    base  = pivot.loc[syms, 'baseline'].values
    lat30 = pivot.loc[syms, 'latency_30s'].values

    # Sharpe degradation in percentage points
    drop_pct = np.where(
        base != 0,
        (base - lat30) / np.abs(base) * 100,
        np.nan,
    )

    x = np.arange(len(syms))
    colors = ['#E53935' if not np.isnan(d) and d >= 0 else '#43A047'
              for d in drop_pct]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, np.where(np.isnan(drop_pct), 0, drop_pct),
                  color=colors, edgecolor='white', linewidth=0.8, width=0.55)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(syms, fontsize=12)
    ax.set_ylabel('Sharpe Degradation  (%)', fontsize=10)
    ax.set_title('Sharpe Degradation Under 30s Latency by Symbol',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linewidth=0.6)
    ax.spines[['top', 'right']].set_visible(False)

    for bar, sym, d in zip(bars, syms, drop_pct):
        if np.isfinite(d):
            va   = 'bottom' if d >= 0 else 'top'
            ypos = bar.get_height() + (2 if d >= 0 else -2)
            ax.text(bar.get_x() + bar.get_width() / 2, ypos,
                    f'{d:+.1f}%', ha='center', va=va, fontsize=10, fontweight='bold')

    plt.tight_layout()
    out = OUT_DIR / 'latency_degradation.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


# ── Plot 4: Daily PnL boxplot ──────────────────────────────────────────────────

def plot_daily_pnl_boxplot(results: pd.DataFrame) -> None:
    if 'error' in results.columns:
        results = results[results['error'].isna()].copy()

    baseline = results[results['experiment'] == 'baseline']
    syms     = [s for s in SYMBOLS if s in baseline['symbol'].values]

    data   = [baseline.loc[baseline['symbol'] == s, 'pnl'].values for s in syms]
    colors = _PALETTE[: len(syms)]

    fig, ax = plt.subplots(figsize=(9, 5))

    bp = ax.boxplot(
        data,
        labels=syms,
        patch_artist=True,
        widths=0.45,
        medianprops=dict(color='black', linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker='o', markersize=4, linestyle='none', alpha=0.6),
    )
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.axhline(0, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.set_ylabel('Daily Mark-to-Market PnL  ($)', fontsize=10)
    ax.set_xlabel('Symbol', fontsize=10)
    ax.set_title('Daily PnL Distribution by Symbol (Baseline)',
                 fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linewidth=0.6)
    ax.spines[['top', 'right']].set_visible(False)

    # Annotate median
    for i, (sym, d) in enumerate(zip(syms, data), start=1):
        median = np.median(d)
        ax.annotate(f'${median:.1f}',
                    xy=(i, median),
                    xytext=(6, 0),
                    textcoords='offset points',
                    ha='left', va='center', fontsize=8, color='black')

    plt.tight_layout()
    out = OUT_DIR / 'daily_pnl_boxplot.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {out}')


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    _check(CALIB_PATH)
    _check(RESULTS_PATH)

    calib   = json.loads(CALIB_PATH.read_text())
    results = pd.read_parquet(RESULTS_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print('Generating plots …')
    plot_calibration(calib)
    plot_sharpe_heatmap(results)
    plot_latency_degradation(results)
    plot_daily_pnl_boxplot(results)
    print('Done.')


if __name__ == '__main__':
    main()
