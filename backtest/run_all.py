"""
Run all backtests (4 symbols × 10 dates × 6 experiments) in parallel
and optionally run sensitivity / Monte Carlo analyses.

Usage
-----
    python backtest/run_all.py               # full run, uses cache if available
    python backtest/run_all.py --force       # recompute everything
    python backtest/run_all.py --sample      # 2 symbols × 3 dates (fast dev test)
    python backtest/run_all.py --sensitivity # run OAT sensitivity analysis on AAPL
    python backtest/run_all.py --monte-carlo # run MC parameter uncertainty + bootstrap
    python backtest/run_all.py --all         # backtests + sensitivity + monte-carlo
    python backtest/run_all.py --force --all
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent.parent))
import backtest.calibration as calibration
from backtest.backtest_engine import run_backtest
from data.market_simulator import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# ── Universe ──────────────────────────────────────────────────────────────────
SYMBOLS = ['AAPL', 'MSFT', 'AMD', 'PLUG']
DATES   = [
    '20230201', '20230202', '20230322', '20230323', '20230301',
    '20230302', '20230510', '20230511', '20230613', '20230614',
]

# ── Experiments ───────────────────────────────────────────────────────────────
EXPERIMENTS = {
    'baseline':       dict(commission_bps=0.0, latency_seconds=0,  vol_regime='static'),
    'costs':          dict(commission_bps=0.5, latency_seconds=0,  vol_regime='static'),
    'latency_5s':     dict(commission_bps=0.0, latency_seconds=5,  vol_regime='static'),
    'latency_30s':    dict(commission_bps=0.0, latency_seconds=30, vol_regime='static'),
    'rolling_vol':    dict(commission_bps=0.0, latency_seconds=0,  vol_regime='rolling'),
    'all_extensions': dict(commission_bps=0.5, latency_seconds=5,  vol_regime='rolling'),
}

RESULTS_PATH = Path('results/all_results.parquet')
DATA_DIR     = 'data/raw'


# ── Per-task worker (runs in a separate joblib process) ───────────────────────

_NAN_METRICS = {
    'pnl': float('nan'), 'sharpe': float('nan'), 'max_drawdown': float('nan'),
    'fills': 0, 'inv_var': float('nan'), 'spread_capture': float('nan'),
    'inventory_cost': float('nan'),
}


def _run_one(symbol: str, date: str, exp_name: str, exp_kwargs: dict,
             calib: dict, data_dir: str) -> dict:
    try:
        loader = DataLoader(data_dir)
        nbbo   = loader.load_nbbo(symbol, date)
        result = run_backtest(nbbo, calib[symbol], **exp_kwargs)
        return {'symbol': symbol, 'date': date, 'experiment': exp_name, **result}
    except Exception as exc:
        tb = traceback.format_exc()
        print(f'\n[FAILED] {symbol} {date} {exp_name}\n{tb}', flush=True)
        return {'symbol': symbol, 'date': date, 'experiment': exp_name,
                'error': str(exc), **_NAN_METRICS}


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(force: bool = False, sample: bool = False) -> pd.DataFrame:
    # ── Calibration (cached) ──────────────────────────────────────────────────
    calib = calibration.run(force=force)

    # ── Skip backtest if cached ───────────────────────────────────────────────
    if not force and RESULTS_PATH.exists():
        log.info(f'Loading cached results from {RESULTS_PATH}')
        return pd.read_parquet(RESULTS_PATH)

    # ── Build task list ───────────────────────────────────────────────────────
    syms  = SYMBOLS[:2]  if sample else SYMBOLS
    dates = DATES[:3]    if sample else DATES

    tasks = [
        (sym, date, exp_name, exp_kwargs)
        for sym         in syms
        for date        in dates
        for exp_name, exp_kwargs in EXPERIMENTS.items()
    ]

    n_tasks = len(tasks)
    log.info(
        f'Running {n_tasks} backtests '
        f'({len(syms)} symbols × {len(dates)} dates × {len(EXPERIMENTS)} experiments)'
        + (' [SAMPLE MODE]' if sample else '')
    )

    # ── Parallel execution ────────────────────────────────────────────────────
    rows = Parallel(n_jobs=-1, verbose=5)(
        delayed(_run_one)(sym, date, exp_name, exp_kwargs, calib, DATA_DIR)
        for sym, date, exp_name, exp_kwargs in tasks
    )

    # ── Save ──────────────────────────────────────────────────────────────────
    df = pd.DataFrame([r for r in rows if r is not None])

    if 'error' in df.columns:
        n_err = df['error'].notna().sum()
        if n_err:
            log.warning(f'{n_err} tasks failed — see "error" column')

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RESULTS_PATH, index=False)
    log.info(f'Saved {len(df)} rows → {RESULTS_PATH}')
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run AS backtest experiments')
    parser.add_argument('--force',       action='store_true',
                        help='Recompute calibration and backtests even if cached')
    parser.add_argument('--sample',      action='store_true',
                        help='Run 2 symbols × 3 dates only (fast dev test)')
    parser.add_argument('--sensitivity', action='store_true',
                        help='Run OAT sensitivity analysis on AAPL after backtests')
    parser.add_argument('--monte-carlo', action='store_true', dest='monte_carlo',
                        help='Run MC parameter uncertainty + bootstrap Sharpe CIs')
    parser.add_argument('--all',         action='store_true',
                        help='Run backtests + sensitivity + monte-carlo')
    args = parser.parse_args()

    run_sensitivity  = args.sensitivity  or args.all
    run_monte_carlo  = args.monte_carlo  or args.all

    df = run(force=args.force, sample=args.sample)
    print(f'\nBacktests done. {len(df)} rows saved to {RESULTS_PATH}')

    if run_sensitivity:
        import backtest.sensitivity as sens
        print('\nRunning sensitivity analysis …')
        sens.run(force=args.force)
        print('Sensitivity analysis done.')

    if run_monte_carlo:
        import backtest.monte_carlo as mc
        print('\nRunning Monte Carlo analysis …')
        mc.run(force=args.force)
        print('Monte Carlo done.')
