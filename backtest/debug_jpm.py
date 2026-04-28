"""
Diagnostic: run JPM baseline on a single date with verbose step output.

Usage
-----
    python backtest/debug_jpm.py
    python backtest/debug_jpm.py --date 20230202
    python backtest/debug_jpm.py --symbol AAPL --date 20230201

Prints:
  1. Data-quality summary (NaN counts, price-spike stats, sigma)
  2. Every 1000 steps: t, S, inv, bid, ask, cash, mtm_pnl
  3. Final fill / PnL summary
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.market_simulator import DataLoader

CALIB_PATH = Path('results/calibration.json')


# ── helpers ───────────────────────────────────────────────────────────────────

def _check_data_quality(nbbo: pd.DataFrame, symbol: str, date: str) -> None:
    mid = nbbo['mid'].values
    bid = nbbo['best_bid'].values
    ask = nbbo['best_ask'].values
    spread = ask - bid

    diffs = np.diff(mid)

    print(f"\n{'─'*60}")
    print(f"  DATA QUALITY — {symbol} {date}")
    print(f"{'─'*60}")
    print(f"  Rows (1-second bars): {len(nbbo)}")
    print(f"  mid   range: [{mid.min():.4f}, {mid.max():.4f}]   mean={mid.mean():.4f}")
    print(f"  NaN mid: {np.isnan(mid).sum()}   zero mid: {(mid == 0).sum()}")
    print(f"  neg spread: {(spread < 0).sum()}   zero spread: {(spread == 0).sum()}")
    print(f"  median NBBO spread: ${np.nanmedian(spread):.4f}")

    # Price-jump distribution
    abs_diffs = np.abs(diffs[np.isfinite(diffs)])
    med_abs_diff = np.nanmedian(abs_diffs)
    mad = np.nanmedian(np.abs(abs_diffs - med_abs_diff))
    outliers_3mad = (abs_diffs > med_abs_diff + 10 * mad).sum()

    print(f"\n  Price-diff stats (|Δmid| per second):")
    print(f"    median={med_abs_diff:.5f}  MAD={mad:.5f}")
    print(f"    max={abs_diffs.max():.5f}")
    print(f"    diffs > 10 MADs from median: {outliers_3mad}")

    # Sigma estimate — raw vs winsorized
    sigma_raw = float(np.nanstd(diffs))
    keep = np.abs(diffs - np.nanmedian(diffs)) < 10 * mad if mad > 0 else np.ones(len(diffs), bool)
    diffs_clean = diffs[keep & np.isfinite(diffs)]
    sigma_clean = float(np.std(diffs_clean)) if len(diffs_clean) > 10 else 1e-6

    print(f"\n  Sigma (1-sec price-change std):")
    print(f"    raw:        ${sigma_raw:.6f}/sec   (DAILY ≈ ${sigma_raw * np.sqrt(len(diffs)):.2f})")
    print(f"    winsorized: ${sigma_clean:.6f}/sec  (DAILY ≈ ${sigma_clean * np.sqrt(len(diffs)):.2f})")
    print(f"    ratio raw/clean: {sigma_raw / sigma_clean:.1f}×")


def _run_verbose(nbbo: pd.DataFrame, symbol_params: dict,
                 gamma: float = 5.0, q_max: int = 10,
                 print_every: int = 1000) -> dict:
    """Stripped-down run_backtest with verbose step output and asserts."""
    mid = nbbo['mid'].values
    N   = len(mid)

    # ── Winsorized sigma ──────────────────────────────────────────────────────
    diffs = np.diff(mid)
    med = np.nanmedian(diffs)
    mad = np.nanmedian(np.abs(diffs - med))
    keep = np.abs(diffs - med) < 10 * mad if mad > 0 else np.ones(len(diffs), bool)
    diffs_clean = diffs[keep & np.isfinite(diffs)]
    sigma = float(np.std(diffs_clean)) if len(diffs_clean) > 10 else 1e-6 or 1e-6

    # Raw sigma for comparison
    sigma_raw = float(np.nanstd(diffs)) or 1e-6
    gamma_sig2_raw   = gamma * sigma_raw ** 2
    gamma_sig2_clean = gamma * sigma ** 2
    tau = np.linspace(1.0, 1.0 / N, N)

    k = float(symbol_params['k'])
    A = float(symbol_params['A'])

    half_spread_sym = symbol_params.get('optimal_half_width', 0.0)
    if half_spread_sym > 0:
        half_spread = float(half_spread_sym)
    else:
        ns = nbbo['best_ask'].values - nbbo['best_bid'].values
        half_spread = 13 * float(np.median(ns)) / 2.0

    p_base = A * np.exp(-k * half_spread)
    bid_q0 = mid - half_spread
    ask_q0 = mid + half_spread

    rng      = np.random.default_rng(42)
    rand_bid = rng.random(N)
    rand_ask = rng.random(N)

    print(f"\n  half_spread=${half_spread:.4f}   p_base={p_base:.5f}/sec  "
          f"(~{p_base * 23400:.0f} fills/day per side)")
    print(f"  sigma_raw=${sigma_raw:.6f}  sigma_clean=${sigma:.6f}")
    print(f"  γσ²_clean={gamma_sig2_clean:.6f}  "
          f"max_inv_adj(q=10,τ=1)=${10 * gamma_sig2_clean:.4f}")
    print(f"\n  {'t':>6} {'S':>10} {'q':>5} {'bid_t':>10} {'ask_t':>10} "
          f"{'cash':>14} {'mtm_pnl':>14}")
    print(f"  {'─'*75}")

    q         = 0
    cash      = 0.0
    bid_fills = ask_fills = 0
    pnl_series = np.zeros(N + 1)
    max_abs_q  = 0

    for t in range(N):
        S = mid[t]

        # Skip bad bars silently
        if not np.isfinite(S) or S <= 0:
            pnl_series[t + 1] = pnl_series[t]
            continue

        inv_adj_prob  = q * gamma_sig2_clean * tau[t]
        inv_adj_price = np.clip(inv_adj_prob, -half_spread, half_spread)

        exp_arg = np.clip(k * inv_adj_prob, -50.0, 50.0)
        p_bid_t = min(p_base * np.exp(-exp_arg), 1.0)
        p_ask_t = min(p_base * np.exp(+exp_arg), 1.0)

        bid_t = bid_q0[t] - inv_adj_price
        ask_t = ask_q0[t] - inv_adj_price

        # Sanity asserts
        assert np.isfinite(bid_t), f"NaN/inf bid_t at t={t}: mid={S} inv_adj={inv_adj_price}"
        assert np.isfinite(ask_t), f"NaN/inf ask_t at t={t}: mid={S} inv_adj={inv_adj_price}"
        assert bid_t > 0,          f"Non-positive bid_t={bid_t:.4f} at t={t}"
        assert ask_t > 0,          f"Non-positive ask_t={ask_t:.4f} at t={t}"

        if rand_bid[t] < p_bid_t and q < q_max:
            cash -= bid_t
            q    += 1
            bid_fills += 1

        if rand_ask[t] < p_ask_t and q > -q_max:
            cash += ask_t
            q    -= 1
            ask_fills += 1

        assert abs(q) <= q_max, f"Inventory breach! q={q} q_max={q_max} at t={t}"
        max_abs_q = max(max_abs_q, abs(q))
        pnl_series[t + 1] = cash + q * S

        if t % print_every == 0:
            print(f"  {t:>6} {S:>10.4f} {q:>5} {bid_t:>10.4f} {ask_t:>10.4f} "
                  f"{cash:>14.2f} {pnl_series[t+1]:>14.2f}")

    final_pnl = cash + q * mid[-1]
    print(f"\n  {'─'*75}")
    print(f"  SUMMARY: fills bid={bid_fills} ask={ask_fills}  "
          f"max_|q|={max_abs_q}  final_pnl=${final_pnl:.2f}")
    return {'pnl': final_pnl, 'bid_fills': bid_fills, 'ask_fills': ask_fills}


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='JPM')
    parser.add_argument('--date',   default='20230201')
    args = parser.parse_args()

    import json
    if not CALIB_PATH.exists():
        print(f"ERROR: {CALIB_PATH} not found — run backtest/calibration.py first.")
        sys.exit(1)

    calib = json.loads(CALIB_PATH.read_text())
    if args.symbol not in calib:
        print(f"ERROR: {args.symbol} not in calibration.json. Available: {list(calib)}")
        sys.exit(1)

    loader = DataLoader('data/raw')
    nbbo   = loader.load_nbbo(args.symbol, args.date)

    _check_data_quality(nbbo, args.symbol, args.date)
    _run_verbose(nbbo, calib[args.symbol])


if __name__ == '__main__':
    main()
