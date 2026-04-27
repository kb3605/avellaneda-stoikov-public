"""
WRDS TAQ millisecond data pipeline.

Pulls NBBO and consolidated trade data for target stocks across target dates,
applies cleaning rules, and saves as Snappy-compressed parquet files under
data/raw/<SYMBOL>/.

Usage
-----
    python data/pull_taq_data.py

Credentials are read from ~/.pgpass (no interactive prompt when configured).
"""

import datetime
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import wrds

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# ── Target universe ────────────────────────────────────────────────────────────
STOCKS = ['AAPL', 'MSFT', 'JPM', 'AMD', 'PLUG']

DATES = [
    '20230201', '20230202',   # AAPL earnings
    '20230322', '20230323',   # Fed meeting
    '20230301', '20230302',   # calm baseline
    '20230510', '20230511',   # regional banking stress
    '20230613', '20230614',   # CPI release days
]

# ── Constants ─────────────────────────────────────────────────────────────────
MARKET_OPEN    = '09:30:00'
MARKET_CLOSE   = '16:00:00'
MAX_SPREAD_BPS = 50          # drop NBBO rows with spread > 50 bps
TRADING_SECS   = 6.5 * 3600  # 23 400 seconds per session

DATA_DIR = Path(__file__).parent / 'raw'


# ── Datetime helpers ──────────────────────────────────────────────────────────

def _time_to_micros(t: datetime.time) -> int:
    return (t.hour * 3600 + t.minute * 60 + t.second) * 1_000_000 + t.microsecond


def _build_dt_index(df: pd.DataFrame, date_str: str, col: str = 'time_m') -> pd.DatetimeIndex:
    """
    Convert a TIME / timedelta column to a proper DatetimeIndex.

    WRDS returns PostgreSQL TIME columns either as:
      • timedelta64[ns]  (newer psycopg2 / SQLAlchemy combos)
      • datetime.time objects stored as object dtype  (most common)
    Both cases are handled here.
    """
    base = pd.Timestamp(date_str)
    raw  = df[col]

    if pd.api.types.is_timedelta64_dtype(raw):
        return base + raw

    if pd.api.types.is_object_dtype(raw) and len(raw) > 0 and isinstance(raw.iloc[0], datetime.time):
        # Vectorised: datetime.time → microseconds → timedelta
        micros = np.frompyfunc(_time_to_micros, 1, 1)(raw.values).astype('int64')
        return base + pd.to_timedelta(micros, unit='us')

    # Fallback: cast to string and let pandas parse HH:MM:SS.ffffff
    return base + pd.to_timedelta(raw.astype(str))


# ── Query functions ───────────────────────────────────────────────────────────

def _pull_nbbo(db: wrds.Connection, symbol: str, date_str: str) -> pd.DataFrame:
    """
    Query taqm_2023.complete_nbbo_YYYYMMDD, clean, and resample to 1-second bars.

    Cleaning applied
    ----------------
    1. Crossed quotes removed in SQL (best_ofr > best_bid)
    2. Spread outliers > 50 bps dropped
    3. Resample to 1-second last-value bars
    4. Forward-fill gaps
    5. Trim to exact regular-hours window

    Returns DataFrame with DatetimeIndex; columns: best_bid, best_ask, mid.
    """
    table = f'taqm_2023.complete_nbbo_{date_str}'
    sql = f"""
        SELECT time_m,
               best_bid,
               best_ofr AS best_ask
        FROM   {table}
        WHERE  TRIM(sym_root) = '{symbol}'
          AND  time_m BETWEEN '{MARKET_OPEN}'::time AND '{MARKET_CLOSE}'::time
          AND  best_bid  > 0
          AND  best_ofr  > best_bid
        ORDER BY time_m
    """
    df = db.raw_sql(sql)
    if df.empty:
        return df

    df.index = _build_dt_index(df, date_str)
    df = df.drop(columns=['time_m'])

    df['mid'] = (df['best_bid'] + df['best_ask']) / 2.0

    # Safety check: drop any remaining crossed quotes
    df = df[df['best_ask'] > df['best_bid']].copy()

    # Drop spread outliers
    spread_bps = (df['best_ask'] - df['best_bid']) / df['mid'] * 10_000
    df = df[spread_bps <= MAX_SPREAD_BPS]

    # Resample to 1-second bars: last NBBO per second
    df = df[['best_bid', 'best_ask', 'mid']].resample('1s').last()

    # Forward-fill within-session gaps
    df = df.ffill()

    # Trim to exact session window and drop leading NaNs before first real quote
    df = df.between_time(MARKET_OPEN, MARKET_CLOSE)
    df = df.dropna(subset=['best_bid', 'best_ask'])

    return df


def _pull_trades(db: wrds.Connection, symbol: str, date_str: str) -> pd.DataFrame:
    """
    Query taqm_2023.ctm_YYYYMMDD for regular (tr_corr='00') trades.

    No resampling — tick-level data is preserved.

    Returns DataFrame with DatetimeIndex; columns: price, size.
    """
    table = f'taqm_2023.ctm_{date_str}'
    sql = f"""
        SELECT time_m,
               price,
               size
        FROM   {table}
        WHERE  TRIM(sym_root) = '{symbol}'
          AND  time_m BETWEEN '{MARKET_OPEN}'::time AND '{MARKET_CLOSE}'::time
          AND  tr_corr = '00'
          AND  price   > 0
          AND  size    > 0
        ORDER BY time_m
    """
    df = db.raw_sql(sql)
    if df.empty:
        return df

    df.index = _build_dt_index(df, date_str)
    df = df.drop(columns=['time_m'])

    return df[['price', 'size']]


# ── I/O ───────────────────────────────────────────────────────────────────────

def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine='pyarrow', compression='snappy')


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main() -> None:
    log.info('Connecting to WRDS …')
    db = wrds.Connection()

    summary_rows = []

    for symbol in STOCKS:
        for date_str in DATES:
            log.info(f'{symbol}  {date_str}')
            try:
                nbbo   = _pull_nbbo(db, symbol, date_str)
                trades = _pull_trades(db, symbol, date_str)
            except Exception as exc:
                log.warning(f'  SKIP  —  {exc}')
                continue

            if nbbo.empty:
                log.warning(f'  EMPTY NBBO — {symbol} {date_str}')
                continue
            if trades.empty:
                log.warning(f'  EMPTY TRADES — {symbol} {date_str}')
                continue

            _save(nbbo,   DATA_DIR / symbol / f'nbbo_{date_str}.parquet')
            _save(trades, DATA_DIR / symbol / f'trades_{date_str}.parquet')

            spread = ((nbbo['best_ask'] - nbbo['best_bid']) / nbbo['mid'] * 10_000).mean()
            log.info(
                f'  OK  nbbo={len(nbbo):>6,}  trades={len(trades):>7,}'
                f'  spread={spread:.1f}bps'
            )

            summary_rows.append({
                'symbol':         symbol,
                'date':           date_str,
                'nbbo_rows':      len(nbbo),
                'trade_count':    len(trades),
                'avg_spread_bps': round(spread, 2),
                'trades_per_sec': round(len(trades) / TRADING_SECS, 4),
            })

    db.close()

    if not summary_rows:
        log.error('No data was saved — check WRDS credentials and table names.')
        return

    summary = pd.DataFrame(summary_rows)

    print('\n' + '═' * 76)
    print('  TAQ DATA PULL — SUMMARY')
    print('═' * 76)
    print(
        summary.to_string(
            index=False,
            formatters={
                'avg_spread_bps': '{:.2f}'.format,
                'trades_per_sec': '{:.4f}'.format,
            },
        )
    )
    print('═' * 76 + '\n')


if __name__ == '__main__':
    main()
