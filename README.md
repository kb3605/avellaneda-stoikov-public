# Avellaneda-Stoikov Market Making — Multi-Stock Implementation

## Project Overview

Empirical implementation of the Avellaneda-Stoikov (2008) high-frequency market making framework on WRDS TAQ millisecond data. The model computes a reservation price adjusted for inventory risk and places symmetric limit orders whose spread width is calibrated to the market's fill-rate decay parameter k. This repository covers the full pipeline: data pull, parameter calibration, vectorised backtesting, sensitivity analysis, Monte Carlo simulation, and an interactive Streamlit dashboard.

**Universe:** AAPL, MSFT, AMD, PLUG  
**Dates:** 10 trading days in 2023 spanning calm, earnings, and Fed-meeting regimes  
**Experiments:** 6 configurations (baseline, transaction costs, latency 5s/30s, rolling vol, all extensions)

---

## Repository Structure

```
avellaneda-stoikov/
│
├── data/
│   ├── pull_taq_data.py        # WRDS TAQ data pull (NBBO + trades, 50 stock-days)
│   ├── market_simulator.py     # DataLoader class: load_nbbo(), load_trades()
│   └── raw/                    # Parquet files written by pull_taq_data.py
│       └── {SYMBOL}/
│           ├── nbbo_{DATE}.parquet
│           └── trades_{DATE}.parquet
│
├── backtest/
│   ├── calibration.py          # Fit A·exp(−k·δ) fill-rate model from TAQ trades
│   ├── backtest_engine.py      # Vectorised A-S simulation loop (run_backtest)
│   ├── run_all.py              # Parallel 240-backtest orchestrator + CLI flags
│   ├── summarize.py            # Print calibration and Sharpe summary tables
│   ├── visualize.py            # Generate 4 publication-quality PNGs
│   ├── sensitivity.py          # One-at-a-time parameter sweep on AAPL
│   └── monte_carlo.py          # Parameter uncertainty + bootstrap Sharpe CIs
│
├── dashboard/
│   └── app.py                  # Streamlit 5-page interactive dashboard
│
├── strategy/
│   └── as_strategy.py          # Synthetic A-S strategy (used by early prototype)
│
├── execution/
│   └── execution_simulator.py  # Synthetic execution simulator (prototype)
│
├── extensions/
│   └── extensions.py           # Prototype extension experiments
│
├── results/                    # All outputs land here (gitignored except .gitkeep)
│   ├── calibration.json
│   ├── all_results.parquet
│   ├── sensitivity_results.parquet
│   ├── mc_bootstrap_results.parquet
│   └── *.png
│
├── config.py                   # Global constants (prototype)
├── main.py                     # Prototype synthetic entry point
├── requirements.txt
└── README.md
```

---

## Requirements

Python 3.9 or later.

```
wrds
pandas
numpy
scipy
matplotlib
joblib
streamlit
plotly
pyarrow
fastparquet
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Setup

```bash
git clone https://github.com/kb3605/avellaneda-stoikov.git
cd avellaneda-stoikov

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Configure WRDS credentials (required for Step 1 only):

```bash
# Create ~/.pgpass with your WRDS PostgreSQL credentials:
# wrds-pgdata.wharton.upenn.edu:9737:wrds:<username>:<password>
chmod 600 ~/.pgpass
```

---

## Step-by-Step: Running Everything From Scratch

### STEP 1 — Pull TAQ data from WRDS *(requires WRDS account)*

```bash
python data/pull_taq_data.py
```

- **Runtime:** ~90 minutes  
- **Output:** `data/raw/{SYMBOL}/nbbo_{DATE}.parquet` and `trades_{DATE}.parquet`  
- Pulls NBBO quotes and consolidated trades for AAPL, MSFT, AMD, PLUG across 10 dates

---

### STEP 2 — Run calibration + all backtests

```bash
python backtest/run_all.py --force
```

- **Runtime:** ~30 seconds  
- **Output:** `results/calibration.json`, `results/all_results.parquet`  
- Fits A·exp(−k·δ) fill-rate model for each symbol, then runs 240 backtests in parallel (4 symbols × 10 dates × 6 experiments)

---

### STEP 3 — Generate summary tables

```bash
python backtest/summarize.py
```

Prints:
- **Table 1:** Calibrated A, k, spread, trades/sec per symbol  
- **Table 2:** Cross-date Sharpe by symbol × experiment; latency degradation

---

### STEP 4 — Generate visualisations

```bash
python backtest/visualize.py
```

- **Output:** 4 PNGs in `results/`
  - `calibration_comparison.png` — bar charts of k, A, avg spread by symbol
  - `sharpe_heatmap.png` — experiment × symbol Sharpe heatmap
  - `latency_degradation.png` — Sharpe drop % from baseline → latency_30s
  - `daily_pnl_boxplot.png` — PnL distribution per symbol (baseline)

---

### STEP 5 — Run sensitivity analysis

```bash
python backtest/run_all.py --sensitivity
```

- **Runtime:** ~5 minutes  
- **Output:** `results/sensitivity_results.parquet`, `results/sensitivity_analysis.png`  
- One-at-a-time sweep: gamma [0.01–10], spread_multiplier [5–22], q_max [3–20], latency [0–60s]

---

### STEP 6 — Run Monte Carlo simulations

```bash
python backtest/run_all.py --monte-carlo
```

- **Runtime:** ~10 minutes  
- **Output:**
  - `results/mc_parameter_uncertainty.png` — 100-sim parameter uncertainty on AAPL
  - `results/mc_bootstrap_sharpe.png` — 1000-bootstrap Sharpe CIs per symbol
  - `results/mc_bootstrap_results.parquet` — bootstrap table for dashboard

---

### STEP 7 — Launch dashboard

```bash
streamlit run dashboard/app.py
```

Opens at: [http://localhost:8501](http://localhost:8501)

---

## Run Everything at Once

```bash
python backtest/run_all.py --force --all
streamlit run dashboard/app.py
```

`--all` is equivalent to `--sensitivity --monte-carlo` and runs after the main backtests complete.

---

## Dashboard Pages

| Page | Description |
|------|-------------|
| **Overview** | 4 metric cards (PnL/Sharpe/MaxDD/Fills) filtered by symbol+experiment, dynamic Sharpe heatmap, latency degradation and PnL boxplot |
| **Calibration** | Fill-rate calibration chart + styled parameter table (k, A, spread, trades/sec) |
| **Symbol Deep Dive** | Per-symbol mean PnL, fills, and inventory variance by experiment; best-experiment callout |
| **Sensitivity Analysis** | OAT sensitivity image + interactive per-parameter charts with best-value highlights |
| **Monte Carlo** | Parameter uncertainty scatter + PnL histogram; bootstrap Sharpe CIs with significance flags |

---

## Key Findings

1. **Latency is the dominant friction:** 30s quote staleness flips every symbol from positive to negative Sharpe (125–144% Sharpe degradation). The mechanism is adverse selection — stale bids/asks drift close to the current mid, generating fills at disadvantageous prices.

2. **Rolling volatility strictly dominates static sigma:** The `rolling_vol` experiment outperforms `baseline` on all four symbols. The 30-minute rolling σ adapts to intraday volatility regimes; static σ over-hedges in the morning and under-hedges into the close.

3. **Transaction costs (0.5 bps) are easily absorbed:** The `costs` experiment shows negligible Sharpe degradation versus baseline. Spread capture consistently exceeds the commission.

4. **Fill-rate decay k varies 3–5× across liquidity tiers:** AAPL k ≈ 73 vs PLUG k ≈ 231. A high k means fill probability collapses rapidly with distance, requiring tighter quotes and smaller spreads for illiquid names — consistent with the thinner limit order book observed in micro-cap stocks.

---

## Data Sources

- **Provider:** WRDS (Wharton Research Data Services)  
- **Dataset:** TAQ millisecond data — `taqm_2023.complete_nbbo_YYYYMMDD` (NBBO quotes) and `taqm_2023.ctm_YYYYMMDD` (consolidated trades)  
- **Symbols:** AAPL, MSFT, AMD, PLUG — spanning large-cap tech, mid-cap semiconductor, and micro-cap clean energy  
- **Dates:** 10 trading days in Feb, Mar, May, and Jun 2023

---

## References

Avellaneda, M. & Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance*, 8(3), 217–224.
