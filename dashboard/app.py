"""
Streamlit multi-page dashboard for Avellaneda-Stoikov backtest results.

Usage
-----
    streamlit run dashboard/app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_PATH      = Path('results/all_results.parquet')
CALIB_PATH        = Path('results/calibration.json')
IMG_CALIB         = Path('results/calibration_comparison.png')
IMG_LATENCY       = Path('results/latency_degradation.png')
IMG_BOXPLOT       = Path('results/daily_pnl_boxplot.png')
SENS_PARQUET       = Path('results/sensitivity_results.parquet')
IMG_SENS_COMPARISON = Path('results/sensitivity_comparison.png')
IMG_MC_COMPARISON  = Path('results/mc_uncertainty_comparison.png')
IMG_MC_BOOTSTRAP   = Path('results/mc_bootstrap_sharpe.png')
MC_BOOTSTRAP_PQ    = Path('results/mc_bootstrap_results.parquet')

SYMBOLS   = ['AAPL', 'MSFT', 'AMD', 'PLUG']
EXP_ORDER = [
    'baseline', 'costs', 'latency_5s', 'latency_30s',
    'rolling_vol', 'all_extensions',
]

# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data
def load_results() -> pd.DataFrame:
    df = pd.read_parquet(RESULTS_PATH)
    if 'error' in df.columns:
        df = df[df['error'].isna()].copy()
    return df


@st.cache_data
def load_calib() -> dict:
    return json.loads(CALIB_PATH.read_text())


@st.cache_data
def load_sensitivity() -> pd.DataFrame:
    return pd.read_parquet(SENS_PARQUET)


@st.cache_data
def load_bootstrap() -> pd.DataFrame:
    return pd.read_parquet(MC_BOOTSTRAP_PQ)


# ── Helpers ───────────────────────────────────────────────────────────────────

def cross_date_sharpe(series: pd.Series) -> float:
    mu = series.mean()
    sd = series.std(ddof=1)
    return float(mu / sd * np.sqrt(252)) if sd > 1e-12 else 0.0


def sharpe_pivot(results: pd.DataFrame) -> pd.DataFrame:
    """Experiments × Symbols Sharpe matrix."""
    return (
        results
        .groupby(['symbol', 'experiment'])['pnl']
        .apply(cross_date_sharpe)
        .unstack('experiment')
        .reindex(columns=EXP_ORDER)
        .reindex(SYMBOLS)
        .T   # rows = experiments, cols = symbols
    )


# ── App layout ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title='AS Market Making Dashboard',
    layout='wide',
    initial_sidebar_state='expanded',
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title('AS Market Making')
    st.caption('Avellaneda-Stoikov backtest results')
    st.divider()

    page = st.radio(
        'Page',
        ['Overview', 'Calibration', 'Symbol Deep Dive',
         'Sensitivity Analysis', 'Monte Carlo'],
    )
    st.divider()

    symbol     = st.selectbox('Symbol',     SYMBOLS)
    experiment = st.selectbox('Experiment', EXP_ORDER)

# ── Guard: check required files exist ────────────────────────────────────────
missing = [str(p) for p in [RESULTS_PATH, CALIB_PATH] if not p.exists()]
if missing:
    st.error(
        'Required data files are missing. '
        'Run `python backtest/run_all.py` first.\n\n'
        'Missing:\n' + '\n'.join(f'- `{m}`' for m in missing)
    )
    st.stop()

results = load_results()
calib   = load_calib()


# ════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ════════════════════════════════════════════════════════════════════════════
if page == 'Overview':
    st.title('Strategy Overview')

    # ── Metric cards ─────────────────────────────────────────────────────────
    filtered = results[
        (results['symbol'] == symbol) &
        (results['experiment'] == experiment)
    ]

    avg_pnl   = filtered['pnl'].mean()
    sharpe_v  = cross_date_sharpe(filtered['pnl'])
    avg_dd    = filtered['max_drawdown'].mean()
    avg_fills = filtered['fills'].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Avg Daily PnL',     f'${avg_pnl:,.2f}')
    c2.metric('Cross-date Sharpe', f'{sharpe_v:.3f}')
    c3.metric('Avg Max Drawdown',  f'${avg_dd:,.2f}')
    c4.metric('Avg Fills / Day',   f'{avg_fills:.0f}')

    st.caption(
        f'Averaged across {len(filtered)} trading days — '
        f'symbol: **{symbol}**, experiment: **{experiment}**'
    )
    st.divider()

    # ── Robustness heatmap ────────────────────────────────────────────────────
    st.subheader('Robustness Heatmap — Cross-date Sharpe by Symbol × Experiment')

    pivot = sharpe_pivot(results)
    mat   = pivot.values.astype(float)
    row_labels = [e.replace('_', ' ') for e in EXP_ORDER]
    col_labels = list(pivot.columns)

    vabs = float(max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 0.5))
    text_grid = [
        [f'{v:.2f}' if np.isfinite(v) else '' for v in row]
        for row in mat
    ]

    fig_heat = go.Figure(go.Heatmap(
        z=mat,
        x=col_labels,
        y=row_labels,
        colorscale='RdYlGn',
        zmid=0,
        zmin=-vabs,
        zmax=vabs,
        text=text_grid,
        texttemplate='<b>%{text}</b>',
        textfont=dict(size=13),
        colorbar=dict(title='Sharpe', thickness=14),
    ))
    fig_heat.update_layout(
        height=340,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor='white',
        xaxis=dict(side='bottom'),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    st.divider()

    # ── Static PNGs ───────────────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader('Sharpe Degradation Under 30s Latency')
        if IMG_LATENCY.exists():
            st.image(str(IMG_LATENCY), use_container_width=True)
        else:
            st.info('Run `python backtest/visualize.py` to generate this image.')

    with col_r:
        st.subheader('Daily PnL Distribution (Baseline)')
        if IMG_BOXPLOT.exists():
            st.image(str(IMG_BOXPLOT), use_container_width=True)
        else:
            st.info('Run `python backtest/visualize.py` to generate this image.')


# ════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Calibration
# ════════════════════════════════════════════════════════════════════════════
elif page == 'Calibration':
    st.title('Fill-Rate Calibration')

    if IMG_CALIB.exists():
        st.image(str(IMG_CALIB), use_container_width=True)
    else:
        st.info('Run `python backtest/visualize.py` to generate the calibration chart.')

    st.divider()
    st.subheader('Calibrated Parameters by Symbol')

    rows = []
    for sym in SYMBOLS:
        if sym not in calib:
            continue
        p = calib[sym]
        rows.append({
            'Symbol':           sym,
            'k  (1/dollar)':    p['k'],
            'A  (fills/sec)':   p['A'],
            'Spread (bps)':     p['avg_spread_bps'],
            'Trades/sec':       p['trades_per_sec'],
            '50% Fill Dist ($)': p['implied_50pct_fill_dist'],
        })

    df_calib = pd.DataFrame(rows).set_index('Symbol')
    st.dataframe(
        df_calib.style.format({
            'k  (1/dollar)':     '{:.2f}',
            'A  (fills/sec)':    '{:.4f}',
            'Spread (bps)':      '{:.2f}',
            'Trades/sec':        '{:.3f}',
            '50% Fill Dist ($)': '{:.5f}',
        }),
        use_container_width=True,
        height=220,
    )


# ════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Symbol Deep Dive
# ════════════════════════════════════════════════════════════════════════════
elif page == 'Symbol Deep Dive':
    st.title(f'Symbol Deep Dive — {symbol}')

    sym_data = results[results['symbol'] == symbol].copy()

    # ── Key insight callout ───────────────────────────────────────────────────
    exp_sharpes = sym_data.groupby('experiment')['pnl'].apply(cross_date_sharpe)
    best_exp    = exp_sharpes.idxmax()
    best_sh     = exp_sharpes.max()
    base_sh     = exp_sharpes.get('baseline', float('nan'))
    sh_30       = exp_sharpes.get('latency_30s', float('nan'))

    st.success(
        f'**Best experiment:** `{best_exp}`  |  Sharpe **{best_sh:.3f}**  '
        f'— Baseline: {base_sh:.3f}  |  Latency 30s: {sh_30:.3f}'
    )

    # ── Mean daily PnL — horizontal bars ─────────────────────────────────────
    st.subheader('Mean Daily PnL by Experiment')

    mean_pnl = sym_data.groupby('experiment')['pnl'].mean().reindex(EXP_ORDER)
    bar_colors = ['#2E7D32' if v >= 0 else '#C62828' for v in mean_pnl.values]

    fig_pnl = go.Figure(go.Bar(
        x=mean_pnl.values,
        y=[e.replace('_', ' ') for e in mean_pnl.index],
        orientation='h',
        marker_color=bar_colors,
        text=[f'${v:,.2f}' for v in mean_pnl.values],
        textposition='outside',
        textfont=dict(size=11),
    ))
    fig_pnl.add_vline(x=0, line_width=1, line_color='black')
    fig_pnl.update_layout(
        xaxis_title='Mean Daily PnL ($)',
        height=320,
        margin=dict(l=0, r=100, t=10, b=0),
        plot_bgcolor='white',
    )
    fig_pnl.update_xaxes(showgrid=True, gridcolor='#eeeeee', zeroline=False)
    st.plotly_chart(fig_pnl, use_container_width=True)

    # ── Fills and inv_var side-by-side ────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader('Avg Fills / Day')
        mean_fills = sym_data.groupby('experiment')['fills'].mean().reindex(EXP_ORDER)
        fig_fills = go.Figure(go.Bar(
            x=[e.replace('_', ' ') for e in mean_fills.index],
            y=mean_fills.values,
            marker_color='#1565C0',
            text=[f'{v:.0f}' for v in mean_fills.values],
            textposition='outside',
            textfont=dict(size=10),
        ))
        fig_fills.update_layout(
            yaxis_title='Avg Fills/Day',
            height=320,
            margin=dict(l=0, r=0, t=10, b=60),
            plot_bgcolor='white',
        )
        fig_fills.update_yaxes(showgrid=True, gridcolor='#eeeeee')
        fig_fills.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_fills, use_container_width=True)

    with col_right:
        st.subheader('Inventory Variance')
        mean_inv = sym_data.groupby('experiment')['inv_var'].mean().reindex(EXP_ORDER)
        fig_inv = go.Figure(go.Bar(
            x=[e.replace('_', ' ') for e in mean_inv.index],
            y=mean_inv.values,
            marker_color='#E65100',
            text=[f'{v:.3f}' for v in mean_inv.values],
            textposition='outside',
            textfont=dict(size=10),
        ))
        fig_inv.update_layout(
            yaxis_title='Avg Inventory Variance',
            height=320,
            margin=dict(l=0, r=0, t=10, b=60),
            plot_bgcolor='white',
        )
        fig_inv.update_yaxes(showgrid=True, gridcolor='#eeeeee')
        fig_inv.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_inv, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Sensitivity Analysis
# ════════════════════════════════════════════════════════════════════════════
elif page == 'Sensitivity Analysis':
    st.title('One-at-a-Time Sensitivity Analysis')

    if not SENS_PARQUET.exists():
        st.warning(
            'Sensitivity results not found.\n\n'
            'Run: `python backtest/run_all.py --sensitivity`'
        )
        st.stop()

    sens_df = load_sensitivity()

    # ── Comparison plot (all 4 symbols) ──────────────────────────────────────
    st.subheader('Cross-Symbol Comparison')
    st.caption(
        'How does each liquidity tier (AAPL → PLUG) respond to parameter changes?  '
        'Vertical dashed line = baseline value.'
    )
    if IMG_SENS_COMPARISON.exists():
        st.image(str(IMG_SENS_COMPARISON), use_container_width=True)
    else:
        st.info('Rerun `--sensitivity` to regenerate comparison plot.')

    st.divider()

    # ── Individual symbol view ────────────────────────────────────────────────
    st.subheader(f'Individual Symbol View — {symbol}')
    sym_img = Path(f'results/sensitivity_{symbol}.png')
    if sym_img.exists():
        st.image(str(sym_img), use_container_width=True)
    else:
        st.info(f'No image for {symbol} yet. Run `--sensitivity` to generate.')

    st.divider()

    # ── Interactive per-parameter charts (selected symbol) ───────────────────
    st.subheader(f'Parameter Details — {symbol}')
    st.caption('Each parameter varied independently; others held at baseline.')

    _PARAM_LABELS_P4 = {
        'gamma':             'Risk-Aversion γ',
        'spread_multiplier': 'Spread Multiplier',
        'q_max':             'Inventory Limit q_max',
        'latency_seconds':   'Latency (seconds)',
    }
    _BASELINE_P4 = dict(gamma=5.0, spread_multiplier=13, q_max=10, latency_seconds=0)

    sym_sens = sens_df[sens_df['symbol'] == symbol] if 'symbol' in sens_df.columns else sens_df
    params_avail = [p for p in _PARAM_LABELS_P4 if p in sym_sens['parameter'].values]

    param_tabs = st.tabs([_PARAM_LABELS_P4[p] for p in params_avail])
    for tab, param in zip(param_tabs, params_avail):
        with tab:
            sub      = sym_sens[sym_sens['parameter'] == param].sort_values('value').copy()
            best_idx = sub['sharpe'].idxmax()
            best_val = sub.loc[best_idx, 'value']
            base_val = _BASELINE_P4.get(param)

            col_a, col_b = st.columns([2, 1])
            with col_a:
                fig_s = go.Figure()
                fig_s.add_trace(go.Scatter(
                    x=sub['value'], y=sub['sharpe'],
                    mode='lines+markers', name='Sharpe',
                    line=dict(color='#1565C0', width=2), marker=dict(size=7),
                ))
                fig_s.add_trace(go.Scatter(
                    x=sub['value'], y=sub['mean_pnl'],
                    mode='lines+markers', name='Mean PnL ($)',
                    line=dict(color='#2E7D32', width=2, dash='dash'),
                    marker=dict(size=7, symbol='square'),
                    yaxis='y2',
                ))
                if base_val is not None:
                    fig_s.add_vline(x=base_val, line_dash='dash',
                                    line_color='#E53935', opacity=0.7,
                                    annotation_text=f'Baseline={base_val}',
                                    annotation_position='top right')
                fig_s.update_layout(
                    xaxis_title=_PARAM_LABELS_P4.get(param, param),
                    yaxis=dict(title='Cross-date Sharpe', color='#1565C0'),
                    yaxis2=dict(title='Mean Daily PnL ($)', color='#2E7D32',
                                overlaying='y', side='right'),
                    height=320, margin=dict(l=0, r=60, t=20, b=0),
                    legend=dict(x=0.01, y=0.99),
                    plot_bgcolor='white',
                )
                fig_s.update_xaxes(showgrid=True, gridcolor='#eee')
                fig_s.update_yaxes(showgrid=True, gridcolor='#eee')
                st.plotly_chart(fig_s, use_container_width=True)

            with col_b:
                st.metric('Best value', f'{best_val}', help='Value with highest Sharpe')
                st.metric('Best Sharpe', f"{sub.loc[best_idx, 'sharpe']:.3f}")
                st.metric('Best Mean PnL', f"${sub.loc[best_idx, 'mean_pnl']:,.2f}")
                if base_val is not None:
                    base_row = sub[sub['value'] == base_val]
                    if not base_row.empty:
                        st.metric('Baseline Sharpe',
                                  f"{base_row.iloc[0]['sharpe']:.3f}")

            st.dataframe(
                sub[['value', 'sharpe', 'mean_pnl', 'mean_fills', 'mean_inv_var']]
                .rename(columns={
                    'value':        _PARAM_LABELS_P4.get(param, param),
                    'sharpe':       'Sharpe',
                    'mean_pnl':     'Mean PnL ($)',
                    'mean_fills':   'Avg Fills',
                    'mean_inv_var': 'Avg Inv Var',
                })
                .style.format({
                    'Sharpe': '{:.3f}', 'Mean PnL ($)': '${:,.2f}',
                    'Avg Fills': '{:.0f}', 'Avg Inv Var': '{:.4f}',
                })
                .highlight_max(subset=['Sharpe'], color='#c8e6c9'),
                use_container_width=True, hide_index=True,
            )


# ════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Monte Carlo
# ════════════════════════════════════════════════════════════════════════════
elif page == 'Monte Carlo':
    st.title('Monte Carlo Analysis')

    if not MC_BOOTSTRAP_PQ.exists():
        st.warning(
            'Monte Carlo results not found.\n\n'
            'Run: `python backtest/run_all.py --monte-carlo`'
        )
        st.stop()

    # ── Analysis 1: PnL comparison across symbols ─────────────────────────────
    st.subheader('Analysis 1 — PnL Distribution Comparison  (100 simulations × 4 symbols)')
    st.caption(
        'γ ~ Uniform(0.5, 8),  spread_mult ~ Uniform(9, 18),  '
        'q_max ~ Uniform(7, 15).  All panels share the same x-axis scale.'
    )
    if IMG_MC_COMPARISON.exists():
        st.image(str(IMG_MC_COMPARISON), use_container_width=True)
    else:
        st.info('Rerun `--monte-carlo` to regenerate comparison plot.')

    st.divider()

    # ── Individual symbol scatter ─────────────────────────────────────────────
    st.subheader(f'Parameter Scatter — {symbol}')
    st.caption('γ vs cross-date Sharpe, coloured by spread_multiplier.')
    sym_mc_img = Path(f'results/mc_uncertainty_{symbol}.png')
    if sym_mc_img.exists():
        st.image(str(sym_mc_img), use_container_width=True)
    else:
        st.info(f'No image for {symbol}. Run `--monte-carlo` to generate.')

    st.divider()

    # ── Analysis 2: Bootstrap Sharpe CIs ─────────────────────────────────────
    st.subheader('Analysis 2 — Bootstrap Sharpe Confidence Intervals  (1000 resamples)')
    st.caption(
        "For each symbol's baseline experiment, resample the 10 daily PnL values "
        '1000 times with replacement.  Green = p5 > 0 (statistically positive Sharpe).'
    )
    if IMG_MC_BOOTSTRAP.exists():
        st.image(str(IMG_MC_BOOTSTRAP), use_container_width=True)

    st.divider()
    st.subheader('Bootstrap Summary Table')

    boot_df = load_bootstrap()
    boot_display = boot_df[['symbol', 'mean_sharpe', 'p5', 'p95', 'significant']].copy()
    boot_display['90% CI'] = boot_display.apply(
        lambda r: f"[{r['p5']:.3f}, {r['p95']:.3f}]", axis=1
    )
    boot_display['Significant?'] = boot_display['significant'].map(
        {True: 'YES  (p5 > 0)', False: 'no'}
    )
    st.dataframe(
        boot_display[['symbol', 'mean_sharpe', '90% CI', 'Significant?']]
        .rename(columns={'symbol': 'Symbol', 'mean_sharpe': 'Mean Sharpe'})
        .style.format({'Mean Sharpe': '{:.3f}'})
        .apply(
            lambda col: [
                'background-color: #c8e6c9' if v == 'YES  (p5 > 0)' else ''
                for v in col
            ] if col.name == 'Significant?' else ['' for _ in col],
            axis=0,
        ),
        use_container_width=True, hide_index=True,
    )
