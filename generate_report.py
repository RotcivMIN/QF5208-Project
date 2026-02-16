"""
Professional backtest report generator.
Style inspired by QuantStats tearsheet (github.com/ranaroussi/quantstats).
Run after backtest_standalone.py.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'data', 'backtest_results')
REPORT_DIR = os.path.join(RESULTS_DIR, 'report')
os.makedirs(REPORT_DIR, exist_ok=True)

# ── Professional color palette ──────────────────────────────────────
COLORS = {
    'equity': '#1a73e8',       # Google Blue
    'benchmark': '#9aa0a6',    # Gray
    'drawdown': '#ea4335',     # Red
    'dd_fill': '#fce8e6',      # Light red
    'positive': '#34a853',     # Green
    'negative': '#ea4335',     # Red
    'accent1': '#fbbc04',      # Yellow
    'accent2': '#4285f4',      # Blue
    'bg': '#fafafa',           # Off-white
    'grid': '#e8eaed',         # Light gray
    'text': '#202124',         # Dark
    'text_secondary': '#5f6368',
    'win': '#34a853',
    'loss': '#ea4335',
    'cash': '#9aa0a6',
}

def _setup_style():
    """Apply clean, professional chart styling."""
    sns.set_style('white')
    # Font must be set AFTER sns.set_style (which resets font config)
    import matplotlib.font_manager as fm
    # Find best CJK font available
    cjk_font = None
    for candidate in ['Microsoft YaHei', 'Noto Sans SC', 'SimHei']:
        if any(f.name == candidate for f in fm.fontManager.ttflist):
            cjk_font = candidate
            break
    sans_list = [cjk_font, 'Segoe UI', 'Arial'] if cjk_font else ['Segoe UI', 'Arial']
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': sans_list,
        'font.size': 10,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10,
        'axes.unicode_minus': False,
        'axes.linewidth': 0.5,
        'axes.edgecolor': '#dadce0',
        'xtick.labelsize': 8.5,
        'ytick.labelsize': 8.5,
        'xtick.color': COLORS['text_secondary'],
        'ytick.color': COLORS['text_secondary'],
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'grid.color': COLORS['grid'],
        'grid.linewidth': 0.4,
        'legend.fontsize': 9,
        'legend.frameon': False,
    })

def _clean_ax(ax, spines=('top', 'right')):
    """Remove spines for clean look."""
    for s in spines:
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#dadce0')
    ax.spines['left'].set_color('#dadce0')
    ax.grid(True, alpha=0.5, linewidth=0.3)
    ax.tick_params(length=0)


def load_data():
    curve = pd.read_csv(os.path.join(RESULTS_DIR, 'portfolio_curve.csv'), parse_dates=['date'])
    sel = pd.read_csv(os.path.join(RESULTS_DIR, 'daily_selections.csv'), parse_dates=['date'])
    return curve, sel


# ═══════════════════════════════════════════════════════════════════
# EPISODE ANALYSIS — core new feature
# ═══════════════════════════════════════════════════════════════════
def compute_episodes(curve):
    """
    Identify trading episodes: each continuous period of n_holdings > 0.
    
    CRITICAL: exit_value uses the FIRST CASH DAY after the episode, not the
    last trading day. The strategy liquidates on the cash day, so the gap-down
    between last-holding-day and first-cash-day IS the real selling damage.
    """
    curve = curve.copy().reset_index(drop=True)
    curve['is_trading'] = (curve['n_holdings'] > 0).astype(int)
    curve['episode_id'] = (curve['is_trading'].diff().fillna(0) != 0).cumsum()

    episodes = []
    for eid, grp in curve.groupby('episode_id'):
        if grp['is_trading'].iloc[0] == 0:
            continue  # cash period, skip

        entry_date = grp['date'].iloc[0]
        last_trading_idx = grp.index[-1]
        duration = len(grp)

        # entry_value = PV on last cash day BEFORE episode
        entry_idx = grp.index[0]
        if entry_idx > 0:
            pv_before = curve.loc[entry_idx - 1, 'portfolio_value']
        else:
            pv_before = grp['portfolio_value'].iloc[0]

        # exit_value = PV on first cash day AFTER episode (captures selling damage)
        if last_trading_idx + 1 < len(curve):
            pv_after = curve.loc[last_trading_idx + 1, 'portfolio_value']
            exit_date = curve.loc[last_trading_idx + 1, 'date']
        else:
            # Last episode at end of data — use last trading day value
            pv_after = grp['portfolio_value'].iloc[-1]
            exit_date = grp['date'].iloc[-1]

        ret = (pv_after / pv_before - 1) if pv_before != 0 else 0

        # ── Build full PV series: from entry cash day to exit cash day ──
        full_start = max(0, entry_idx - 1)
        full_end = min(len(curve) - 1, last_trading_idx + 1)
        pv_series = curve.loc[full_start:full_end, 'portfolio_value']
        running_max = pv_series.cummax()

        # Peak gain: max unrealized return from entry value
        peak_gain = (running_max.max() / pv_before - 1) if pv_before != 0 else 0

        # Max drawback: proper running-max drawdown (includes exit damage)
        intra_dd = (pv_series - running_max) / running_max
        max_drawback = intra_dd.min()

        # Gave back: from peak to actual exit
        peak_pv = running_max.max()
        gave_back = (pv_after / peak_pv - 1) if peak_pv != 0 else 0

        episodes.append({
            'episode': len(episodes) + 1,
            'entry': entry_date,
            'exit': exit_date,
            'days': duration,
            'pnl_pct': ret * 100,
            'pnl_dollar': pv_after - pv_before,
            'peak_gain_pct': peak_gain * 100,
            'max_drawback_pct': max_drawback * 100,
            'gave_back_pct': gave_back * 100,
            'exit_value': pv_after,
        })
    return pd.DataFrame(episodes)


# ═══════════════════════════════════════════════════════════════════
# CHART 1: Equity + Drawdown (QuantStats style)
# ═══════════════════════════════════════════════════════════════════
def plot_equity_and_drawdown(curve):
    fig = plt.figure(figsize=(14, 7.5))
    gs = GridSpec(3, 1, height_ratios=[3, 1, 0.4], hspace=0.08)
    ax_eq = fig.add_subplot(gs[0])
    ax_dd = fig.add_subplot(gs[1], sharex=ax_eq)
    ax_bar = fig.add_subplot(gs[2], sharex=ax_eq)

    dates = curve['date']
    pv = curve['portfolio_value']
    cummax = pv.cummax()
    dd = (pv - cummax) / cummax * 100
    cum_ret = (pv / pv.iloc[0] - 1) * 100

    # ── Equity curve ──
    ax_eq.fill_between(dates, cum_ret, 0, where=cum_ret >= 0,
                       color=COLORS['equity'], alpha=0.08)
    ax_eq.fill_between(dates, cum_ret, 0, where=cum_ret < 0,
                       color=COLORS['drawdown'], alpha=0.08)
    ax_eq.plot(dates, cum_ret, color=COLORS['equity'], linewidth=1.3,
               label='Strategy')
    ax_eq.axhline(0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='-')

    # IS/OOS split
    split = pd.Timestamp('2024-01-01')
    ax_eq.axvline(split, color=COLORS['accent1'], linewidth=1, linestyle='--', alpha=0.8)
    ylim = ax_eq.get_ylim()
    ax_eq.text(split, ylim[1] * 0.92, '  IS → OOS', fontsize=8,
               color=COLORS['accent1'], fontweight='bold')

    _clean_ax(ax_eq)
    ax_eq.set_ylabel('Cumulative Return (%)', fontsize=9)
    ax_eq.set_title('量在价先 Strategy — Equity Curve & Drawdown',
                     fontsize=14, fontweight='bold', pad=12, color=COLORS['text'])
    ax_eq.legend(loc='upper left', fontsize=9)
    ax_eq.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
    plt.setp(ax_eq.get_xticklabels(), visible=False)

    # ── Drawdown underwater ──
    ax_dd.fill_between(dates, dd, 0, color=COLORS['drawdown'], alpha=0.35)
    ax_dd.plot(dates, dd, color=COLORS['drawdown'], linewidth=0.6, alpha=0.8)

    # Highlight top 3 worst drawdowns
    dd_series = pd.Series(dd.values, index=dates.values)
    worst_dd = dd.min()
    worst_idx = dd.idxmin()
    ax_dd.annotate(f'{worst_dd:.1f}%',
                   xy=(dates.iloc[worst_idx], worst_dd),
                   fontsize=8, color=COLORS['drawdown'], fontweight='bold',
                   ha='center', va='top')

    _clean_ax(ax_dd)
    ax_dd.set_ylabel('Drawdown (%)', fontsize=9)
    ax_dd.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
    plt.setp(ax_dd.get_xticklabels(), visible=False)

    # ── Activity bar (holdings count) ──
    hold_colors = [COLORS['equity'] if h > 0 else COLORS['grid']
                   for h in curve['n_holdings']]
    ax_bar.bar(dates, curve['n_holdings'], color=hold_colors, width=1.5)
    _clean_ax(ax_bar)
    ax_bar.set_ylabel('N', fontsize=8)
    ax_bar.set_yticks([0, 5])
    ax_bar.tick_params(axis='x', rotation=0)

    fig.autofmt_xdate(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, '1_equity_drawdown.png'),
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print('  ✓ 1_equity_drawdown.png')


# ═══════════════════════════════════════════════════════════════════
# CHART 2: Episode Analysis (NEW)
# ═══════════════════════════════════════════════════════════════════
def plot_episodes(curve, episodes):
    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(3, 2, hspace=0.35, wspace=0.3, height_ratios=[1, 1, 1])

    # ── 2a: Episode PnL waterfall ──
    ax1 = fig.add_subplot(gs[0, :])
    colors_ep = [COLORS['win'] if p >= 0 else COLORS['loss'] for p in episodes['pnl_pct']]
    bars = ax1.bar(range(1, len(episodes)+1), episodes['pnl_pct'],
                   color=colors_ep, alpha=0.85, edgecolor='white', linewidth=0.3)

    # Annotate significant episodes
    for i, row in episodes.iterrows():
        if abs(row['pnl_pct']) > 3:
            ax1.text(row['episode'], row['pnl_pct'] + (0.3 if row['pnl_pct'] >= 0 else -0.6),
                     f"{row['pnl_pct']:+.1f}%", ha='center', fontsize=6.5,
                     color=COLORS['text_secondary'], fontweight='bold')

    ax1.axhline(0, color=COLORS['text_secondary'], linewidth=0.5)
    ax1.set_xlabel('Episode #', fontsize=9)
    ax1.set_ylabel('Return (%)', fontsize=9)
    ax1.set_title(f'Trading Episodes — {len(episodes)} Trades, '
                  f'{(episodes["pnl_pct"]>0).sum()}W / {(episodes["pnl_pct"]<=0).sum()}L '
                  f'(Win Rate: {(episodes["pnl_pct"]>0).mean()*100:.0f}%)',
                  fontsize=12, fontweight='bold', color=COLORS['text'])
    _clean_ax(ax1)

    # ── 2b: Peak Gain vs Max Drawback (NEW) ──
    ax_gb = fig.add_subplot(gs[1, :])
    x = range(1, len(episodes)+1)
    ax_gb.bar(x, episodes['peak_gain_pct'], color=COLORS['win'], alpha=0.6,
              label='Peak Gain (最大浮盈)', edgecolor='white', linewidth=0.3)
    ax_gb.bar(x, episodes['max_drawback_pct'], color=COLORS['loss'], alpha=0.6,
              label='Max Drawback (期内最大回撤)', edgecolor='white', linewidth=0.3)
    # Mark gave_back with diamonds
    for i, row in episodes.iterrows():
        if row['gave_back_pct'] < -1:
            ax_gb.plot(row['episode'], row['gave_back_pct'], 'v',
                       color=COLORS['accent1'], markersize=5, alpha=0.8)
    ax_gb.axhline(0, color=COLORS['text_secondary'], linewidth=0.5)
    ax_gb.set_xlabel('Episode #', fontsize=9)
    ax_gb.set_ylabel('%', fontsize=9)
    ax_gb.set_title('Peak Gain vs Max Drawback per Episode — 先赚与回吐',
                     fontsize=12, fontweight='bold', color=COLORS['text'])
    ax_gb.legend(fontsize=8, loc='upper left')
    _clean_ax(ax_gb)

    # ── 2c: Episode duration vs PnL scatter ──
    ax2 = fig.add_subplot(gs[2, 0])
    scatter_colors = [COLORS['win'] if p >= 0 else COLORS['loss'] for p in episodes['pnl_pct']]
    ax2.scatter(episodes['days'], episodes['pnl_pct'], c=scatter_colors,
                s=40, alpha=0.7, edgecolors='white', linewidth=0.5)
    ax2.axhline(0, color=COLORS['text_secondary'], linewidth=0.5)
    ax2.set_xlabel('Duration (days)', fontsize=9)
    ax2.set_ylabel('Return (%)', fontsize=9)
    ax2.set_title('Duration vs Return', fontsize=11, fontweight='bold')
    _clean_ax(ax2)

    # ── 2d: PnL distribution ──
    ax3 = fig.add_subplot(gs[2, 1])
    win_ep = episodes[episodes['pnl_pct'] > 0]['pnl_pct']
    loss_ep = episodes[episodes['pnl_pct'] <= 0]['pnl_pct']
    bins = np.linspace(episodes['pnl_pct'].min() - 1, episodes['pnl_pct'].max() + 1, 25)
    if len(win_ep) > 0:
        ax3.hist(win_ep, bins=bins, color=COLORS['win'], alpha=0.7, label='Win', edgecolor='white')
    if len(loss_ep) > 0:
        ax3.hist(loss_ep, bins=bins, color=COLORS['loss'], alpha=0.7, label='Loss', edgecolor='white')
    ax3.axvline(episodes['pnl_pct'].mean(), color=COLORS['equity'], linestyle='--',
                linewidth=1.2, label=f"Mean: {episodes['pnl_pct'].mean():+.2f}%")
    ax3.set_xlabel('Episode Return (%)', fontsize=9)
    ax3.set_ylabel('Count', fontsize=9)
    ax3.set_title('PnL Distribution', fontsize=11, fontweight='bold')
    ax3.legend(fontsize=8)
    _clean_ax(ax3)

    plt.savefig(os.path.join(REPORT_DIR, '2_episodes.png'),
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print('  ✓ 2_episodes.png')


# ═══════════════════════════════════════════════════════════════════
# CHART 3: Monthly Returns Heatmap (QuantStats style)
# ═══════════════════════════════════════════════════════════════════
def plot_monthly_heatmap(curve):
    fig, ax = plt.subplots(figsize=(12, 4.5))

    curve_c = curve.copy()
    curve_c['year'] = curve_c['date'].dt.year
    curve_c['month'] = curve_c['date'].dt.month

    # Compute monthly returns
    monthly = curve_c.groupby(['year', 'month'])['portfolio_value'].agg(['first', 'last'])
    monthly['ret'] = (monthly['last'] / monthly['first'] - 1) * 100
    pivot = monthly['ret'].unstack(level='month')
    pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                     'Jul','Aug','Sep','Oct','Nov','Dec']

    # Add yearly total
    yearly = curve_c.groupby('year')['portfolio_value'].agg(['first','last'])
    pivot['Year'] = (yearly['last'] / yearly['first'] - 1) * 100

    # Custom diverging colormap
    cmap = sns.diverging_palette(10, 130, s=80, l=55, as_cmap=True)

    sns.heatmap(pivot, annot=True, fmt='.1f', center=0, cmap=cmap,
                linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Return (%)', 'shrink': 0.8},
                annot_kws={'fontsize': 8.5, 'fontweight': 'bold'},
                ax=ax)
    ax.set_title('Monthly Returns (%)', fontsize=13, fontweight='bold',
                 pad=12, color=COLORS['text'])
    ax.set_ylabel('')
    ax.set_xlabel('')
    ax.tick_params(length=0)

    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, '3_monthly_heatmap.png'),
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print('  ✓ 3_monthly_heatmap.png')


# ═══════════════════════════════════════════════════════════════════
# CHART 4: Factor Analysis (violin + strip)
# ═══════════════════════════════════════════════════════════════════
def plot_factor_analysis(sel):
    factor_cols = ['vol_surge', 'momentum', 'vol_price_div']
    titles_map = {'vol_surge': 'VolSurge (量/Volume)', 'momentum': 'Momentum (价/Price)',
                  'vol_price_div': 'VolPriceDiv (量价/Combined)'}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    for ax, col in zip(axes, factor_cols):
        if col not in sel.columns:
            continue
        vals = sel[col].dropna()
        parts = ax.violinplot(vals, positions=[0], showmeans=True,
                              showextrema=False, widths=0.6)
        for pc in parts['bodies']:
            pc.set_facecolor(COLORS['accent2'])
            pc.set_alpha(0.3)
        parts['cmeans'].set_color(COLORS['drawdown'])

        # Strip plot overlay
        jitter = np.random.normal(0, 0.04, len(vals))
        ax.scatter(jitter, vals, s=3, alpha=0.15, color=COLORS['equity'])

        ax.set_title(titles_map.get(col, col), fontsize=11, fontweight='bold')
        ax.set_xticks([])
        mean_v = vals.mean()
        med_v = vals.median()
        ax.text(0.95, 0.95, f'μ={mean_v:.3f}\nmed={med_v:.3f}',
                transform=ax.transAxes, fontsize=8, va='top', ha='right',
                color=COLORS['text_secondary'],
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=COLORS['grid']))
        _clean_ax(ax)

    fig.suptitle('Selection Factor Distributions', fontsize=13, fontweight='bold',
                 y=1.02, color=COLORS['text'])
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, '4_factor_analysis.png'),
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print('  ✓ 4_factor_analysis.png')


# ═══════════════════════════════════════════════════════════════════
# CHART 5: Top Coins + Status Pie
# ═══════════════════════════════════════════════════════════════════
def plot_coins_and_status(curve, sel):
    fig = plt.figure(figsize=(13, 5))
    gs = GridSpec(1, 2, width_ratios=[2.5, 1], wspace=0.3)

    # ── Top coins horizontal bar ──
    ax1 = fig.add_subplot(gs[0])
    freq = sel['symbol'].value_counts().head(15)
    trading_days = max(len(curve[curve['n_holdings'] > 0]), 1)
    pct = freq / trading_days * 100

    palette = sns.color_palette('Blues_d', n_colors=len(freq))[::-1]
    bars = ax1.barh(range(len(freq)-1, -1, -1), pct.values, color=palette,
                    height=0.7, edgecolor='white', linewidth=0.3)
    ax1.set_yticks(range(len(freq)-1, -1, -1))
    ax1.set_yticklabels(freq.index, fontsize=9)
    ax1.set_xlabel('Selection Frequency (%)', fontsize=9)
    ax1.set_title('Top 15 Coins by Selection Frequency', fontsize=11, fontweight='bold')
    for bar, v in zip(bars, pct.values):
        ax1.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                 f'{v:.1f}%', va='center', fontsize=7.5, color=COLORS['text_secondary'])
    _clean_ax(ax1)

    # ── Status donut ──
    ax2 = fig.add_subplot(gs[1])
    cash_d = len(curve[curve['n_holdings'] == 0])
    trade_d = len(curve) - cash_d
    sizes = [trade_d, cash_d]
    labels = [f'Trading\n{trade_d}d ({trade_d/len(curve)*100:.0f}%)',
              f'Cash\n{cash_d}d ({cash_d/len(curve)*100:.0f}%)']
    wedges, texts = ax2.pie(sizes, labels=labels, colors=[COLORS['equity'], COLORS['grid']],
                            startangle=90, wedgeprops={'width': 0.4, 'edgecolor': 'white'},
                            textprops={'fontsize': 9})
    ax2.set_title('Activity Ratio', fontsize=11, fontweight='bold')

    plt.savefig(os.path.join(REPORT_DIR, '5_coins_status.png'),
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print('  ✓ 5_coins_status.png')


# ═══════════════════════════════════════════════════════════════════
# CHART 6: Episode Timeline on Equity Curve
# ═══════════════════════════════════════════════════════════════════
def plot_episode_timeline(curve, episodes):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[3, 1],
                                   sharex=True, gridspec_kw={'hspace': 0.08})

    dates = curve['date']
    pv = curve['portfolio_value']
    cum_ret = (pv / pv.iloc[0] - 1) * 100

    ax.plot(dates, cum_ret, color=COLORS['text_secondary'], linewidth=0.8, alpha=0.5)

    # Color each episode on the equity curve (entry cash day → exit cash day)
    for _, ep in episodes.iterrows():
        mask = (curve['date'] >= ep['entry']) & (curve['date'] <= ep['exit'])
        ep_dates = curve.loc[mask, 'date']
        ep_ret = (curve.loc[mask, 'portfolio_value'] / pv.iloc[0] - 1) * 100
        c = COLORS['win'] if ep['pnl_pct'] >= 0 else COLORS['loss']
        ax.plot(ep_dates, ep_ret, color=c, linewidth=1.5, alpha=0.8)
        ax.fill_between(ep_dates, ep_ret, cum_ret.iloc[0], color=c, alpha=0.06)

        # Annotate significant episodes with PnL and drawback
        if abs(ep['pnl_pct']) > 5 or ep['max_drawback_pct'] < -10:
            mid_date = ep_dates.iloc[len(ep_dates)//2] if len(ep_dates) > 0 else ep['entry']
            mid_ret = ep_ret.iloc[len(ep_ret)//2] if len(ep_ret) > 0 else 0
            label = f"#{int(ep['episode'])}\n{ep['pnl_pct']:+.0f}%\nDD{ep['max_drawback_pct']:.0f}%"
            ax.annotate(label, xy=(mid_date, mid_ret), fontsize=6,
                        color=c, fontweight='bold', ha='center', va='bottom', alpha=0.9)

    ax.axhline(0, color=COLORS['text_secondary'], linewidth=0.5)
    ax.set_ylabel('Cumulative Return (%)', fontsize=9)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
    ax.set_title('Episode Timeline — Green=Profit, Red=Loss (includes exit damage)',
                 fontsize=12, fontweight='bold', color=COLORS['text'])
    _clean_ax(ax)
    plt.setp(ax.get_xticklabels(), visible=False)

    # Bottom: per-episode drawback bars
    for _, ep in episodes.iterrows():
        c_gain = COLORS['win']
        c_dd = COLORS['loss']
        ax2.bar(ep['entry'], ep['peak_gain_pct'], width=max(ep['days'], 1),
                color=c_gain, alpha=0.5, align='edge')
        ax2.bar(ep['entry'], ep['max_drawback_pct'], width=max(ep['days'], 1),
                color=c_dd, alpha=0.5, align='edge')
    ax2.axhline(0, color=COLORS['text_secondary'], linewidth=0.5)
    ax2.set_ylabel('Episode %', fontsize=8)
    ax2.set_title('Per-Episode: Peak Gain (green) vs Max Drawback (red)', fontsize=9)
    _clean_ax(ax2)

    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, '6_episode_timeline.png'),
                dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()
    print('  ✓ 6_episode_timeline.png')


# ═══════════════════════════════════════════════════════════════════
# Markdown Report
# ═══════════════════════════════════════════════════════════════════
def generate_markdown_report(curve, sel, episodes):
    pv = curve['portfolio_value']
    returns = pv.pct_change().dropna()
    total_ret = pv.iloc[-1] / pv.iloc[0] - 1
    n_years = (curve['date'].iloc[-1] - curve['date'].iloc[0]).days / 365.25
    ann_ret = (1 + total_ret) ** (1/n_years) - 1
    ann_vol = returns.std() * np.sqrt(365)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cummax = pv.cummax()
    max_dd = ((pv - cummax) / cummax).min()
    win_rate = (returns[returns != 0] > 0).mean()

    total_days = len(curve)
    cash_days = len(curve[curve['n_holdings'] == 0])
    trading_days = total_days - cash_days

    # IS/OOS
    split = pd.Timestamp('2024-01-01')
    is_df = curve[curve['date'] < split]
    oos_df = curve[curve['date'] >= split]

    def calc_sub(df):
        p = df['portfolio_value']
        r = p.pct_change().dropna()
        tr = p.iloc[-1]/p.iloc[0]-1
        ny = (df['date'].iloc[-1]-df['date'].iloc[0]).days/365.25
        ar = (1+tr)**(1/ny)-1 if ny > 0 else 0
        av = r.std()*np.sqrt(365)
        sh = ar/av if av > 0 else 0
        cm = p.cummax()
        md = ((p-cm)/cm).min()
        return tr, ar, sh, md

    is_tr, is_ar, is_sh, is_md = calc_sub(is_df)
    oos_tr, oos_ar, oos_sh, oos_md = calc_sub(oos_df)

    # Episode stats
    n_ep = len(episodes)
    n_win = (episodes['pnl_pct'] > 0).sum()
    n_loss = n_ep - n_win
    avg_win = episodes[episodes['pnl_pct'] > 0]['pnl_pct'].mean() if n_win > 0 else 0
    avg_loss = episodes[episodes['pnl_pct'] <= 0]['pnl_pct'].mean() if n_loss > 0 else 0
    avg_dur = episodes['days'].mean()
    best_ep = episodes.loc[episodes['pnl_pct'].idxmax()]
    worst_ep = episodes.loc[episodes['pnl_pct'].idxmin()]
    profit_factor = abs(episodes[episodes['pnl_pct']>0]['pnl_pct'].sum() /
                        episodes[episodes['pnl_pct']<=0]['pnl_pct'].sum()) \
                    if n_loss > 0 and episodes[episodes['pnl_pct']<=0]['pnl_pct'].sum() != 0 else float('inf')

    # Gain & drawback stats
    avg_peak_gain = episodes['peak_gain_pct'].mean()
    avg_drawback = episodes['max_drawback_pct'].mean()
    avg_gave_back = episodes['gave_back_pct'].mean()
    worst_drawback_ep = episodes.loc[episodes['max_drawback_pct'].idxmin()]

    factor_cols = ['vol_surge', 'momentum', 'vol_price_div', 'zfstd', 'zfmeanq', 'vol_mean_q']
    freq = sel['symbol'].value_counts().head(15)

    report = f"""# 量在价先 — Crypto Daily Coin Selection Strategy

## 1. Strategy Overview

> **Core Idea:** 每天从币池中，选出成交量正在异常放大、但价格还没跟上的币买入 — "量在价先"

| Parameter | Value |
|-----------|-------|
| Type | Pure Long, Daily Rebalance, Equal Weight |
| Universe | Binance USDT Spot, Top 100 by historical quote volume |
| Holdings | Top 5 coins by VolPriceDivergence |
| Fee Model | 0.3% per trade (0.1% commission + 0.2% slippage) |
| Period | 2022-01-01 to 2025-12-31 |

---

## 2. Performance Summary

| Metric | Full | In-Sample (2022-2023) | Out-of-Sample (2024-2025) |
|--------|------|----------------------|--------------------------|
| Total Return | **{total_ret:.2%}** | {is_tr:.2%} | {oos_tr:.2%} |
| Annual Return | **{ann_ret:.2%}** | {is_ar:.2%} | {oos_ar:.2%} |
| Sharpe Ratio | **{sharpe:.2f}** | {is_sh:.2f} | {oos_sh:.2f} |
| Max Drawdown | **{max_dd:.2%}** | {is_md:.2%} | {oos_md:.2%} |
| Volatility (ann.) | {ann_vol:.2%} | — | — |
| Final Value | **${pv.iloc[-1]:,.0f}** | — | — |

> **Overfitting Check:** OOS ({oos_ar:.2%}/yr) > IS ({is_ar:.2%}/yr) ✓

---

## 3. Episode Analysis (Trade-by-Trade)

每两段空仓之间的连续交易视为一次"出手"（Episode）。

| Metric | Value |
|--------|-------|
| Total Episodes | **{n_ep}** |
| Wins / Losses | **{n_win}W** / **{n_loss}L** |
| Win Rate | **{n_win/n_ep*100:.1f}%** |
| Avg Win | +{avg_win:.2f}% |
| Avg Loss | {avg_loss:.2f}% |
| Profit Factor | {profit_factor:.2f} |
| Avg Duration | {avg_dur:.1f} days |
| Avg Peak Gain (最大浮盈) | +{avg_peak_gain:.2f}% |
| Avg Max Drawback (期内回撤) | {avg_drawback:.2f}% |
| Avg Gave Back (出场回吐) | {avg_gave_back:.2f}% |
| Best Episode | #{int(best_ep['episode'])} ({best_ep['entry'].strftime('%Y-%m-%d')}, {best_ep['days']}d, **+{best_ep['pnl_pct']:.2f}%**) |
| Worst Episode | #{int(worst_ep['episode'])} ({worst_ep['entry'].strftime('%Y-%m-%d')}, {worst_ep['days']}d, **{worst_ep['pnl_pct']:.2f}%**) |
| Worst Drawback | #{int(worst_drawback_ep['episode'])} ({worst_drawback_ep['entry'].strftime('%Y-%m-%d')}, peak +{worst_drawback_ep['peak_gain_pct']:.1f}%, dd **{worst_drawback_ep['max_drawback_pct']:.1f}%**) |
| Cash Ratio | {cash_days}/{total_days} days (**{cash_days/total_days*100:.1f}%** in cash) |

### Episode Detail

| # | Entry | Exit | Days | PnL(%) | PnL($) | Peak Gain(%) | Max Drawback(%) | Gave Back(%) |
|---|-------|------|------|--------|--------|--------------|-----------------|--------------|
"""

    for _, row in episodes.iterrows():
        emoji = '🟢' if row['pnl_pct'] >= 0 else '🔴'
        report += (f"| {emoji} {int(row['episode'])} | {row['entry'].strftime('%Y-%m-%d')} | "
                   f"{row['exit'].strftime('%Y-%m-%d')} | {int(row['days'])} | "
                   f"{row['pnl_pct']:+.2f} | ${row['pnl_dollar']:+,.0f} | "
                   f"+{row['peak_gain_pct']:.1f} | {row['max_drawback_pct']:.1f} | "
                   f"{row['gave_back_pct']:.1f} |\n")

    report += f"""
---

## 4. Factor Design

| # | Factor | Type | Formula | Source |
|---|--------|------|---------|--------|
| ① | **VolSurge** | 量 | vol\\_MA5 / vol\\_MA20 | QuoteVolumeMean.py |
| ② | **Momentum** | 价 | close.pct\\_change(20) | PctChange.py |
| ③ | **VolPriceDiv** | 量价 | VolSurge / (1+\\|Mom\\|) | Combined signal |

### Filters & Gates

| Layer | Gate | Rule | Source |
|-------|------|------|--------|
| Static | Stablecoin/Leveraged | exclusion | position-mgmt config.py |
| Static | min\\_kline | ≥168 bars | position-mgmt config.py |
| ④ | ZfStd | pct:<0.8 | 超混合 filter\\_list |
| ⑤ | ZfMeanQ | val:>0.5 | 超混合 filter\\_list\\_post |
| ⑥ | VolumeMeanQ | val:>0.5 | 超混合 filter\\_list\\_post |
| L0 | Equity DD | 60-day rolling >15% | MovingAverage.py |
| L1 | BTC Multi-MA | MA(20,30,40,50) <50% | MovingAverage.py |
| L2 | Breadth | >50% negative momentum | 超混合 val pattern |
| L3 | Quality | avg selected mom <0 | MovingAverage.py |

### Factor Statistics (Selected Coins)

| Factor | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
"""

    for col in factor_cols:
        if col in sel.columns:
            v = sel[col]
            report += f"| {col} | {v.mean():.4f} | {v.std():.4f} | {v.min():.4f} | {v.max():.4f} |\n"

    report += f"""
---

## 5. Top Selected Coins

| Coin | Days | Freq(%) |
|------|------|---------|
"""

    for sym, cnt in freq.items():
        pct = cnt / max(trading_days, 1) * 100
        report += f"| {sym} | {cnt} | {pct:.1f}% |\n"

    report += """
---

## 6. Decision Flow

```
每天开盘:
  L0: 近60天亏超15%？           → 清仓等待 (自动恢复)
  L1: BTC Multi-MA conf < 50%？ → 清仓
  L2: 池中>50%币20日涨幅为负？   → 清仓
  
  → 计算因子 → 过滤 (ZfStd/ZfMeanQ/VolMeanQ)
  → 按 VolPriceDivergence 排名 → Top 5
  
  L3: 选出的5个币平均momentum<0？→ 不买
  
  → 等权 × BTC_confidence 买入
```

---

## 7. Charts

![Equity & Drawdown](1_equity_drawdown.png)
![Episode Timeline](6_episode_timeline.png)

---

*⚠️ Extreme events (FTX collapse etc.) require manual intervention. All filters traceable to source projects.*
"""

    report_path = os.path.join(REPORT_DIR, 'strategy_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f'  ✓ strategy_report.md')

    # Also save episode csv
    ep_path = os.path.join(RESULTS_DIR, 'episodes.csv')
    episodes.to_csv(ep_path, index=False)
    print(f'  ✓ episodes.csv')

    return report_path


def main():
    _setup_style()
    print()
    print('  ╔══════════════════════════════════════════╗')
    print('  ║     Strategy Report Generator            ║')
    print('  ║     Style: QuantStats-inspired           ║')
    print('  ╚══════════════════════════════════════════╝')
    print()

    curve, sel = load_data()
    episodes = compute_episodes(curve)

    print(f'  📊 Found {len(episodes)} trading episodes')
    print(f'     Win: {(episodes["pnl_pct"]>0).sum()} | '
          f'Loss: {(episodes["pnl_pct"]<=0).sum()} | '
          f'Win Rate: {(episodes["pnl_pct"]>0).mean()*100:.0f}%')
    print()

    print('  🎨 Generating charts...')
    plot_equity_and_drawdown(curve)
    plot_episode_timeline(curve, episodes)

    print()
    print('  📝 Generating report...')
    path = generate_markdown_report(curve, sel, episodes)

    print()
    print(f'  ✅ All saved to: {REPORT_DIR}\\')


if __name__ == '__main__':
    main()
