import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# ── Configuration ────────────────────────────────────────────
BUDGET   = 100_000   # EUR risk budget / hard stop
HORIZONS = [1, 5, 10, 20, 60]  # momentum lookback windows (days)
KELLY_W  = 60        # rolling window for half-Kelly estimation

# ── Helpers ──────────────────────────────────────────────────
def pnl_stats(name, daily_pnl):
    s = daily_pnl.dropna()
    if len(s) == 0:
        return {'strategy': name}
    mean_d, std_d = s.mean(), s.std(ddof=1)
    cum = s.cumsum()
    return {
        'strategy':  name,
        'n_days':    len(s),
        'sharpe':    round(np.sqrt(252) * mean_d / std_d, 3) if std_d > 0 else np.nan,
        't_stat':    round(mean_d / (std_d / np.sqrt(len(s))), 3) if std_d > 0 else np.nan,
        'hit_rate':  round((s > 0).mean(), 3),
        'cum_pnl':   round(cum.iloc[-1], 0),
        'max_dd':    round((cum - cum.cummax()).min(), 0),
    }

def apply_stop(daily_pnl, budget=BUDGET):
    cum = daily_pnl.cumsum()
    active = (cum - cum.cummax()) > -budget
    for i in range(1, len(active)):
        if not active.iloc[i - 1]:
            active.iloc[i] = False
    return daily_pnl * active.astype(float)

# ── 1. Build roll-adjusted front-annual and Cal+2 series ─────
df_fr = pd.read_csv('data/france_annual.csv')
df_fr['Date']          = pd.to_datetime(df_fr['Date']).dt.normalize()
df_fr['delivery_year'] = df_fr['ContractName'].str.extract(r'(\d+)').astype(int)
df_fr['date_year']     = df_fr['Date'].dt.year

front = (df_fr[df_fr['delivery_year'] == df_fr['date_year'] + 1]
         [['Date', 'ContractName', 'delivery_year', 'Settlement']]
         .sort_values('Date').reset_index(drop=True))

cal2 = (df_fr[df_fr['delivery_year'] == df_fr['date_year'] + 2]
        [['Date', 'Settlement']].rename(columns={'Settlement': 'S2'})
        .drop_duplicates('Date').sort_values('Date'))
front = front.merge(cal2, on='Date', how='left')

front['dF']      = front['Settlement'].diff()
front['is_roll'] = (front['delivery_year'] != front['delivery_year'].shift(1)) | (front.index == 0)
front.loc[front['is_roll'], 'dF'] = np.nan

front['spread']  = front['Settlement'] - front['S2']
front['dSpread'] = front['spread'].diff()
front.loc[front['is_roll'], 'dSpread'] = np.nan

print(f"Front annual series: {front['Date'].min().date()} to {front['Date'].max().date()}")
print(f"  {len(front)} obs, {front['is_roll'].sum()} roll events")

# ── 2. Descriptive statistics ─────────────────────────────────
print("\n=== Daily settlement price change (dF, EUR/MWh) ===")
print(f"  {'Period':<12} {'n':>5}  {'mean':>7}  {'std':>7}  {'skew':>6}  {'kurt':>6}  {'max|dF|':>8}")
for label, y0, y1 in [('2012-2019', 2012, 2019), ('2021-2022', 2021, 2022), ('2023-2025', 2023, 2025)]:
    s = front.loc[front['Date'].dt.year.between(y0, y1), 'dF'].dropna()
    print(f"  {label:<12} {len(s):>5}  {s.mean():>7.3f}  {s.std():>7.3f}  "
          f"{s.skew():>6.2f}  {s.kurtosis():>6.2f}  {s.abs().max():>8.2f}")

# ── 3. Momentum signals across five horizons ──────────────────
for h in HORIZONS:
    front[f'mom_{h}'] = front['dF'].rolling(h, min_periods=h).sum()

front['target_F']   = front['dF'].shift(-1)
front['target_spr'] = front['dSpread'].shift(-1)

# ── 4. In-sample signal ranking (2012–2019) ───────────────────
IS_MASK    = front['Date'].dt.year.between(2012, 2019)
signal_dir = {}
is_rows    = []

print("\n=== In-sample momentum ranking (2012–2019) ===")
print(f"  {'Horizon':>10}  {'Direction':>10}  {'Sharpe':>7}  {'t-stat':>7}  {'Hit rate':>9}")
for h in HORIZONS:
    col  = f'mom_{h}'
    tmp  = front.loc[IS_MASK, [col, 'target_F']].dropna()
    beta = tmp[col].cov(tmp['target_F']) / tmp[col].var()
    d    = 1 if beta > 0 else -1
    signal_dir[col] = d
    pnl  = d * np.sign(tmp[col]) * tmp['target_F']
    std  = pnl.std(ddof=1)
    sh   = np.sqrt(252) * pnl.mean() / std if std > 0 else np.nan
    ts   = pnl.mean() / (std / np.sqrt(len(pnl))) if std > 0 else np.nan
    is_rows.append({'horizon': h, 'direction': 'follow' if d > 0 else 'reverse',
                    'sharpe': round(sh, 3), 't_stat': round(ts, 3),
                    'hit_rate': round((pnl > 0).mean(), 3)})
    print(f"  {f'{h}d mom':>10}  {'follow' if d>0 else 'reverse':>10}  {sh:>7.3f}  {ts:>7.3f}  {(pnl>0).mean():>9.3f}")

is_df    = pd.DataFrame(is_rows).sort_values('sharpe', ascending=False).reset_index(drop=True)
best_h   = int(is_df.iloc[0]['horizon'])
best_col = f'mom_{best_h}'
best_dir = signal_dir[best_col]
print(f"\nWinner: {best_h}-day momentum  (Sharpe {is_df.iloc[0]['sharpe']:.3f},  "
      f"t-stat {is_df.iloc[0]['t_stat']:.3f})")

# ── 5. Position sizing: fixed vs dynamic half-Kelly ───────────
FULL_MASK = front['Date'].dt.year.between(2012, 2025)

front['raw_unit'] = best_dir * np.sign(front[best_col]) * front['target_F']

raw_full   = front.loc[FULL_MASK, 'raw_unit'].dropna()
raw_dd_fix = (raw_full.cumsum() - raw_full.cumsum().cummax()).min()
SIZE_FIX   = max(1, int(abs(60_000 / raw_dd_fix)))

# Half-Kelly: f* = μ/σ²  →  position (MWh) = 0.5 * f* * BUDGET
roll_mu  = front['raw_unit'].rolling(KELLY_W, min_periods=KELLY_W).mean()
roll_var = front['raw_unit'].rolling(KELLY_W, min_periods=KELLY_W).var(ddof=1)
kelly_sz = (0.5 * roll_mu / roll_var * BUDGET).clip(lower=0, upper=SIZE_FIX * 2).shift(1)

print(f"\nFixed size : {SIZE_FIX} MWh  (calibrated to €60k max drawdown)")
print(f"Half-Kelly : dynamic, rolling {KELLY_W}d  "
      f"(full-sample mean {kelly_sz.loc[FULL_MASK].mean():.0f} MWh)")

# ── 6. Full-sample comparison: fixed vs half-Kelly ────────────
tmp_f = front.loc[FULL_MASK].dropna(subset=[best_col, 'target_F']).copy()
raw_u = front.loc[tmp_f.index, 'raw_unit']

pnl_fix   = pd.Series(raw_u.values * SIZE_FIX, index=tmp_f['Date'].values)
pnl_kelly = pd.Series(raw_u.values * kelly_sz.reindex(tmp_f.index).fillna(0).values,
                      index=tmp_f['Date'].values)

cum_fix   = pnl_fix.cumsum()
cum_kelly = pnl_kelly.cumsum()

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
for ax, s, e, title in [
    (axL, '2012-01-01', '2020-12-31', 'Pre-crisis (2012–2020)'),
    (axR, '2021-01-01', '2025-12-31', 'Crisis & OOS (2021–2025)'),
]:
    t0, t1 = pd.Timestamp(s), pd.Timestamp(e)
    mask = (cum_fix.index >= t0) & (cum_fix.index <= t1)
    f_s = cum_fix[mask] - cum_fix[mask].iloc[0]
    k_s = cum_kelly[mask] - cum_kelly[mask].iloc[0]
    ax.plot(f_s.index, f_s.values, color='firebrick', lw=1.8, label=f'Fixed {SIZE_FIX} MWh')
    ax.plot(k_s.index, k_s.values, color='navy',      lw=1.8, label='Half-Kelly')
    ax.axhline(-BUDGET, color='red', lw=1, ls=':', label='Risk budget (−€100k)')
    ax.axhline(0, color='black', lw=0.7, ls='--')
    if s == '2021-01-01':
        ax.axvspan(pd.Timestamp('2021-01-01'), pd.Timestamp('2022-12-31'),
                   color='orange', alpha=0.13, label='Energy crisis')
    ax.set_title(title)
    ax.set_ylabel('Cumulative P&L (EUR)')
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'€{x/1000:.0f}k'))
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
fig.suptitle(f'{best_h}-day momentum: fixed vs half-Kelly sizing', fontsize=12)
plt.tight_layout()
plt.savefig('figures/sizing_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# Kelly average position by period
k_full = kelly_sz.reindex(tmp_f.index).fillna(0)
k_full.index = tmp_f['Date'].values
for label, s, e in [('2012-2020', '2012-01-01', '2020-12-31'),
                     ('2021-2022', '2021-01-01', '2022-12-31'),
                     ('2023-2025', '2023-01-01', '2025-12-31')]:
    m = (k_full.index >= pd.Timestamp(s)) & (k_full.index <= pd.Timestamp(e))
    print(f"  Avg Kelly size {label}: {k_full[m].mean():.0f} MWh")

print("\n=== Full-sample performance (2012–2025) ===")
for nm, pnl in [(f'Fixed {SIZE_FIX}MWh  ({best_h}d mom)', pnl_fix),
                (f'Half-Kelly       ({best_h}d mom)', pnl_kelly)]:
    print(pnl_stats(nm, pnl))

# ── 7. Out-of-sample validation (2023–2025) ───────────────────
OOS_MASK = front['Date'].dt.year.between(2023, 2025)
print(f"\n=== Out-of-sample performance (2023–2025) ===")
fig, ax = plt.subplots(figsize=(10, 5))
oos_rows = []
for color, label, use_kelly in [('firebrick', f'Fixed {SIZE_FIX}MWh', False),
                                  ('navy',      'Half-Kelly',            True)]:
    tmp = front.loc[OOS_MASK].dropna(subset=[best_col, 'target_F']).copy()
    raw = front.loc[tmp.index, 'raw_unit'].values
    sz  = kelly_sz.reindex(tmp.index).fillna(0).values if use_kelly else SIZE_FIX
    pnl = pd.Series(raw * sz, index=tmp['Date'].values)
    stopped = apply_stop(pnl)
    oos_rows.append(pnl_stats(label, stopped))
    ax.plot(stopped.cumsum().index, stopped.cumsum().values, color=color, lw=1.8, label=label)
ax.axhline(-BUDGET, color='red', lw=1, ls=':', label='Risk budget')
ax.axhline(0, color='black', lw=0.7, ls='--')
ax.set_title(f'Out-of-sample P&L (2023–2025): {best_h}-day momentum')
ax.set_ylabel('Cumulative P&L (EUR)')
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'€{x/1000:.0f}k'))
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('figures/oos_performance.png', dpi=150, bbox_inches='tight')
plt.show()
print(pd.DataFrame(oos_rows).to_string(index=False))

# ── 8. Crisis stress test (2021–2022) ────────────────────────
CRISIS_MASK = front['Date'].dt.year.between(2021, 2022)
print(f"\n=== Crisis stress test (2021–2022) ===")
crisis_rows = []
for label, use_kelly in [(f'Fixed {SIZE_FIX}MWh', False), ('Half-Kelly', True)]:
    tmp = front.loc[CRISIS_MASK].dropna(subset=[best_col, 'target_F']).copy()
    raw = front.loc[tmp.index, 'raw_unit'].values
    sz  = kelly_sz.reindex(tmp.index).fillna(0).values if use_kelly else SIZE_FIX
    pnl = pd.Series(raw * sz, index=tmp['Date'].values)
    crisis_rows.append(pnl_stats(label, pnl))
print(pd.DataFrame(crisis_rows).to_string(index=False))

# ── 9. Outright vs calendar spread (half-Kelly) ───────────────
front['raw_unit_spr'] = best_dir * np.sign(front[best_col]) * front['target_spr']
roll_mu_spr  = front['raw_unit_spr'].rolling(KELLY_W, min_periods=KELLY_W).mean()
roll_var_spr = front['raw_unit_spr'].rolling(KELLY_W, min_periods=KELLY_W).var(ddof=1)
kelly_spr    = (0.5 * roll_mu_spr / roll_var_spr * BUDGET).clip(lower=0, upper=SIZE_FIX * 2).shift(1)

tmp_spr = front.loc[FULL_MASK].dropna(subset=[best_col, 'target_spr']).copy()
raw_spr = front.loc[tmp_spr.index, 'raw_unit_spr'].values
pnl_spr = pd.Series(raw_spr * kelly_spr.reindex(tmp_spr.index).fillna(0).values,
                    index=tmp_spr['Date'].values)

fig, ax = plt.subplots(figsize=(10, 5))
for color, label, pnl in [('firebrick', f'Outright (half-Kelly)', pnl_kelly),
                            ('navy',      'Cal spread (half-Kelly)', pnl_spr)]:
    cum = pnl.cumsum()
    ax.plot(cum.index, cum.values, color=color, lw=1.8, label=label)
ax.axhline(0, color='black', lw=0.7, ls='--')
ax.set_title(f'Outright vs calendar spread — {best_h}-day momentum (half-Kelly, 2012–2025)')
ax.set_ylabel('Cumulative P&L (EUR)')
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'€{x/1000:.0f}k'))
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('figures/outright_vs_spread.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n=== Outright vs Calendar Spread (half-Kelly, 2012–2025) ===")
for nm, pnl in [(f'Outright half-Kelly  ({best_h}d mom)', pnl_kelly),
                (f'Cal spread half-Kelly ({best_h}d mom)', pnl_spr)]:
    print(pnl_stats(nm, pnl))
