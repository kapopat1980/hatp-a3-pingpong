"""Statistics and figures from results/*.csv (no numbers are typed by hand)."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), '..', 'results')
Fg = os.path.join(os.path.dirname(__file__), '..', 'figures')
METRICS = ['PP_rate_pct', 'PP_per_UEmin', 'HO_per_UEmin', 'RLF_per_UEmin', 'HOF_rate_pct', 'HOF_per_UEmin',
           'SINR_dB', 'Thr_Mbps', 'Signalling_per_UEmin', 'Outage_pct']
LOWER_BETTER = {m: m not in ('SINR_dB', 'Thr_Mbps') for m in METRICS}
ORDER = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP',
         'HATP w/o history', 'HATP w/o trend', 'HATP w/o urgency', 'HATP-A3']
COL = {'Fixed A3': '#7f7f7f', 'Adaptive-TTT': '#1f77b4', 'Adaptive-Hys': '#17becf', 'Load-aware': '#2ca02c',
       'Fuzzy (FLDHDT)': '#ff7f0e', 'Q-learning HCP': '#9467bd', 'HATP-A3': '#d62728',
       'HATP w/o history': '#e377c2', 'HATP w/o trend': '#bcbd22', 'HATP w/o urgency': '#8c564b'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})


def ci95(x):
    x = np.asarray(x, float); n = len(x)
    return stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(o):
        run = max(run, (m - i) * p[idx]); adj[idx] = min(1.0, run)
    return adj


def main_table(df):
    rows = []
    for m in ORDER:
        d = df[df.method == m]
        if d.empty: continue
        r = {'method': m, 'n_seeds': d.seed.nunique()}
        for k in METRICS: r[k] = d[k].mean(); r[k + '_ci'] = ci95(d[k])
        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(R, 'summary_main.csv'), index=False); return t


def sig_table(df, tag, ref='HATP-A3'):
    rows = []
    for k in METRICS:
        pv, recs = [], []
        a = df[df.method == ref].sort_values('seed')
        for m in ORDER:
            if m == ref: continue
            b = df[df.method == m].sort_values('seed')
            if b.empty: continue
            x, y = a[k].values, b[k].values
            diff = x - y
            try: p = stats.wilcoxon(x, y).pvalue if np.any(diff != 0) else 1.0
            except ValueError: p = 1.0
            recs.append(dict(metric=k, vs=m, mean_ref=x.mean(), mean_other=y.mean(), mean_diff=diff.mean(),
                             rel_change_pct=100 * diff.mean() / y.mean() if y.mean() != 0 else np.nan, p_raw=p,
                             ref_better=(diff.mean() < 0) == LOWER_BETTER[k]))
            pv.append(p)
        adj = holm(pv)
        for r, a_ in zip(recs, adj): r['p_holm'] = a_; r['sig_0.05'] = a_ < 0.05; rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(R, f'significance_{tag}.csv'), index=False); return t


def fig_main(df):
    mets = [('PP_rate_pct', 'Ping-pong rate (% of HOs)'), ('HO_per_UEmin', 'Handovers per UE-min'),
            ('RLF_per_UEmin', 'RLF per UE-min'), ('HOF_rate_pct', 'HOF rate (% of attempts)'),
            ('Thr_Mbps', 'Mean throughput (Mbit/s)'), ('Signalling_per_UEmin', 'Signalling msgs per UE-min')]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.2))
    for a, (k, lab) in zip(ax.ravel(), mets):
        ms = [m for m in ORDER if m in set(df.method)]
        means = [df[df.method == m][k].mean() for m in ms]; cis = [ci95(df[df.method == m][k]) for m in ms]
        a.barh(range(len(ms)), means, xerr=cis, color=[COL[m] for m in ms], capsize=2, height=0.7)
        a.set_yticks(range(len(ms))); a.set_yticklabels(ms if a in ax[:, 0] else [], fontsize=7); a.invert_yaxis()
        a.set_xlabel(lab)
    fig.tight_layout(); fig.savefig(os.path.join(Fg, 'fig_main_bars.png')); plt.close(fig)


def fig_sweep(df, xcol, xlabel, name):
    mets = [('PP_rate_pct', 'Ping-pong rate (%)'), ('HO_per_UEmin', 'HOs per UE-min'), ('RLF_per_UEmin', 'RLF per UE-min'),
            ('HOF_rate_pct', 'HOF rate (%)'), ('Thr_Mbps', 'Throughput (Mbit/s)'), ('Signalling_per_UEmin', 'Signalling per UE-min')]
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
    for a, (k, lab) in zip(ax.ravel(), mets):
        for m in [x for x in ORDER if x in set(df.method)]:
            d = df[df.method == m].groupby(xcol)[k].agg(['mean', lambda s: ci95(s)]); d.columns = ['mean', 'ci']
            lw = 2.2 if m == 'HATP-A3' else 1.1
            a.plot(d.index, d['mean'], marker='o', ms=3, lw=lw, color=COL[m], label=m, zorder=3 if m == 'HATP-A3' else 2)
            a.fill_between(d.index, d['mean'] - d['ci'], d['mean'] + d['ci'], color=COL[m], alpha=0.12, lw=0)
        a.set_xlabel(xlabel); a.set_ylabel(lab)
        if xcol == 'density': a.set_xscale('log'); a.set_xticks(sorted(df[xcol].unique())); a.set_xticklabels(sorted(df[xcol].unique()))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=7, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(Fg, name)); plt.close(fig)


if __name__ == '__main__':
    df = pd.read_csv(os.path.join(R, 'test_main.csv'))
    t = main_table(df); s = sig_table(df, 'main'); fig_main(df)
    for tag, col, lab, fn in [('test_speed', 'speed_kmh', 'UE speed (km/h)', 'fig_speed_sweep.png'),
                              ('test_density', 'density', 'Cell density (cells/km$^2$)', 'fig_density_sweep.png')]:
        p = os.path.join(R, tag + '.csv')
        if os.path.exists(p):
            d = pd.read_csv(p)
            fig_sweep(d, col, lab, fn)
            # per-scenario significance vs each baseline
            allr = []
            for v, g in d.groupby(col):
                st = sig_table(g, f'{tag}_{v}'); st.insert(0, col, v); allr.append(st)
            pd.concat(allr).to_csv(os.path.join(R, f'significance_{tag}_all.csv'), index=False)
            d.groupby(['method', col])[[k for k in METRICS]].mean().to_csv(os.path.join(R, f'summary_{tag}.csv'))
    print(t[['method', 'PP_rate_pct', 'HO_per_UEmin', 'RLF_per_UEmin', 'HOF_rate_pct', 'Thr_Mbps']].round(2).to_string())
