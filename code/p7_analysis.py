"""Summarise Protocol 6 (independent simulator): mean +/- 95% CI per method and Holm-corrected paired Wilcoxon of HATP-R and HATP-A3 vs Fixed A3 / Adaptive-Hys."""
import os, glob, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results')
d = pd.concat([pd.read_csv(f) for f in sorted([os.path.join(R, f'p7_test{os.environ.get("SUF","")}.csv')])])
d['J'] = d.PP_per_UEmin + 2 * d.HOF_per_UEmin + 5 * d.RLF_per_UEmin + 0.1 * d.HO_per_UEmin
M = ['PP_rate_pct', 'HOF_rate_pct', 'RLF_per_UEmin', 'Thr_Mbps', 'J']
def holm(p):
    o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); out[i] = min(1, run)
    return out
rows, sig = [], []
for sc, x in d.groupby('scenario', sort=False):
    for me, g in x.groupby('method', sort=False):
        r = dict(scenario=sc, method=me, n=g.seed.nunique())
        for k in M:
            v = g[k].values; h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); r[k] = f'{v.mean():.2f} ± {h:.2f}'
        rows.append(r)
    for ref in ('Fixed A3', 'Adaptive-Hys'):
        for met in M:
            P = x.pivot(index='seed', columns='method', values=met)
            tmp = []; ps = []
            for o in ('HATP-R', 'HATP-A3'):
                a, b = P[o].values, P[ref].values; df = a - b
                try: p = stats.wilcoxon(a, b).pvalue
                except ValueError: p = 1.0
                h = stats.t.ppf(.975, len(df) - 1) * df.std(ddof=1) / np.sqrt(len(df))
                tmp.append(dict(scenario=sc, metric=met, method=o, ref=ref, mean=a.mean(), ref_mean=b.mean(), diff=df.mean(), ci_lo=df.mean() - h, ci_hi=df.mean() + h, p=p)); ps.append(p)
            for t, q in zip(tmp, holm(np.array(ps))): t['p_holm'] = q; sig.append(t)
pd.DataFrame(rows).to_csv(os.path.join(R, 'p7_summary'+os.environ.get('SUF','')+'.csv'), index=False); pd.DataFrame(sig).to_csv(os.path.join(R, 'p7_significance'+os.environ.get('SUF','')+'.csv'), index=False)
pd.set_option('display.width', 250); print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(sig)[lambda t: t.metric.isin(['PP_rate_pct', 'HOF_rate_pct', 'J'])].round(3).to_string())
