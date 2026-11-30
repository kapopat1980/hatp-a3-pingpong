import os, sys, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results')
tag = sys.argv[1]; ref = sys.argv[2]; others = sys.argv[3:]
d = pd.read_csv(os.path.join(R, f'{tag}.csv'))
d['J'] = d.PP_per_UEmin + 2 * d.HOF_per_UEmin + 5 * d.RLF_per_UEmin + 0.1 * d.HO_per_UEmin
M = ['PP_rate_pct', 'HOF_rate_pct', 'RLF_per_UEmin', 'Thr_Mbps', 'J']
def holm(p):
    o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); out[i] = min(1, run)
    return out
rows = []
for sp in [None, 10.0, 30.0, 60.0]:
    x = d if sp is None else d[d.speed_kmh == sp]
    for met in M:
        P = x.groupby(['method', 'seed'])[met].mean().unstack(0)  # seed x method (mean over speeds if pooled)
        ps = []; tmp = []
        for o in others:
            a, b = P[ref].values, P[o].values; df = a - b
            try: p = stats.wilcoxon(a, b).pvalue
            except ValueError: p = 1.0
            se = df.std(ddof=1) / np.sqrt(len(df)); h = stats.t.ppf(.975, len(df) - 1) * se
            tmp.append(dict(speed='pooled' if sp is None else sp, metric=met, ref=ref, vs=o, mean_ref=a.mean(), mean_vs=b.mean(), diff=df.mean(), ci_lo=df.mean() - h, ci_hi=df.mean() + h, p=p)); ps.append(p)
        hp = holm(np.array(ps))
        for t, q in zip(tmp, hp): t['p_holm'] = q; rows.append(t)
o = pd.DataFrame(rows); o.to_csv(os.path.join(R, f'{tag}_significance.csv'), index=False)
pd.set_option('display.width', 250)
print(o[o.speed == 'pooled'].round(3).to_string())
