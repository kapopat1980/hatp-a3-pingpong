import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = os.path.dirname(__file__); R = os.path.join(B, '..', 'results'); F = os.path.join(B, '..', 'figures')
ref = json.load(open(os.path.join(R, 'p3_reference.json')))
d3 = pd.read_csv(os.path.join(R, 'dev_tuning_p3.csv')); d3 = d3[d3.method.isin(['Adaptive-Hys', 'HATP-A3'])]
d = pd.concat([d3, pd.read_csv(os.path.join(R, 'dev_tuning_p4_fixed.csv')), pd.read_csv(os.path.join(R, 'dev_tuning_p4_hatp-r.csv'))])
d = d[d.RLF_per_UEmin <= ref['RLF_per_UEmin'] + 0.01]
def front(g):
    g = g.sort_values('HOF_rate_pct'); best = 1e9; out = []
    for _, r in g.iterrows():
        if r.PP_rate_pct < best: best = r.PP_rate_pct; out.append(r)
    return pd.DataFrame(out)
fig, ax = plt.subplots(figsize=(6.2, 4.2)); rows = []
for name, c in [('Fixed A3', 'C0'), ('Adaptive-Hys', 'C2'), ('HATP-A3', 'C3'), ('HATP-R', 'C4')]:
    g = d[d.method == name]; ax.scatter(g.HOF_rate_pct, g.PP_rate_pct, s=10, c=c, alpha=.35)
    f = front(g); ax.step(f.HOF_rate_pct, f.PP_rate_pct, where='post', c=c, label=name + (' (143 configs)' if name == 'Fixed A3' else ' (40 configs)'))
    for h in (8, 10, 12, 15.35, 20, 25):
        ok = g[g.HOF_rate_pct <= h]; rows.append(dict(method=name, HOF_budget_pct=h, min_PP_rate_pct=ok.PP_rate_pct.min() if len(ok) else np.nan))
ax.axvline(ref['HOF_rate_pct'], ls=':', c='k', lw=.8); ax.set_xlabel('HOF rate (%), dev multi-speed'); ax.set_ylabel('Ping-pong rate (%)')
ax.set_xlim(0, 40); ax.set_ylim(0, 40); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(F, 'fig_p4_pareto.png'), dpi=200)
pd.DataFrame(rows).pivot(index='HOF_budget_pct', columns='method', values='min_PP_rate_pct').round(2).to_csv(os.path.join(R, 'p4_pareto_table.csv'))
print(pd.read_csv(os.path.join(R, 'p4_pareto_table.csv')))
