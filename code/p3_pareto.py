import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), '..', 'results'); F = os.path.join(os.path.dirname(__file__), '..', 'figures')
d = pd.read_csv(os.path.join(R, 'dev_tuning_p3.csv')); ref = json.load(open(os.path.join(R, 'p3_reference.json')))
d = d[d.RLF_per_UEmin <= ref['RLF_per_UEmin'] + 0.01]
def front(g):
    g = g.sort_values('HOF_rate_pct'); best = 1e9; out = []
    for _, r in g.iterrows():
        if r.PP_rate_pct < best: best = r.PP_rate_pct; out.append(r)
    return pd.DataFrame(out)
fig, ax = plt.subplots(figsize=(6.2, 4.2)); rows = []
for name, c in [('Fixed A3', 'C0'), ('Adaptive-Hys', 'C2'), ('Adaptive-TTT', 'C1'), ('HATP-A3', 'C3')]:
    g = d[d.method == name]; ax.scatter(g.HOF_rate_pct, g.PP_rate_pct, s=10, c=c, alpha=.35)
    f = front(g); ax.step(f.HOF_rate_pct, f.PP_rate_pct, where='post', c=c, label=name)
    for h in (8, 10, 12, 15.35, 20, 25):
        ok = g[g.HOF_rate_pct <= h]; rows.append(dict(method=name, HOF_budget_pct=h, min_PP_rate_pct=ok.PP_rate_pct.min() if len(ok) else np.nan))
ax.axvline(ref['HOF_rate_pct'], ls=':', c='k', lw=.8); ax.set_xlabel('HOF rate (%) , dev multi-speed'); ax.set_ylabel('Ping-pong rate (%)')
ax.set_xlim(0, 40); ax.set_ylim(0, 40); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(F, 'fig_p3_pareto.png'), dpi=200)
t = pd.DataFrame(rows).pivot(index='HOF_budget_pct', columns='method', values='min_PP_rate_pct').round(2); t.to_csv(os.path.join(R, 'p3_pareto_table.csv')); print(t)
