"""Composite-cost weight sensitivity from existing Protocol-2 test results (no new simulation)."""
import os, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
d = pd.concat([pd.read_csv(os.path.join(R, f)) for f in ('p2_test_main.csv', 'p2_dqn_main.csv')])
W = {'Default (1,2,5,0.1)': (1, 2, 5, 0.1), 'Ping-pong only (1,0,0,0)': (1, 0, 0, 0), 'Equal failures (1,1,1,0.1)': (1, 1, 1, 0.1), 'Failure-heavy (1,5,10,0.1)': (1, 5, 10, 0.1),
     'Signalling-heavy (1,2,5,0.5)': (1, 2, 5, 0.5), 'Ping-pong-heavy (3,1,2,0.1)': (3, 1, 2, 0.1), 'Handover count only (0,0,0,1)': (0, 0, 0, 1), 'Failures only (0,1,5,0)': (0, 1, 5, 0)}
M = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'DQN HCP', 'HATP-A3']
rows = []
for nm, (a, b, c, e) in W.items():
    d['Jw'] = a * d.PP_per_UEmin + b * d.HOF_per_UEmin + c * d.RLF_per_UEmin + e * d.HO_per_UEmin
    mu = d[d.method.isin(M)].groupby('method').Jw.mean()
    x = d[d.method == 'HATP-A3'].sort_values('seed').Jw.values; y = d[d.method == 'Fixed A3'].sort_values('seed').Jw.values
    p = stats.wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
    rk = int(mu.rank().loc['HATP-A3'])
    rows.append(dict(weights=nm, **{m: mu[m] for m in M}, rank_HATP=rk, best=mu.idxmin(), p_HATP_vs_Fixed=p))
out = pd.DataFrame(rows); out.to_csv(os.path.join(R, 'weights_sensitivity.csv'), index=False)
pd.set_option('display.width', 250); print(out.round(2).to_string())
