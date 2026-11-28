import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import analysis as A
A.ORDER = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'HATP-A3 w/o history', 'HATP-A3 w/o trend', 'HATP-F', 'HATP-A3']
A.COL.update({'HATP-F': '#ff1493', 'HATP-A3 w/o history': '#e377c2', 'HATP-A3 w/o trend': '#bcbd22'})
A.METRICS = A.METRICS + ['J']; A.LOWER_BETTER['J'] = True
R, Fg = A.R, A.Fg
df = pd.read_csv(os.path.join(R, 'p2_test_main.csv'))
rows = []
for m in A.ORDER:
    d = df[df.method == m]; r = {'method': m, 'n': d.seed.nunique()}
    for k in A.METRICS: r[k] = d[k].mean(); r[k + '_ci'] = A.ci95(d[k])
    rows.append(r)
t = pd.DataFrame(rows); t.to_csv(os.path.join(R, 'p2_summary_main.csv'), index=False)
for ref in ('HATP-A3', 'HATP-F'):
    s = A.sig_table(df, 'p2_main_' + ref, ref=ref)
print(t[['method', 'PP_rate_pct', 'HO_per_UEmin', 'RLF_per_UEmin', 'HOF_rate_pct', 'Thr_Mbps', 'Signalling_per_UEmin', 'J']].round(2).to_string())
s = pd.read_csv(os.path.join(R, 'significance_p2_main_HATP-A3.csv'))
print(s[s.metric.isin(['PP_rate_pct', 'HOF_rate_pct', 'Thr_Mbps', 'J'])][['metric', 'vs', 'rel_change_pct', 'p_holm', 'ref_better']].round(4).to_string())
