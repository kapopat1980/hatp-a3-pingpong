"""Sensitivity analysis (no re-tuning): Protocol-2 tuned Fixed A3, Adaptive-Hys, HATP-A3 under changed settings.
Seeds 3001-3010, 200 s. Usage: python sens.py [out_csv]"""
import sys, os, json, time, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim as S
from methods import FixedA3, AdaptiveHys, HATP
HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(next(p for p in [os.path.join(HERE, '..', 'results', 'tuned_params_p2.json'), os.path.join(HERE, 'tuned_params_p2.json')] if os.path.exists(p))))
for v in P.values():
    for k, x in list(v.items()):
        if isinstance(x, list): v[k] = tuple(x)
M = {'Fixed A3': (FixedA3, P['Fixed A3']), 'Adaptive-Hys': (AdaptiveHys, P['Adaptive-Hys']), 'HATP-A3': (HATP, P['HATP-A3'])}
SET = [('baseline', 'none', 0)] + [('T_PP', 'T_PP', v) for v in (1.0, 3.0, 10.0)] + [('MEAS_STD', 'MEAS_STD', v) for v in (1.0, 4.0)] + \
      [('SH_STD', 'SH_STD', v) for v in (6.0, 10.0)] + [('L3_A', 'L3_A', v) for v in (0.3, 0.7)] + [('n_ue', 'n_ue', v) for v in (30, 120)] + [('speed_mix', 'speed_mix', 0)]
SEEDS = list(range(3001, 3011))
def job(a):
    name, par, val, m, seed = a; cls, kw = M[m]; n_ue = 60; spd = 30.0
    if par in ('T_PP', 'MEAS_STD', 'SH_STD', 'L3_A'): setattr(S, par, val)   # T_PP here changes the metric window only
    if par == 'n_ue': n_ue = int(val)
    if par == 'speed_mix': spd = [3.0, 10.0, 30.0, 60.0, 90.0][seed % 5]
    r = S.Sim(seed, 200, spd, n_ue=n_ue, t_end=200.0).run(cls(**kw))
    r['J'] = r['PP_per_UEmin'] + 2 * r['HOF_per_UEmin'] + 5 * r['RLF_per_UEmin'] + 0.1 * r['HO_per_UEmin']
    return dict(setting=f'{par}={val}', method=m, seed=seed, **r)
if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else 'sensitivity.csv'
    jobs = [(n, p, v, m, s) for n, p, v in SET for m in M for s in SEEDS]
    t0 = time.time()
    with Pool(os.cpu_count(), maxtasksperchild=1) as pool: rows = pool.map(job, jobs, chunksize=2)
    pd.DataFrame(rows).to_csv(out, index=False); print('done', len(rows), round(time.time() - t0), 's')
