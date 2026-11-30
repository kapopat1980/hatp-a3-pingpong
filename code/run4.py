"""Protocol 3 (constrained tuning, requested after Protocol 2): every tuned method minimises the dev ping-pong rate
SUBJECT TO HOF rate <= HOF_ref and RLF/UE/min <= RLF_ref + 0.01, where the reference is the dev performance of the
Protocol-2 J-tuned fixed A3 (computed here, same dev scenarios). Same 40 random-search configurations per method as
Protocol 2 (rng seed 2026), same multi-speed dev scenarios (10/30/60 km/h, dev seeds 1-4, 150 s). Fresh test seeds 4001-4030.
Usage: python run4.py tune|select|test"""
import sys, os, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from sim import Sim
from methods import *
import run as R1, run2 as R2
R = R1.R; DEV = R2.DEV; DEV_T = R2.DEV_T; SP = R2.DEV_SPEEDS; TEST = list(range(4001, 4031)); CLS = R2.CLS
KEYS = ['PP_rate_pct', 'HOF_rate_pct', 'RLF_per_UEmin', 'HO_per_UEmin', 'Thr_Mbps']

def _ev(a):
    cls, kw, seed, spd = a
    r = Sim(seed, 200, spd, t_end=DEV_T).run(cls(**kw)); return [float(r[k]) for k in KEYS] + [float(R1.J(r))]

def evalcfg(pool, name, kw):
    m = np.mean(pool.map(_ev, [(CLS[name], kw, s, v) for v in SP for s in DEV]), axis=0)
    return dict(zip(KEYS + ['J'], m.tolist()))

def tune():
    sp = R2.space(np.random.default_rng(2026)); rows = []
    P2 = json.load(open(os.path.join(R, 'tuned_params_p2.json')))
    with Pool(2) as pool:
        ref = evalcfg(pool, 'Fixed A3', {k: (tuple(v) if isinstance(v, list) else v) for k, v in P2['Fixed A3'].items()})
        json.dump(ref, open(os.path.join(R, 'p3_reference.json'), 'w'), indent=1); print('ref', ref, flush=True)
        for name, grid in sp.items():
            if name == 'HATP-F': continue
            for i, kw in enumerate(grid):
                rows.append(dict(method=name, idx=i, params=json.dumps(kw, default=str), **evalcfg(pool, name, kw)))
            pd.DataFrame(rows).to_csv(os.path.join(R, 'dev_tuning_p3.csv'), index=False); print(name, 'done', flush=True)

def select():
    d = pd.read_csv(os.path.join(R, 'dev_tuning_p3.csv')); ref = json.load(open(os.path.join(R, 'p3_reference.json')))
    best, info = {}, {}
    for name, g in d.groupby('method', sort=False):
        ok = g[(g.HOF_rate_pct <= ref['HOF_rate_pct']) & (g.RLF_per_UEmin <= ref['RLF_per_UEmin'] + 0.01)]
        if len(ok): b = ok.loc[ok.PP_rate_pct.idxmin()]; feas = True
        else:
            viol = (g.HOF_rate_pct - ref['HOF_rate_pct']).clip(lower=0) + 10 * (g.RLF_per_UEmin - ref['RLF_per_UEmin'] - 0.01).clip(lower=0)
            b = g.loc[viol.idxmin()]; feas = False
        best[name] = json.loads(b.params); info[name] = dict(feasible=feas, n_feasible=int(len(ok)), **{k: float(b[k]) for k in KEYS + ['J']})
    json.dump(best, open(os.path.join(R, 'tuned_params_p3.json'), 'w'), indent=1); json.dump(info, open(os.path.join(R, 'p3_selected_dev.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))

def methods():
    T = json.load(open(os.path.join(R, 'tuned_params_p3.json')))
    for v in T.values():
        for k, x in list(v.items()):
            if isinstance(x, list): v[k] = tuple(x)
    Q = np.load(os.path.join(R, 'qtable.npy'))
    return {'Fixed A3': (FixedA3, T['Fixed A3']), 'Adaptive-TTT': (AdaptiveTTT, T['Adaptive-TTT']), 'Adaptive-Hys': (AdaptiveHys, T['Adaptive-Hys']),
            'Load-aware': (LoadAware, T['Load-aware']), 'Fuzzy (FLDHDT)': (Fuzzy, {}), 'Q-learning HCP': (QLearn, dict(Q=Q, eps=0.0)),
            'HATP-A3': (HATP, T['HATP-A3']), 'HATP-A3 w/o history': (HATP, {**T['HATP-A3'], 'use_hist': False}),
            'HATP-A3 w/o trend': (HATP, {**T['HATP-A3'], 'use_trend': False})}

# ---- low-HOF operating points (budgets declared from the DEV Pareto table before any test run at these budgets) ----
def select_h(h):
    d = pd.read_csv(os.path.join(R, 'dev_tuning_p3.csv')); ref = json.load(open(os.path.join(R, 'p3_reference.json'))); best = {}; info = {}
    for name, g in d.groupby('method', sort=False):
        if name not in ('Fixed A3', 'Adaptive-Hys', 'HATP-A3'): continue
        ok = g[(g.HOF_rate_pct <= h) & (g.RLF_per_UEmin <= ref['RLF_per_UEmin'] + 0.01)]
        if len(ok): b = ok.loc[ok.PP_rate_pct.idxmin()]; best[name] = json.loads(b.params); info[name] = dict(PP=float(b.PP_rate_pct), HOF=float(b.HOF_rate_pct))
    json.dump(best, open(os.path.join(R, f'tuned_params_p3_h{int(h)}.json'), 'w'), indent=1); json.dump(info, open(os.path.join(R, f'p3_selected_dev_h{int(h)}.json'), 'w'), indent=1); print(h, info)

def test_h(h):
    T = json.load(open(os.path.join(R, f'tuned_params_p3_h{int(h)}.json')))
    for v in T.values():
        for k, x in list(v.items()):
            if isinstance(x, list): v[k] = tuple(x)
    M = {'Fixed A3': (FixedA3, T['Fixed A3']), 'Adaptive-Hys': (AdaptiveHys, T['Adaptive-Hys']), 'HATP-A3': (HATP, T['HATP-A3']),
         'HATP-A3 w/o history': (HATP, {**T['HATP-A3'], 'use_hist': False})}
    R1.run_grid(f'p3_test_h{int(h)}', M, TEST, [dict(density=200, speed=v) for v in (10.0, 30.0, 60.0)], 300.0)

def _main():
    st = sys.argv[1]
    if st == 'selh': [select_h(h) for h in (10, 12)]; return
    if st == 'testh': [test_h(h) for h in (10, 12)]; return
    if st == 'tune': tune()
    elif st == 'select': select()
    elif st == 'test': R1.run_grid('p3_test_main', methods(), TEST, [dict(density=200, speed=v) for v in (10.0, 30.0, 60.0)], 300.0)


if __name__ == '__main__': _main()
