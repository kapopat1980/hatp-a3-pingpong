"""Protocol 2 (after reviewing protocol-1 results): equal tuning budget for all tuned methods (40 random-search
evaluations each), tuned on a MULTI-SPEED dev objective (10, 30, 60 km/h at 200 cells/km2; dev seeds 1-4, 150 s),
plus the failure-aware variant HATP-F. Fresh test seeds 2001+ (protocol-1 test seeds 1001+ are not reused).
Usage: python run2.py tune|test|sweep"""
import sys, os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from sim import Sim, TTT_SET
from methods import *
import run as R1

R = R1.R; DEV = [1, 2, 3, 4]; DEV_T = 150.0; DEV_SPEEDS = (10.0, 30.0, 60.0); NB = 40
TEST = list(range(2001, 2031)); SW = list(range(2001, 2021))
J = R1.J

def _ev(a):
    cls, kw, seed, spd = a
    r = Sim(seed, 200, spd, t_end=DEV_T).run(cls(**kw)); return J(r)

def space(rng):
    ttts = [0, 40, 64, 80, 100, 128, 160, 256, 320, 480, 640, 1024]; hy = np.arange(0.5, 12.5, 0.5)
    ch = lambda x: float(rng.choice(x)); ci = lambda x: int(rng.choice(x))
    out = {k: [] for k in ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'HATP-A3', 'HATP-F']}
    for _ in range(NB):
        out['Fixed A3'].append(dict(hys=ch(np.arange(0, 12.5, 0.5)), ttt=ci(TTT_SET)))
        out['Adaptive-TTT'].append(dict(hys=ch(np.arange(0, 12.5, 0.5)), ttt=tuple(sorted(rng.choice(ttts, 3).tolist(), reverse=True))))
        out['Adaptive-Hys'].append(dict(hys=tuple(sorted(rng.choice(hy, 3).tolist(), reverse=True)), ttt=ci(TTT_SET)))
        out['Load-aware'].append(dict(hm_max=ch(hy), t_th=ch([0, 0.5, 1, 2])))
        h = dict(hys0=ch([2, 3, 4, 5, 6, 7]), kappa=ch([1, 2, 4, 6, 8, 10, 12]), hmax=ch([8, 12, 15, 18, 24]), tau=ch([15, 30, 60, 90]),
                 H=ci([2, 3, 5, 8]), delta=ch([0, 1, 2]), c=ch([0, 1, 2, 3, 4]), ttt_lo=ci([40, 64, 100, 160]),
                 ttt_hi=ci([256, 320, 480, 640, 1024]), th_hi=ch([-94, -98, -102]))
        out['HATP-A3'].append(h); out['HATP-F'].append({**h, 'sinr_hi': ch([0, 3, 6, 9])})
    return out

CLS = {'Fixed A3': FixedA3, 'Adaptive-TTT': AdaptiveTTT, 'Adaptive-Hys': AdaptiveHys, 'Load-aware': LoadAware, 'HATP-A3': HATP, 'HATP-F': HATP}

def tune():
    sp = space(np.random.default_rng(2026)); best, log = {}, []
    with Pool(2) as pool:
        for name, grid in sp.items():
            bj = 1e9
            for kw in grid:
                js = pool.map(_ev, [(CLS[name], kw, s, v) for v in DEV_SPEEDS for s in DEV])
                j = float(np.mean(js)); log.append(dict(method=name, params=json.dumps(kw, default=str), J_multi=j))
                if j < bj: bj, best[name] = j, kw
            print(name, round(bj, 3), best[name], flush=True)
            pd.DataFrame(log).to_csv(os.path.join(R, 'dev_tuning_p2.csv'), index=False)
            json.dump(best, open(os.path.join(R, 'tuned_params_p2.json'), 'w'), indent=1, default=str)

def methods():
    T = json.load(open(os.path.join(R, 'tuned_params_p2.json')))
    for v in T.values():
        for k, x in list(v.items()):
            if isinstance(x, list): v[k] = tuple(x)
    Q = np.load(os.path.join(R, 'qtable.npy'))
    return {'Fixed A3': (FixedA3, T['Fixed A3']), 'Adaptive-TTT': (AdaptiveTTT, T['Adaptive-TTT']), 'Adaptive-Hys': (AdaptiveHys, T['Adaptive-Hys']),
            'Load-aware': (LoadAware, T['Load-aware']), 'Fuzzy (FLDHDT)': (Fuzzy, {}), 'Q-learning HCP': (QLearn, dict(Q=Q, eps=0.0)),
            'HATP-A3': (HATP, T['HATP-A3']), 'HATP-F': (HATP, T['HATP-F']),
            'HATP-A3 w/o history': (HATP, {**T['HATP-A3'], 'use_hist': False}), 'HATP-A3 w/o trend': (HATP, {**T['HATP-A3'], 'use_trend': False})}

if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'tune': tune()
    else:
        M = methods()
        if st == 'test':
            R1.run_grid('p2_test_main', M, TEST, [dict(density=200, speed=30.0)], 300.0)
        elif st == 'sweep':
            sub = {k: M[k] for k in ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'HATP-A3', 'HATP-F']}
            R1.run_grid('p2_test_speed', sub, SW, [dict(density=200, speed=v) for v in (3.0, 10.0, 30.0, 60.0, 90.0)], 200.0)
            R1.run_grid('p2_test_density', sub, SW, [dict(density=d, speed=30.0) for d in (50, 100, 200, 400)], 200.0)
