"""Experiment runner. Stages: tune (dev seeds only) | test (30 untouched seeds) | sweep.
Usage: python run.py tune|test|sweep"""
import sys, os, json, itertools, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from sim import Sim
from methods import *

R = os.path.join(os.path.dirname(__file__), '..', 'results')
DEV_SEEDS = list(range(1, 7)); DEV_T = 200.0
QL_TRAIN = list(range(101, 131))
TEST_SEEDS = list(range(1001, 1031)); SWEEP_SEEDS = list(range(1001, 1021))
J = lambda r: r['PP_per_UEmin'] + 2 * r['HOF_per_UEmin'] + 5 * r['RLF_per_UEmin'] + 0.1 * r['HO_per_UEmin']

def _eval(args):
    cls, kw, seed, density, speed, t_end = args
    m = cls(**kw)
    r = Sim(seed, density, speed, t_end=t_end).run(m)
    r['J'] = J(r)
    return r

def dev_score(pool, cls, kw):
    rs = pool.map(_eval, [(cls, kw, s, 200, 30.0, DEV_T) for s in DEV_SEEDS])
    return float(np.mean([r['J'] for r in rs])), {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}

def tune():
    rng = np.random.default_rng(12345)
    out, best = [], {}
    with Pool(2) as pool:
        spaces = {
          'Fixed A3': (FixedA3, [dict(hys=h, ttt=t) for h in (1, 2, 3, 4, 5, 6) for t in (80, 160, 320, 480)]),
          'Adaptive-TTT': (AdaptiveTTT, [dict(hys=h, ttt=t) for h in (2, 3, 4, 6) for t in ((480, 256, 128), (320, 160, 80), (320, 160, 128), (256, 160, 100))]),
          'Adaptive-Hys': (AdaptiveHys, [dict(hys=hh, ttt=t) for hh in ((4, 3, 2), (5, 4, 3), (6, 4, 3), (6, 5, 4), (3, 2, 1.5)) for t in (80, 160, 320, 480)]),
          'Load-aware': (LoadAware, [dict(hm_max=h, t_th=t) for h in (3, 6, 9, 12) for t in (0.0, 1.0, 2.0)]),
        }
        hs = []
        for _ in range(40):
            hs.append(dict(hys0=float(rng.choice([2, 3, 4])), kappa=float(rng.choice([1, 2, 3, 4, 6])), hmax=float(rng.choice([7, 9, 12])),
                           tau=float(rng.choice([15, 30, 60])), H=int(rng.choice([3, 5, 8])), delta=float(rng.choice([0, 1, 2])),
                           c=float(rng.choice([0, 1, 2, 3])), ttt_lo=int(rng.choice([64, 100, 160])), ttt_hi=int(rng.choice([256, 320, 480])),
                           th_hi=float(rng.choice([-98, -102, -106]))))
        spaces['HATP-A3'] = (HATP, hs)
        for name, (cls, grid) in spaces.items():
            bj, bkw = 1e9, None
            for kw in grid:
                j, mean = dev_score(pool, cls, kw)
                out.append(dict(method=name, params=json.dumps(kw, default=str), J=j, **{k: v for k, v in mean.items() if k != 'J'}))
                if j < bj: bj, bkw = j, kw
            best[name] = bkw
            print(name, 'best J', round(bj, 3), bkw, flush=True)
            pd.DataFrame(out).to_csv(os.path.join(R, 'dev_tuning_log.csv'), index=False)
        # fuzzy: no tuning (paper-specified)
        j, _ = dev_score(pool, Fuzzy, {}); print('Fuzzy dev J', round(j, 3))
        # Q-learning: offline training on separate training seeds, then dev check
        Q = None; rng2 = 0
        for ep, s in enumerate(QL_TRAIN):
            eps = max(0.05, 0.4 * (1 - ep / len(QL_TRAIN)))
            ql = QLearn(Q=Q, eps=eps, seed=ep)
            Sim(s, 200, 30.0, t_end=DEV_T).run(ql); Q = ql.Q
        np.save(os.path.join(R, 'qtable.npy'), Q)
        j, _ = dev_score(pool, QLearn, dict(Q=Q, eps=0.0)); print('QL dev J', round(j, 3))
    json.dump({k: v for k, v in best.items()}, open(os.path.join(R, 'tuned_params.json'), 'w'), indent=1, default=str)


def tune2():
    """Second dev-seed round with extended ranges (round 1 optima sat on grid edges). Keeps the better of both rounds."""
    import ast
    log = pd.read_csv(os.path.join(R, 'dev_tuning_log.csv'))
    tuned = json.load(open(os.path.join(R, 'tuned_params.json')))
    bestJ = {m: log[log.method == m].J.min() for m in tuned}
    rng = np.random.default_rng(777)
    hs = []
    for _ in range(40):
        hs.append(dict(hys0=float(rng.choice([3, 4, 5, 6])), kappa=float(rng.choice([4, 6, 8, 10])), hmax=float(rng.choice([12, 15, 18])),
                       tau=float(rng.choice([15, 30, 60])), H=int(rng.choice([2, 3, 5])), delta=float(rng.choice([0, 1, 2])),
                       c=float(rng.choice([1, 2, 3, 4])), ttt_lo=int(rng.choice([40, 64, 100])), ttt_hi=int(rng.choice([480, 640, 1024])),
                       th_hi=float(rng.choice([-94, -98, -102]))))
    spaces = {
      'Fixed A3': (FixedA3, [dict(hys=h, ttt=t) for h in (5, 6, 7, 8, 10, 12) for t in (0, 40, 80, 160)]),
      'Adaptive-TTT': (AdaptiveTTT, [dict(hys=h, ttt=t) for h in (6, 8, 10) for t in ((256, 160, 100), (256, 128, 64), (160, 100, 64), (480, 256, 128))]),
      'Adaptive-Hys': (AdaptiveHys, [dict(hys=hh, ttt=t) for hh in ((8, 6, 5), (8, 7, 6), (10, 8, 6), (7, 6, 5)) for t in (0, 40, 80, 160)]),
      'Load-aware': (LoadAware, [dict(hm_max=h, t_th=0.0) for h in (0.5, 1, 1.5, 2, 2.5, 4)]),
      'HATP-A3': (HATP, hs)}
    out = []
    with Pool(2) as pool:
        for name, (cls, grid) in spaces.items():
            bj, bkw = bestJ[name], tuned[name]
            for kw in grid:
                j, mean = dev_score(pool, cls, kw)
                out.append(dict(method=name, params=json.dumps(kw, default=str), J=j, round=2, **{k: v for k, v in mean.items() if k != 'J'}))
                if j < bj: bj, bkw = j, kw
            tuned[name] = bkw; print(name, 'best J after round 2', round(bj, 3), bkw, flush=True)
            pd.DataFrame(out).to_csv(os.path.join(R, 'dev_tuning_log_round2.csv'), index=False)
    json.dump(tuned, open(os.path.join(R, 'tuned_params.json'), 'w'), indent=1, default=str)

def load_methods():
    tuned = json.load(open(os.path.join(R, 'tuned_params.json')))
    for k, v in tuned.items():
        for kk, vv in list(v.items()):
            if isinstance(vv, list): v[kk] = tuple(vv)
    Q = np.load(os.path.join(R, 'qtable.npy'))
    return tuned, Q

def build(tuned, Q):
    T = tuned
    return {
        'Fixed A3': (FixedA3, T['Fixed A3']), 'Adaptive-TTT': (AdaptiveTTT, T['Adaptive-TTT']),
        'Adaptive-Hys': (AdaptiveHys, T['Adaptive-Hys']), 'Load-aware': (LoadAware, T['Load-aware']),
        'Fuzzy (FLDHDT)': (Fuzzy, {}), 'Q-learning HCP': (QLearn, dict(Q=Q, eps=0.0)),
        'HATP-A3': (HATP, T['HATP-A3']),
        'HATP w/o history': (HATP, {**T['HATP-A3'], 'use_hist': False}),
        'HATP w/o trend': (HATP, {**T['HATP-A3'], 'use_trend': False}),
        'HATP w/o urgency': (HATP, {**T['HATP-A3'], 'use_urg': False}),
    }

def run_grid(tag, methods, seeds, scen, t_end=300.0):
    jobs, keys = [], []
    for sc in scen:
        for name, (cls, kw) in methods.items():
            for s in seeds:
                jobs.append((cls, kw, s, sc['density'], sc['speed'], t_end)); keys.append((name, s, sc))
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(_eval, jobs, chunksize=4)
    rows = [dict(method=n, seed=s, density=sc['density'], speed_kmh=sc['speed'], **r) for (n, s, sc), r in zip(keys, res)]
    pd.DataFrame(rows).to_csv(os.path.join(R, f'{tag}.csv'), index=False)
    print(tag, 'done', len(rows), 'runs', round(time.time() - t0), 's', flush=True)

if __name__ == '__main__':
    st = sys.argv[1]
    if st == 'tune': tune()
    elif st == 'tune2': tune2()
    else:
        tuned, Q = load_methods(); M = build(tuned, Q)
        if st == 'test':
            run_grid('test_main', M, TEST_SEEDS, [dict(density=200, speed=30.0)], 300.0)
        elif st == 'sweep':
            sub = {k: M[k] for k in ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'HATP-A3']}
            run_grid('test_speed', sub, SWEEP_SEEDS, [dict(density=200, speed=v) for v in (3.0, 10.0, 30.0, 60.0, 90.0)], 200.0)
            run_grid('test_density', sub, SWEEP_SEEDS, [dict(density=d, speed=30.0) for d in (50, 100, 200, 400)], 200.0)
