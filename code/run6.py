"""Protocol 5: confirmation with FROZEN Protocol-4 configurations (15.35% budget), no retuning, on conditions not used in any tuning:
random-waypoint and Manhattan-grid mobility (200 cells/km2, 30 km/h) and Gauss-Markov at 100 and 400 cells/km2 (30 km/h). Fresh seeds 6001-6030, 300 s.
Usage: python run6.py"""
import sys, os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from sim import Sim
from methods import *
import run as R1
R = R1.R; SEEDS = list(range(6001, 6031))
CL = {'Fixed A3': FixedA3, 'Adaptive-Hys': AdaptiveHys, 'HATP-A3': HATP, 'HATP-R': HATP}
SC = [dict(tag='GM 100/km2', mob='gm', density=100), dict(tag='GM 400/km2', mob='gm', density=400),
      dict(tag='Random waypoint', mob='rwp', density=200), dict(tag='Manhattan grid', mob='manhattan', density=200)]
def _e(a):
    name, kw, sc, seed = a
    r = Sim(seed, sc['density'], 30.0, t_end=300.0, mob=sc['mob']).run(CL[name](**kw)); return dict(method=name, seed=seed, scenario=sc['tag'], **r)
if __name__ == '__main__':
    T = json.load(open(os.path.join(R, 'tuned_params_p4.json'))); jobs = []
    for sc in SC:
        for name in CL:
            kw = {a: (tuple(b) if isinstance(b, list) else b) for a, b in T[f'15.35|{name}'].items()}
            jobs += [(name, kw, sc, s) for s in SEEDS]
    t0 = time.time()
    with Pool(2) as p: rows = p.map(_e, jobs, chunksize=4)
    pd.DataFrame(rows).to_csv(os.path.join(R, 'p5_test.csv'), index=False); print('done', len(rows), round(time.time() - t0), 's', flush=True)
