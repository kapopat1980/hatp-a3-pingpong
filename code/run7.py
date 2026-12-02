"""Protocol 6: external-validity check in an independently written simulator (sim2.py, different layout, propagation, shadowing,
fading, mobility, interference and link-failure model). FROZEN Protocol-4 configurations (15.35% budget), no retuning.
Fresh seeds 7001-7030, 300 s. Scenarios: 200 cells/km2 at 10, 30, 60 km/h and 400 cells/km2 at 30 km/h.
Usage: python run7.py [scenario_index ...]"""
import sys, os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from sim2 import Sim2
from methods import *
import run as R1
R = R1.R; SEEDS = list(range(7001, 7031))
CL = {'Fixed A3': FixedA3, 'Adaptive-Hys': AdaptiveHys, 'HATP-A3': HATP, 'HATP-R': HATP}
SC = [dict(tag='200/km2, 30 km/h', density=200, v=30.0), dict(tag='200/km2, 10 km/h', density=200, v=10.0),
      dict(tag='200/km2, 60 km/h', density=200, v=60.0), dict(tag='400/km2, 30 km/h', density=400, v=30.0)]
def _e(a):
    name, kw, sc, seed = a
    r = Sim2(seed, sc['density'], sc['v'], t_end=300.0).run(CL[name](**kw)); return dict(method=name, seed=seed, scenario=sc['tag'], **r)
if __name__ == '__main__':
    which = [int(x) for x in sys.argv[1:]] or range(len(SC))
    T = json.load(open(os.path.join(R, 'tuned_params_p4.json')))
    for i in which:
        sc = SC[i]; out = os.path.join(R, f'p6_sc{i}.csv')
        if os.path.exists(out): continue
        jobs = []
        for name in CL:
            kw = {a: (tuple(b) if isinstance(b, list) else b) for a, b in T[f'15.35|{name}'].items()}
            jobs += [(name, kw, sc, s) for s in SEEDS]
        t0 = time.time()
        with Pool(int(os.environ.get('NP', 4))) as p: rows = p.map(_e, jobs, chunksize=2)
        pd.DataFrame(rows).to_csv(out, index=False); print('done', sc['tag'], len(rows), round(time.time() - t0), 's', flush=True)
