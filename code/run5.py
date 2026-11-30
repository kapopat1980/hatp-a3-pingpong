"""Protocol 4 (requested after Protocol 3): (a) exhaustive development grid for fixed A3 (hys 0..12 dB in 1 dB steps x 11 TTT values),
(b) HATP-R = HATP-A3 + SINR-based urgency that also lowers the base margin (hys_min), 40 random configurations like the other methods
(rng seed 2027), (c) constrained selection at two budgets declared before any Protocol 4 test: HOF <= 15.35% (the Protocol 3 reference)
and HOF <= 10%, both with RLF <= ref + 0.01, (d) fresh test seeds 5001-5030 at 10/30/60 km/h. Dev scenarios as in Protocols 2 and 3.
Usage: python run5.py tune|select|test"""
import sys, os, json
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from methods import *
import run as R1, run2 as R2, run4 as R4
R = R1.R; TEST = list(range(5001, 5031)); BUD = (15.35, 10.0)
TTTS = [0, 40, 64, 80, 100, 128, 160, 256, 320, 480, 640]

def tune(only=None):
    rng = np.random.default_rng(2027); rows = []
    sp = R2.space(np.random.default_rng(2026))['HATP-F']; r2 = np.random.default_rng(2028)
    for h in sp: h['hys_min'] = float(r2.choice([0, 1, 2]))
    grids = [('Fixed A3', FixedA3, [dict(hys=float(h), ttt=int(t)) for h in range(0, 13) for t in TTTS]), ('HATP-R', HATP, sp)]
    with Pool(2) as pool:
        for name, cls, grid in grids:
            if only and name != only: continue
            R4.CLS[name] = cls
            for i, kw in enumerate(grid):
                rows.append(dict(method=name, idx=i, params=json.dumps(kw), **R4.evalcfg(pool, name, kw)))
                if i % 20 == 0: pd.DataFrame(rows).to_csv(os.path.join(R, 'dev_tuning_p4_partial.csv'), index=False)
            pd.DataFrame(rows).to_csv(os.path.join(R, f'dev_tuning_p4_{name.split()[0].lower()}.csv'), index=False); print(name, 'done', flush=True)

def select():
    ref = json.load(open(os.path.join(R, 'p3_reference.json')))
    d3 = pd.read_csv(os.path.join(R, 'dev_tuning_p3.csv'))
    d = pd.concat([d3[d3.method.isin(['Adaptive-Hys', 'HATP-A3'])], pd.read_csv(os.path.join(R, 'dev_tuning_p4_fixed.csv')), pd.read_csv(os.path.join(R, 'dev_tuning_p4_hatp-r.csv'))])
    out, info = {}, {}
    for h in BUD:
        for name, g in d.groupby('method', sort=False):
            ok = g[(g.HOF_rate_pct <= h) & (g.RLF_per_UEmin <= ref['RLF_per_UEmin'] + 0.01)]
            if len(ok):
                b = ok.loc[ok.PP_rate_pct.idxmin()]; out[f'{h}|{name}'] = json.loads(b.params)
                info[f'{h}|{name}'] = dict(n_feasible=int(len(ok)), PP=float(b.PP_rate_pct), HOF=float(b.HOF_rate_pct), RLF=float(b.RLF_per_UEmin))
    json.dump(out, open(os.path.join(R, 'tuned_params_p4.json'), 'w'), indent=1); json.dump(info, open(os.path.join(R, 'p4_selected_dev.json'), 'w'), indent=1)
    for k, v in info.items(): print(k, v)

def test():
    T = json.load(open(os.path.join(R, 'tuned_params_p4.json')))
    CL = {'Fixed A3': FixedA3, 'Adaptive-Hys': AdaptiveHys, 'HATP-A3': HATP, 'HATP-R': HATP}
    for h in BUD:
        M = {}
        for name, cls in CL.items():
            k = f'{h}|{name}'
            if k in T:
                kw = {a: (tuple(b) if isinstance(b, list) else b) for a, b in T[k].items()}; M[name] = (cls, kw)
        R1.run_grid(f'p4_test_h{int(h)}', M, TEST, [dict(density=200, speed=v) for v in (10.0, 30.0, 60.0)], 300.0)

if __name__ == '__main__': (tune(sys.argv[2]) if sys.argv[1] == 'tune' and len(sys.argv) > 2 else {'tune': tune, 'select': select, 'test': test}[sys.argv[1]]())
