"""Protocol 7: re-tuning in the independent simulator (sim2.py). Every method is tuned on development seeds 7101-7103 (100 s runs, 200 cells/km2, 30 km/h)
with its own search space, then tested once on fresh seeds 7001-7030 (300 s). Selection rule fixed before any test run: reference = fixed A3 with the lowest dev J;
for every method pick the configuration with the lowest dev ping-pong rate subject to HOF <= reference HOF and RLF <= reference RLF + 0.01.
Search sizes: fixed A3 104 (13 hys x 8 TTT), Adaptive-Hys 21, HATP-A3 40 and HATP-R 40 random (same samplers as Protocols 2 and 4).
Usage: python run8.py tune|select|test"""
import sys, os, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from sim2 import Sim2
from methods import *
import run as R1, run2 as R2
SPD = float(os.environ.get('SPEED', 30)); SUF = '' if SPD == 30 else f'_v{int(SPD)}'
R = R1.R; DEV = [7101, 7102, 7103]; TEST = list(range(7001, 7031))
CLS = {'Fixed A3': FixedA3, 'Adaptive-Hys': AdaptiveHys, 'HATP-A3': HATP, 'HATP-R': HATP}
TT = [0, 64, 128, 160, 256, 320, 480, 640]
def _e(a):
    name, kw, seed, tend = a
    k = {x: (tuple(y) if isinstance(y, list) else y) for x, y in kw.items()}
    return Sim2(seed, 200, SPD, t_end=tend).run(CLS[name](**k))
def grids():
    sp = R2.space(np.random.default_rng(2026)); sr = R2.space(np.random.default_rng(2026))['HATP-F']; r2 = np.random.default_rng(2028)
    for h in sr: h['hys_min'] = float(r2.choice([0, 1, 2]))
    ah = [dict(hys=(float(h), 0.6 * h, 0.4 * h), ttt=int(t)) for h in (2, 3, 4, 5, 6, 8, 10) for t in (0, 64, 160)]
    return {'Fixed A3': [dict(hys=float(h), ttt=int(t)) for h in range(13) for t in TT], 'Adaptive-Hys': ah, 'HATP-A3': sp['HATP-A3'], 'HATP-R': sr}
def tune():
    G = grids(); out = os.path.join(R, f'dev_tuning_p7{SUF}.csv'); done = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame(); rows = done.to_dict('records')
    have = {(r['method'], r['idx']) for r in rows}
    with Pool(2) as pool:
        for name, grid in G.items():
            for i, kw in enumerate(grid):
                if (name, i) in have: continue
                res = pool.map(_e, [(name, kw, s, 100.0) for s in DEV])
                rows.append(dict(method=name, idx=i, params=json.dumps(kw), **{k: float(np.mean([r[k] for r in res])) for k in res[0]}))
                if i % 10 == 0: pd.DataFrame(rows).to_csv(out, index=False)
            pd.DataFrame(rows).to_csv(out, index=False); print(name, 'done', flush=True)
def select():
    d = pd.read_csv(os.path.join(R, f'dev_tuning_p7{SUF}.csv'))
    d['J'] = d.PP_per_UEmin + 2 * d.HOF_per_UEmin + 5 * d.RLF_per_UEmin + 0.1 * d.HO_per_UEmin
    f = d[d.method == 'Fixed A3']; ref = f.loc[f.J.idxmin()]
    out, info = {}, dict(reference=dict(HOF=float(ref.HOF_rate_pct), RLF=float(ref.RLF_per_UEmin), PP=float(ref.PP_rate_pct), J=float(ref.J), params=ref.params))
    for name, g in d.groupby('method', sort=False):
        ok = g[(g.HOF_rate_pct <= ref.HOF_rate_pct + 1e-9) & (g.RLF_per_UEmin <= ref.RLF_per_UEmin + 0.01)]
        if len(ok):
            b = ok.loc[ok.PP_rate_pct.idxmin()]; out[name] = json.loads(b.params)
            info[name] = dict(n_feasible=int(len(ok)), PP=float(b.PP_rate_pct), HOF=float(b.HOF_rate_pct), RLF=float(b.RLF_per_UEmin))
    json.dump(out, open(os.path.join(R, f'tuned_params_p7{SUF}.json'), 'w'), indent=1); json.dump(info, open(os.path.join(R, f'p7_selected_dev{SUF}.json'), 'w'), indent=1)
    for k, v in info.items(): print(k, v)
def test():
    T = json.load(open(os.path.join(R, f'tuned_params_p7{SUF}.json'))); jobs = [(n, kw, s, 300.0) for n, kw in T.items() for s in TEST]
    with Pool(2) as p: res = p.map(_e, jobs, chunksize=2)
    pd.DataFrame([dict(method=j[0], seed=j[2], scenario=f'200/km2, {int(SPD)} km/h (retuned)', **r) for j, r in zip(jobs, res)]).to_csv(os.path.join(R, f'p7_test{SUF}.csv'), index=False); print('test done', flush=True)
if __name__ == '__main__': {'tune': tune, 'select': select, 'test': test}[sys.argv[1]]()
