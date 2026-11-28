"""Per-decision computation time of each method (decide() only), single process, 60 UEs, 200 cells/km2, 30 km/h, 100 s, seed 1. Reports mean us per UE-decision and
the share of total simulation time. Hardware-dependent; relative values are what matters."""
import os, sys, time, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Sim
import run2, run3
from dqn import DQNHCP
M = run2.methods(); R = run2.R
M['DQN HCP'] = (DQNHCP, dict(weights=dict(np.load(os.path.join(R, 'dqn_weights.npz')))))
M['HATP-S'] = (run3.HATPS, dict(params=json.load(open(os.path.join(R, 'tuned_params_hatps.json')))))
names = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'DQN HCP', 'HATP-A3', 'HATP-S']
rows = []
for n in names:
    cls, kw = M[n]; best = None
    for rep in range(3):
        m = cls(**kw); acc = [0.0, 0]; orig = m.decide
        def timed(sim, b, Ms, Mb, orig=orig, acc=acc):
            t = time.perf_counter(); r = orig(sim, b, Ms, Mb); acc[0] += time.perf_counter() - t; acc[1] += sim.U; return r
        m.decide = timed; t0 = time.perf_counter(); Sim(1, 200, 30.0, t_end=100.0).run(m); tot = time.perf_counter() - t0
        v = (1e6 * acc[0] / acc[1], 100 * acc[0] / tot, tot)
        best = v if best is None or v[0] < best[0] else best
    rows.append(dict(method=n, us_per_UE_decision=best[0], pct_of_sim_time=best[1], sim_seconds=best[2]))
out = pd.DataFrame(rows); out.to_csv(os.path.join(R, 'runtime.csv'), index=False); print(out.round(2).to_string())
