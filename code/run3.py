"""HATP-S: speed-class-conditioned HATP-A3. Budget = 40 random-search evaluations in total (13/13/14 per class), each evaluated at the
class dev speed (10, 30, 60 km/h; dev seeds 1-4, 150 s). Test on fresh seeds 2001+ (same as Protocol 2).
Usage: python run3.py tune|test"""
import sys, os, json, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Sim
from methods import Base, HATP, speed_class
import run as R1, run2
R = R1.R

class HATPS(Base):
    name = "HATP-S"
    def __init__(self, params): self.h = [HATP(**p) for p in params]
    def reset(self, sim):
        for h in self.h: h.reset(sim)
    def on_ho(self, sim, idx, old, new, pp):
        for h in self.h: h.on_ho(sim, idx, old, new, pp)
    def observe(self, sim, a, b, c):
        for h in self.h: h.observe(sim, a, b, c)
    def decide(self, sim, b, Ms, Mb):
        k = speed_class(sim.speed_now); outs = [h.decide(sim, b, Ms, Mb) for h in self.h]
        e = np.select([k == 0, k == 1], [outs[0][0], outs[1][0]], outs[2][0]); t = np.select([k == 0, k == 1], [outs[0][1], outs[1][1]], outs[2][1])
        return e, t

def _ev(a):
    kw, seed, spd = a
    return R1.J(Sim(seed, 200, spd, t_end=150.0).run(HATP(**kw)))

def tune():
    rng = np.random.default_rng(31415); best, log = [], []
    sp = run2.space(rng)['HATP-A3']  # 40 draws from the same space as HATP-A3 in Protocol 2
    groups = [(10.0, sp[:13]), (30.0, sp[13:26]), (60.0, sp[26:40])]
    with Pool(2) as pool:
        for spd, grid in groups:
            bj, bk = 1e9, None
            for kw in grid:
                j = float(np.mean(pool.map(_ev, [(kw, s, spd) for s in run2.DEV])))
                log.append(dict(speed=spd, params=json.dumps(kw), J=j))
                if j < bj: bj, bk = j, kw
            best.append(bk); print(spd, round(bj, 3), bk, flush=True)
    json.dump(best, open(os.path.join(R, 'tuned_params_hatps.json'), 'w'), indent=1); pd.DataFrame(log).to_csv(os.path.join(R, 'dev_tuning_hatps.csv'), index=False)

def test():
    best = json.load(open(os.path.join(R, 'tuned_params_hatps.json'))); M = {'HATP-S': (HATPS, dict(params=best))}
    R1.run_grid('p3_main', M, run2.TEST, [dict(density=200, speed=30.0)], 300.0)
    R1.run_grid('p3_speed', M, run2.SW, [dict(density=200, speed=v) for v in (3.0, 10.0, 30.0, 60.0, 90.0)], 200.0)
    R1.run_grid('p3_density', M, run2.SW, [dict(density=d, speed=30.0) for d in (50, 100, 200, 400)], 200.0)
if __name__ == '__main__': tune() if sys.argv[1] == 'tune' else test()
