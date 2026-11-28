import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run2, run as R1
from dqn import DQNHCP
w = dict(np.load(os.path.join(R1.R, 'dqn_weights.npz'))); M = {'DQN HCP': (DQNHCP, dict(weights=w))}
R1.run_grid('p2_dqn_main', M, run2.TEST, [dict(density=200, speed=30.0)], 300.0)
R1.run_grid('p2_dqn_speed', M, run2.SW, [dict(density=200, speed=v) for v in (3.0, 10.0, 30.0, 60.0, 90.0)], 200.0)
R1.run_grid('p2_dqn_density', M, run2.SW, [dict(density=d, speed=30.0) for d in (50, 100, 200, 400)], 200.0)
