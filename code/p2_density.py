import sys; sys.path.insert(0, '.')
import run2, run as R1
M = run2.methods()
sub = {k: M[k] for k in ['Fixed A3','Adaptive-TTT','Adaptive-Hys','Load-aware','Fuzzy (FLDHDT)','Q-learning HCP','HATP-A3','HATP-F']}
R1.run_grid('p2_test_density', sub, run2.SW, [dict(density=d, speed=30.0) for d in (50,100,200,400)], 200.0)
