"""Train the DQN baseline on TRAIN seeds (101+), pick the checkpoint with the best dev J (dev seeds 1-4, speeds 10/30/60),
save dqn_weights.npz. Usage: python train_dqn.py [episodes] [out_dir]   (default 80 episodes)"""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import Sim
from dqn import DQNHCP, Net, Buf
J = lambda r: r['PP_per_UEmin'] + 2 * r['HOF_per_UEmin'] + 5 * r['RLF_per_UEmin'] + 0.1 * r['HO_per_UEmin']
EP = int(sys.argv[1]) if len(sys.argv) > 1 else 80; OUT = sys.argv[2] if len(sys.argv) > 2 else '.'
T_TRAIN = 200.0; SPEEDS = (10.0, 30.0, 60.0); DEV = [1, 2, 3, 4]

def dev_J(net):
    w = net.p; js = []
    for v in SPEEDS:
        for s in DEV: js.append(J(Sim(s, 200, v, t_end=150.0).run(DQNHCP(weights=w))))
    return float(np.mean(js))

net, tnet, buf = Net(seed=0), Net(seed=0), Buf(); tnet.copy_from(net)
best, log = 1e9, []
t0 = time.time()
for ep in range(EP):
    eps = max(0.05, 0.5 * (1 - ep / (0.7 * EP))); v = SPEEDS[ep % 3]; seed = 101 + ep
    ag = DQNHCP(eps=eps, train=True, seed=ep, buf=buf, net=net, tnet=tnet); r = Sim(seed, 200, v, t_end=T_TRAIN).run(ag)
    msg = dict(ep=ep, eps=round(eps, 2), speed=v, J_train=round(J(r), 2), loss=round(float(np.mean(ag.losses[-200:])) if ag.losses else 0, 4), t=round(time.time() - t0))
    if ep % 5 == 4 or ep == EP - 1:
        dj = dev_J(net); msg['J_dev'] = round(dj, 3)
        if dj < best: best = dj; np.savez(os.path.join(OUT, 'dqn_weights.npz'), **net.p); msg['saved'] = True
    log.append(msg); print(msg, flush=True)
import json; json.dump(log, open(os.path.join(OUT, 'dqn_train_log.json'), 'w'))
print('best dev J', best)
