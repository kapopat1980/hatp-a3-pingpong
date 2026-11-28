"""NumPy DQN handover-parameter selection (shared network across UEs). Same decision interface as the other methods.
Actions: (Hys, TTT) pairs; state: 7 normalised features; reward as in the Q-learning baseline."""
import numpy as np
from methods import Base
from sim import DT

HYS = [2, 4, 6, 8, 10, 12]; TTTS = [0, 80, 160, 320]
ACTS = [(h, t) for h in HYS for t in TTTS]
NF = 7; PERIOD = 10   # decision every 1 s


class Net:
    def __init__(self, nin=NF, nh=64, nout=len(ACTS), seed=0, p=None):
        r = np.random.default_rng(seed)
        self.p = p or {'W1': r.normal(0, np.sqrt(2 / nin), (nin, nh)), 'b1': np.zeros(nh), 'W2': r.normal(0, np.sqrt(2 / nh), (nh, nh)), 'b2': np.zeros(nh),
                       'W3': r.normal(0, 0.01, (nh, nout)), 'b3': np.zeros(nout)}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}; self.v = {k: np.zeros_like(v) for k, v in self.p.items()}; self.t = 0
    def fwd(self, x, cache=False):
        p = self.p; z1 = x @ p['W1'] + p['b1']; h1 = np.maximum(z1, 0); z2 = h1 @ p['W2'] + p['b2']; h2 = np.maximum(z2, 0); q = h2 @ p['W3'] + p['b3']
        return (q, (x, z1, h1, z2, h2)) if cache else q
    def step(self, x, a, y, lr=1e-3):
        q, (x, z1, h1, z2, h2) = self.fwd(x, True); n = len(x); idx = np.arange(n)
        err = q[idx, a] - y; g = np.clip(err, -1, 1) / n          # Huber gradient
        dq = np.zeros_like(q); dq[idx, a] = g
        gr = {'W3': h2.T @ dq, 'b3': dq.sum(0)}; d2 = (dq @ self.p['W3'].T) * (z2 > 0)
        gr['W2'] = h1.T @ d2; gr['b2'] = d2.sum(0); d1 = (d2 @ self.p['W2'].T) * (z1 > 0); gr['W1'] = x.T @ d1; gr['b1'] = d1.sum(0)
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * gr[k]; self.v[k] = 0.999 * self.v[k] + 0.001 * gr[k] ** 2
            self.p[k] -= lr * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
        return float((err ** 2).mean())
    def copy_from(self, o): self.p = {k: v.copy() for k, v in o.p.items()}


class DQNHCP(Base):
    name = "DQN HCP"
    def __init__(self, weights=None, eps=0.0, train=False, seed=0, gamma=0.9, buf=None, net=None, tnet=None):
        self.net = net or Net(p=None if weights is None else {k: weights[k] for k in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']})
        self.tnet = tnet; self.eps, self.train, self.rng, self.g = eps, train, np.random.default_rng(seed), gamma
        self.buf = buf; self.losses = []
    def reset(self, sim):
        self.act = np.full(sim.U, len(ACTS) // 2); self.k = 0; self.rew = np.zeros(sim.U); self.ps = None
        self.hys = np.array([a[0] for a in ACTS], float); self.ttt = np.array([a[1] for a in ACTS], float)
    def _feat(self, sim, b, Ms, Mb):
        h = sim.margin_hist(b); sl = (h[-1] - h[0]) / (sim.W - 1)
        return np.stack([(Ms + 100) / 20, (Mb - Ms) / 10, sim.speed_now / 25, np.clip((sim.t - sim.last_ho_t) / 10, 0, 1),
                         (b == sim.prev_cell).astype(float), np.clip(sl, -3, 3) / 3, np.clip((sim.t - sim.t_left) / 5, 0, 1)], 1)
    def decide(self, sim, b, Ms, Mb):
        if self.k % PERIOD == 0:
            s = self._feat(sim, b, Ms, Mb)
            if self.train and self.ps is not None:
                self.buf.add(self.ps, self.pa, self.rew, s)
                if self.buf.n > 2000:
                    for _ in range(4):
                        bs, ba, br, bs2 = self.buf.sample(128, self.rng)
                        y = br + self.g * self.tnet.fwd(bs2).max(1); self.losses.append(self.net.step(bs, ba, y))
                    self.nu = getattr(self, 'nu', 0) + 4
                    if self.nu % 200 == 0: self.tnet.copy_from(self.net)
            self.rew = np.zeros(sim.U)
            a = self.net.fwd(s).argmax(1)
            if self.eps > 0: a = np.where(self.rng.random(sim.U) < self.eps, self.rng.integers(0, len(ACTS), sim.U), a)
            self.act = a; self.ps, self.pa = s, a
        self.k += 1
        return (Mb - Ms) > self.hys[self.act], self.ttt[self.act]
    def observe(self, sim, ev_ho, ev_pp, ev_fail): self.rew += -(10 * ev_pp + 20 * ev_fail + 1 * ev_ho)


class Buf:
    def __init__(self, cap=100000):
        self.s = np.zeros((cap, NF)); self.a = np.zeros(cap, int); self.r = np.zeros(cap); self.s2 = np.zeros((cap, NF)); self.cap, self.n, self.i = cap, 0, 0
    def add(self, s, a, r, s2):
        for j in range(len(s)):
            self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i] = s[j], a[j], r[j], s2[j]; self.i = (self.i + 1) % self.cap; self.n = min(self.n + 1, self.cap)
    def sample(self, k, rng):
        i = rng.integers(0, self.n, k); return self.s[i], self.a[i], self.r[i], self.s2[i]
