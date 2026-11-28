"""Open-loop replay of a real drive-test log (Zenodo record 19463551, gnb_side.csv) through the same decision methods.
RSRP[dBm] = index - 156 (3GPP NR mapping). Two cells (PCI 1, 4). Per-cell series are built from the serving and neighbour columns,
linearly interpolated to a 0.1 s grid where an observation lies within STALE seconds, otherwise set to FLOOR dBm; same L3 filter as the simulator.
Open loop: the logged serving cell does not react to simulated handovers (both cells' RSRP are taken from the log). Segments split at gaps > 5 s."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import DT, T_PP, L3_A
from methods import FixedA3, HATP
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results'); D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'realdata')
STALE_DEF, FLOOR_DEF = 2.0, -125.0
CELLS = {1: 0, 4: 1}

def load():
    g = pd.read_csv(os.path.join(D, 'gnb_side.csv'), parse_dates=['timestamp']); g['t'] = (g.timestamp - g.timestamp.iloc[0]).dt.total_seconds()
    g['sr'] = g.serving_rsrp - 156.0; g['nr'] = g.neighbor_rsrp - 156.0
    seg = (g.t.diff() > 5).cumsum(); g['seg'] = seg
    return g

class Fake:
    W = 6; U = 1
    def margin_hist(self, b): return self.Fhist[:, 0, b] - self.Fhist[:, 0, self.serving]

def series(gs, stale, floor, grid):
    out = np.full((len(grid), 2), floor)
    for pci, c in CELLS.items():
        o = pd.concat([gs.loc[gs.current_pci == pci, ['t', 'sr']].rename(columns={'sr': 'v'}), gs.loc[gs.neighbor_pci == pci, ['t', 'nr']].rename(columns={'nr': 'v'})]).dropna().sort_values('t')
        if len(o) == 0: continue
        to, vo = o.t.values, o.v.values
        v = np.interp(grid, to, vo); nd = np.abs(grid[:, None] - to[None, :]).min(1)
        out[:, c] = np.where(nd <= stale, v, floor)
    return out

def replay(make, gs, stale=STALE_DEF, floor=FLOOR_DEF):
    t0, t1 = gs.t.min(), gs.t.max(); grid = np.arange(t0, t1, DT); M = series(gs, stale, floor, grid)
    s = Fake(); m = make(); s.speed_now = np.array([8.0]); m.reset(s)      # speed_now unused by Fixed A3 / HATP
    s.serving = np.array([CELLS[int(gs.current_pci.iloc[0])]]); s.prev_cell = np.array([-1]); s.t_left = np.array([-1e9]); s.last_ho_t = np.array([-1e9])
    F = M[0:1].copy(); s.Fhist = np.repeat(F[None], s.W, axis=0); tgt = np.array([-1]); timer = np.zeros(1)
    hos, pps, deficit, weak, valid = 0, 0, 0.0, 0, 0; ar = np.arange(1); ho_t = []
    for k, meas in enumerate(M):
        s.t = grid[k] - t0
        F = L3_A * F + (1 - L3_A) * meas[None]; s.Fhist = np.roll(s.Fhist, -1, 0); s.Fhist[-1] = F
        sv = s.serving; b = 1 - sv; Ms, Mb = F[ar, sv], F[ar, b]
        enter, ttt = m.decide(s, b, Ms, Mb)
        same = (tgt == b) & enter; timer = np.where(same, timer + DT, 0.0); newc = enter & ~same; tgt = np.where(enter, b, -1); timer = np.where(newc, 0.0, timer)
        if (enter & (timer * 1000.0 >= ttt - 1e-9)).any():
            new = b.copy(); old = s.serving.copy(); pp = (new == s.prev_cell) & ((s.t - s.t_left) <= T_PP)
            hos += 1; pps += int(pp.sum()); ho_t.append(s.t); s.prev_cell = old; s.t_left = np.array([s.t]); s.last_ho_t = np.array([s.t]); s.serving = new
            m.on_ho(s, np.array([0]), old, new, pp); tgt[:] = -1; timer[:] = 0
        if (meas > floor + 1e-6).all():                       # both cells observed: quality metrics
            valid += 1; best = meas.max(); cur = meas[s.serving[0]]; deficit += best - cur; weak += (best - cur) > 3.0
    return dict(HO=hos, PP=pps, deficit_db=deficit / max(valid, 1), weak_pct=100 * weak / max(valid, 1), n_valid=valid, ho_t=ho_t)

def logged(gs):
    hos = pps = 0
    for _, g in gs.groupby('seg'):
        p = g.current_pci.values; t = g.t.values; prev, tl = None, -1e9; cur = p[0]
        for i in range(1, len(p)):
            if p[i] != cur:
                hos += 1; pps += int(prev == p[i] and t[i] - tl <= T_PP); prev, tl, cur = cur, t[i], p[i]
    return hos, pps

if __name__ == '__main__':
    g = load(); T = json.load(open(os.path.join(R, 'tuned_params_p2.json')))
    for v in T.values():
        for k, x in list(v.items()):
            if isinstance(x, list): v[k] = tuple(x)
    pol = {'Fixed A3 (0 dB, 0 ms; hindsight reference)': lambda: FixedA3(hys=0.0, ttt=0), 'Fixed A3 (3 dB, 160 ms; typical, untuned)': lambda: FixedA3(hys=3.0, ttt=160),
           'Fixed A3 (Protocol-2 tuned)': lambda: FixedA3(**T['Fixed A3']), 'HATP-A3 w/o history (Protocol-2 params)': lambda: HATP(**{**T['HATP-A3'], 'use_hist': False}), 'HATP-A3 (Protocol-2 params)': lambda: HATP(**T['HATP-A3'])}
    rows = []; lh, lp = logged(g)
    dur = sum(gs.t.max() - gs.t.min() for _, gs in g.groupby('seg'))
    rows.append(dict(setting='default', policy='Logged network behaviour', HO=lh, PP=lp, deficit_db=np.nan, weak_pct=np.nan))
    for stale, floor in [(2.0, -125.0), (3.0, -140.0), (1.0, -125.0)]:
        for n, mk in pol.items():
            tot = dict(HO=0, PP=0, d=0.0, w=0.0, nv=0)
            for _, gs in g.groupby('seg'):
                if gs.t.max() - gs.t.min() < 2: continue
                r = replay(mk, gs.reset_index(drop=True), stale, floor); tot['HO'] += r['HO']; tot['PP'] += r['PP']; tot['d'] += r['deficit_db'] * r['n_valid']; tot['w'] += r['weak_pct'] * r['n_valid']; tot['nv'] += r['n_valid']
            rows.append(dict(setting=f'stale={stale}s,floor={floor:.0f}dBm', policy=n, HO=tot['HO'], PP=tot['PP'], deficit_db=tot['d'] / max(tot['nv'], 1), weak_pct=tot['w'] / max(tot['nv'], 1), n_valid=tot['nv']))
    out = pd.DataFrame(rows); out['duration_s'] = dur; out.to_csv(os.path.join(R, 'real_replay.csv'), index=False)
    pd.set_option('display.width', 250); print(out.round(2).to_string())
