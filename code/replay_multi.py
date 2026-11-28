"""Open-loop multi-cell replay of drive-test logs. Input CSV columns: operator, channel_number, timestamp, latitude, longitude, pci, rsrp_dbm.
A 'run' = one (operator, channel, day) block split at gaps > GAP s; runs with < MIN_S seconds or < 2 cells are skipped. Same rules as replay.py
(interpolate within STALE s else FLOOR, same L3 filter, open loop). Speed (m/s) from GPS if latitude/longitude exist.
Usage: python replay_multi.py <compact.csv[.gz]> [out_prefix=results/real_multi]"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import DT, T_PP, L3_A
from methods import FixedA3, AdaptiveHys, HATP
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
STALE, FLOOR, GAP, MIN_S, MAXC = 2.0, -125.0, 5.0, 60.0, 40

class Fake:
    W = 6; U = 1
    def margin_hist(self, b): return self.Fhist[:, 0, b] - self.Fhist[:, 0, self.serving]

def nearest_dist(grid, to):
    i = np.clip(np.searchsorted(to, grid), 1, len(to) - 1); return np.minimum(np.abs(grid - to[i - 1]), np.abs(grid - to[i]))

def build(run):
    t0, t1 = run.t.min(), run.t.max(); grid = np.arange(t0, t1, DT)
    cnt = run.groupby('pci_key').size().sort_values(ascending=False); keys = cnt.index[:MAXC].tolist()
    M = np.full((len(grid), len(keys)), FLOOR)
    for j, k in enumerate(keys):
        o = run[run.pci_key == k].groupby('t').rsrp_dbm.max().sort_index()
        if len(o) < 3: continue
        to, vo = o.index.values, o.values; M[:, j] = np.where(nearest_dist(grid, to) <= STALE, np.interp(grid, to, vo), FLOOR)
    spd = np.full(len(grid), np.nan)
    if run.latitude.notna().any():
        p = run.dropna(subset=['latitude', 'longitude']).groupby('t')[['latitude', 'longitude']].mean().sort_index()
        if len(p) > 3:
            x = (p.longitude.values - p.longitude.values[0]) * 111320 * np.cos(np.radians(p.latitude.values[0])); y = (p.latitude.values - p.latitude.values[0]) * 110540
            tt = p.index.values; v = np.hypot(np.gradient(x, tt), np.gradient(y, tt)); v = pd.Series(v).rolling(9, center=True, min_periods=1).median().values
            spd = np.interp(grid, tt, np.clip(v, 0, 50))
    return grid, M, spd

def replay(make, grid, M, spd):
    C = M.shape[1]; s = Fake(); m = make(); s.speed_now = np.array([np.nan_to_num(spd[0], nan=8.0)]); m.reset(s)
    F = M[0:1].copy(); s.serving = np.array([int(np.argmax(M[0]))]); s.prev_cell = np.array([-1]); s.t_left = np.array([-1e9]); s.last_ho_t = np.array([-1e9])
    s.Fhist = np.repeat(F[None], s.W, axis=0); tgt = np.array([-1]); timer = np.zeros(1); hos = pps = 0; dsum = wsum = nv = 0.0; ar = np.arange(1)
    for k in range(len(grid)):
        s.t = grid[k] - grid[0]; s.speed_now = np.array([8.0 if np.isnan(spd[k]) else spd[k]])
        F = L3_A * F + (1 - L3_A) * M[k:k + 1]; s.Fhist = np.roll(s.Fhist, -1, 0); s.Fhist[-1] = F
        sv = s.serving; Fm = F.copy(); Fm[ar, sv] = -np.inf; b = np.argmax(Fm, axis=1); Ms, Mb = F[ar, sv], F[ar, b]
        enter, ttt = m.decide(s, b, Ms, Mb)
        same = (tgt == b) & enter; timer = np.where(same, timer + DT, 0.0); newc = enter & ~same; tgt = np.where(enter, b, -1); timer = np.where(newc, 0.0, timer)
        if (enter & (timer * 1000.0 >= ttt - 1e-9)).any():
            new = b.copy(); old = s.serving.copy(); pp = (new == s.prev_cell) & ((s.t - s.t_left) <= T_PP); hos += 1; pps += int(pp.sum())
            s.prev_cell = old; s.t_left = np.array([s.t]); s.last_ho_t = np.array([s.t]); s.serving = new; m.on_ho(s, np.array([0]), old, new, pp); tgt[:] = -1; timer[:] = 0
        cur = M[k, s.serving[0]]
        if cur > FLOOR + 1e-6: nv += 1; g = M[k].max() - cur; dsum += g; wsum += g > 3.0
    return hos, pps, dsum / max(nv, 1), 100 * wsum / max(nv, 1)

def runs(d):
    d = d.copy(); d['t'] = (pd.to_datetime(d.timestamp, utc=True) - pd.Timestamp('2000-01-01', tz='UTC')).dt.total_seconds()
    d['pci_key'] = d.pci.astype(str); d['day'] = pd.to_datetime(d.timestamp, utc=True).dt.date.astype(str)
    out = []
    for (op, ch, day), g in d.groupby(['operator', 'channel_number', 'day']):
        g = g.sort_values('t'); seg = (g.t.diff() > GAP).cumsum()
        for sid, r in g.groupby(seg):
            if r.t.max() - r.t.min() >= MIN_S and r.pci_key.nunique() >= 2: out.append(((op, ch, day, sid), r))
    return out

POL = None
def work(item):
    key, r = item; grid, M, spd = build(r); out = []
    for n, mk in POL.items():
        h, p, df_, w = replay(mk, grid, M, spd)
        out.append(dict(run=str(key), dur_s=grid[-1] - grid[0], cells=M.shape[1], policy=n, HO=h, PP=p, deficit_db=df_, weak_pct=w, mean_speed_kmh=3.6 * np.nanmean(spd) if np.isfinite(spd).any() else np.nan))
    return out

if __name__ == '__main__':
    d = pd.read_csv(sys.argv[1]); top = d.groupby(['operator', 'channel_number']).size().reset_index(name='n').sort_values('n', ascending=False).groupby('operator').head(1)
    d = d.merge(top[['operator', 'channel_number']], on=['operator', 'channel_number']); pre = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, 'real_multi')
    T = json.load(open(os.path.join(R, 'tuned_params_p2.json')))
    for v in T.values():
        for k, x in list(v.items()):
            if isinstance(x, list): v[k] = tuple(x)
    pol = {'Fixed A3 0 dB / 0 ms (reference)': lambda: FixedA3(hys=0.0, ttt=0), 'Fixed A3 3 dB / 160 ms (untuned)': lambda: FixedA3(hys=3.0, ttt=160), 'Fixed A3 (Protocol-2 tuned)': lambda: FixedA3(**T['Fixed A3']),
           'Adaptive-Hys (Protocol-2 tuned)': lambda: AdaptiveHys(**T['Adaptive-Hys']), 'HATP-A3 w/o history': lambda: HATP(**{**T['HATP-A3'], 'use_hist': False}), 'HATP-A3': lambda: HATP(**T['HATP-A3'])}
    rows = []; RS = runs(d); print(len(RS), 'runs')
    POL = pol
    from multiprocessing import Pool
    with Pool(int(os.environ.get('NPROC', 2))) as pool:
        for rr in pool.imap_unordered(work, RS, chunksize=1): rows += rr
    o = pd.DataFrame(rows); o.to_csv(pre + '_runs.csv', index=False)
    g = o.groupby('policy').agg(runs=('run', 'nunique'), dur_min=('dur_s', lambda x: x.sum() / 60), HO=('HO', 'sum'), PP=('PP', 'sum'), deficit_db=('deficit_db', 'mean'), weak_pct=('weak_pct', 'mean'))
    g['PP_rate_pct'] = 100 * g.PP / g.HO.clip(lower=1); g['HO_per_min'] = g.HO / g.dur_min
    ref = o[o.policy == 'HATP-A3'].set_index('run')
    for n in pol:
        if n == 'HATP-A3': continue
        b = o[o.policy == n].set_index('run').reindex(ref.index)
        for k in ('PP', 'HO'):
            x, y = ref[k].values, b[k].values
            g.loc[n, f'p_{k}_HATP_vs'] = stats.wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
    g.to_csv(pre + '_summary.csv'); pd.set_option('display.width', 250); print(g.round(3).to_string())
