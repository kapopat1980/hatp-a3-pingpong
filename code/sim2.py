"""Second, independently written simulator for the external-validity check (Protocol 6).

It exposes the same interface as sim.Sim so that the FROZEN decision methods in methods.py run unchanged, but every
environment assumption differs from sim.py:
  layout      jittered hexagonal lattice with the same cell density, bounded area with reflecting walls (no torus)
  propagation 3GPP TR 38.901 UMi street canyon with distance-dependent LOS probability (LOS and NLOS path loss,
              4 dB / 7.82 dB shadowing) instead of NLOS-only
  shadowing   spatially consistent random field (random Fourier features, 10 m correlation distance), not a time AR(1)
  fast fading Rayleigh; L1 measurement = average of 4 fading samples (no additive Gaussian noise); L3 coefficient 0.6
  mobility    random-direction model (piecewise straight, new heading after Exp(8 s)), lognormal per-UE speed
  interference neighbour activity depends on whether the cell currently serves UEs
  RLF / HOF   T310-like timer with Qin hysteresis; HOF test on instantaneous SINR of serving and target at execution
No parameter of any method is re-tuned for this simulator.
"""
import numpy as np
from sim import DT, T_PP, BW, FC

PTX = 24.0; H_BS, H_UE = 10.0, 1.5
NOISE_LIN = 10 ** ((-174 + 10 * np.log10(20e6) + 7.0) / 10)
L3_A = 0.6; AREA = 1000.0; MARGIN = 150.0
Q_OUT, Q_IN, Q_HO = -8.0, -6.0, -8.0
T310_STEPS, RLF_OUT, HOF_OUT = 10, 10, 5
K_RFF = 8


class Sim2:
    def __init__(self, seed, density=200, speed_kmh=30.0, n_ue=60, t_end=300.0, mob='rd'):
        self.seed, self.density, self.speed = seed, density, speed_kmh / 3.6
        self.U, self.t_end = n_ue, t_end
        self.W = 6

    def margin_hist(self, b):
        ar = np.arange(self.U)
        return self.Fhist[:, ar, b] - self.Fhist[:, ar, self.serving]

    def _layout(self, rng):
        isd = 1000.0 * np.sqrt(2.0 / (np.sqrt(3.0) * self.density))
        xs = np.arange(-MARGIN, AREA + MARGIN + isd, isd); ys = np.arange(-MARGIN, AREA + MARGIN + isd, isd * np.sqrt(3) / 2)
        pts = []
        for j, y in enumerate(ys):
            for x in xs + (isd / 2 if j % 2 else 0.0):
                if -MARGIN <= x <= AREA + MARGIN and -MARGIN <= y <= AREA + MARGIN: pts.append((x, y))
        c = np.array(pts) + rng.normal(0, isd / 6, (len(pts), 2))
        return c, isd

    def run(self, method):
        U = self.U; rng = np.random.default_rng(self.seed + 777)
        cells, isd = self._layout(rng); C = len(cells)
        self.C, self.cells, self.cell_radius = C, cells, isd / np.sqrt(3)
        pos = rng.uniform(0, AREA, (U, 2))
        v = self.speed * np.exp(rng.normal(0, 0.25, U)) * np.exp(-0.25 ** 2 / 2)
        th = rng.uniform(0, 2 * np.pi, U); t_turn = rng.exponential(8.0, U)
        # spatially consistent shadowing: random Fourier features per link class
        om = rng.normal(0, 1 / 10.0, (C, K_RFF, 2)); ph = rng.uniform(0, 2 * np.pi, (C, K_RFF))
        u_los = rng.uniform(size=C)           # per-cell LOS draw, combined with a spatial offset below
        om2 = rng.normal(0, 1 / 20.0, (C, 4, 2)); ph2 = rng.uniform(0, 2 * np.pi, (C, 4))
        steps = int(self.t_end / DT)
        serving = np.zeros(U, int); self.prev_cell = np.full(U, -1); self.t_left = np.full(U, -1e9); self.last_ho_t = np.full(U, -1e9)
        outage = np.zeros(U, int); t310 = np.zeros(U, int); tgt = np.full(U, -1); timer = np.zeros(U)
        m = dict(ho=0, pp=0, rlf=0, hof=0, att=0, rep=0, thr=0.0, sinr=0.0, outsteps=0)
        F = None; sinr_ema = np.full(U, 10.0); ar = np.arange(U)
        self.t = 0.0
        method.reset(self)
        for k in range(steps):
            self.t = k * DT
            t_turn -= DT; turn = t_turn <= 0
            th = np.where(turn, rng.uniform(0, 2 * np.pi, U), th); t_turn = np.where(turn, rng.exponential(8.0, U), t_turn)
            vel = np.stack([v * np.cos(th), v * np.sin(th)], 1); pos = pos + vel * DT
            for ax in (0, 1):                                      # reflecting walls
                lo = pos[:, ax] < 0; hi = pos[:, ax] > AREA
                pos[lo, ax] *= -1; pos[hi, ax] = 2 * AREA - pos[hi, ax]
                flip = lo | hi; vel[flip, ax] *= -1
            th = np.arctan2(vel[:, 1], vel[:, 0])
            self.pos, self.vel, self.speed_now = pos, vel, v
            d2 = np.linalg.norm(pos[:, None, :] - cells[None], axis=-1); d3 = np.sqrt(d2 ** 2 + (H_BS - H_UE) ** 2); d3 = np.maximum(d3, 1.0)
            # LOS probability (UMi) with spatially varying realisation
            p_los = np.minimum(18.0 / np.maximum(d2, 1.0), 1.0) * (1 - np.exp(-d2 / 36.0)) + np.exp(-d2 / 36.0)
            ulos = np.clip(0.5 + 0.5 * np.sin(2.4 * np.einsum('ckj,uj->uc', om2, pos) / 4.0 + ph2[:, 0][None] + 6.28 * u_los[None]), 0, 1)
            los = ulos < p_los
            pl_los = 32.4 + 21 * np.log10(d3) + 20 * np.log10(FC)
            pl_nlos = np.maximum(pl_los, 35.3 * np.log10(d3) + 22.4 + 21.3 * np.log10(FC) - 0.3 * (H_UE - 1.5))
            pl = np.where(los, pl_los, pl_nlos)
            f = np.sqrt(2.0 / K_RFF) * np.cos(np.einsum('ckj,uj->uck', om, pos) + ph[None]).sum(-1)    # unit-variance spatial field
            sh = np.where(los, 4.0, 7.82) * f
            P = PTX - pl - sh
            lin_slow = 10 ** (P / 10)
            fad = rng.gamma(4.0, 0.25, (U, C))                       # L1: mean of 4 Rayleigh samples
            lin = lin_slow * fad
            meas = 10 * np.log10(lin)
            F = meas if F is None else L3_A * F + (1 - L3_A) * meas
            if k == 0:
                serving = np.argmax(F, 1); self.Fhist = np.repeat(F[None], self.W, 0)
            self.serving = serving; self.F = F
            self.Fhist = np.roll(self.Fhist, -1, 0); self.Fhist[-1] = F
            load = np.bincount(serving, minlength=C); self.load = load
            act = 0.1 + 0.4 * np.minimum(load, 1)
            tot = (lin * act[None]).sum(1)
            sinr_inst = lin[ar, serving] / (tot - lin[ar, serving] * act[serving] + NOISE_LIN)
            sinr_db = 10 * np.log10(sinr_inst); sinr_ema = 0.7 * sinr_ema + 0.3 * sinr_db
            linF = 10 ** (F / 10)
            self.sinrF = linF / ((linF * act[None]).sum(1, keepdims=True) - linF * act[None] + NOISE_LIN)
            ev_pp = np.zeros(U, bool); ev_fail = np.zeros(U, bool); ev_ho = np.zeros(U, bool)
            # RLF: T310-like
            low = sinr_ema < Q_OUT; good = sinr_ema > Q_IN
            t310 = np.where(low, t310 + 1, np.where(good, 0, t310))
            rlf = (t310 >= T310_STEPS) & (outage == 0)
            if rlf.any():
                idx = np.where(rlf)[0]; m['rlf'] += len(idx); serving[idx] = np.argmax(F[idx], 1)
                outage[idx] = RLF_OUT; t310[idx] = 0; tgt[idx] = -1; timer[idx] = 0; ev_fail[idx] = True; m['rep'] += 4 * len(idx)
            Fm = F.copy(); Fm[ar, serving] = -np.inf; b = np.argmax(Fm, 1)
            Ms, Mb = F[ar, serving], F[ar, b]
            self.b, self.Ms, self.Mb = b, Ms, Mb
            enter, ttt = method.decide(self, b, Ms, Mb)
            enter &= outage == 0
            same = (tgt == b) & enter
            timer = np.where(same, timer + DT, 0.0); newc = enter & ~same
            tgt = np.where(enter, b, -1); timer = np.where(newc, 0.0, timer)
            fire = enter & (timer * 1000.0 >= ttt - 1e-9)
            if fire.any():
                idx = np.where(fire)[0]; m['att'] += len(idx); m['rep'] += 7 * len(idx)
                s_t = lin[idx, b[idx]] / ((lin[idx] * act[None]).sum(1) - lin[idx, b[idx]] * act[b[idx]] + NOISE_LIN)
                bad = (sinr_db[idx] < Q_HO) | (10 * np.log10(s_t) < Q_HO)
                fi, oi = idx[bad], idx[~bad]
                if len(fi):
                    m['hof'] += len(fi); ev_fail[fi] = True; m['rep'] += 4 * len(fi); serving[fi] = np.argmax(F[fi], 1); outage[fi] = HOF_OUT
                if len(oi):
                    new = b[oi]; oldc = serving[oi].copy()
                    pp = (new == self.prev_cell[oi]) & ((self.t - self.t_left[oi]) <= T_PP)
                    m['ho'] += len(oi); m['pp'] += int(pp.sum()); ev_ho[oi] = True; ev_pp[oi[pp]] = True
                    self.prev_cell[oi] = oldc; self.t_left[oi] = self.t; self.last_ho_t[oi] = self.t; serving[oi] = new
                    method.on_ho(self, oi, oldc, new, pp)
                tgt[idx] = -1; timer[idx] = 0
            method.observe(self, ev_ho, ev_pp, ev_fail)
            s_s = lin[ar, serving] / ((lin * act[None]).sum(1) - lin[ar, serving] * act[serving] + NOISE_LIN)
            load = np.bincount(serving, minlength=C); share = 1.0 / np.maximum(load[serving], 1)
            thr = BW * share * np.log2(1 + s_s) * 0.75 / 1e6
            thr = np.where(outage > 0, 0.0, thr); thr = np.where(ev_ho, 0.5 * thr, thr)
            m['thr'] += thr.mean(); m['sinr'] += (10 * np.log10(s_s)).mean(); m['outsteps'] += (outage > 0).mean()
            outage = np.maximum(outage - 1, 0)
        mins = self.t_end / 60.0 * U
        return dict(HO_per_UEmin=m['ho'] / mins, PP_per_UEmin=m['pp'] / mins, PP_rate_pct=100 * m['pp'] / max(m['ho'], 1),
                    RLF_per_UEmin=m['rlf'] / mins, HOF_per_UEmin=m['hof'] / mins, HOF_rate_pct=100 * m['hof'] / max(m['att'], 1),
                    SINR_dB=m['sinr'] / steps, Thr_Mbps=m['thr'] / steps, Signalling_per_UEmin=m['rep'] / mins, Outage_pct=100 * m['outsteps'] / steps)
