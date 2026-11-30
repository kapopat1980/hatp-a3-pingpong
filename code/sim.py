"""Ping-pong handover simulator for ultra-dense small cells (HATP-A3 study).

Design notes
- Vectorised over UEs; time loop of dt=0.1 s. Torus (wrap-around) 1 km x 1 km area.
- Channel randomness (mobility, shadowing, measurement noise) depends ONLY on the seed,
  never on the handover method, so methods are compared on identical realisations
  (common random numbers -> paired tests are valid).
- TTT timer resolution is one step (100 ms): a trigger fires once timer >= TTT, the
  timer being 0 on the detection step.
"""
import numpy as np

TTT_SET = np.array([0, 40, 64, 80, 100, 128, 160, 256, 320, 480, 512, 640, 1024, 1280])
DT = 0.1
FC = 3.5            # GHz
PTX = 24.0          # dBm per small cell
H_BS, H_UE = 10.0, 1.5
SH_STD, SH_DCORR = 7.82, 13.0   # 3GPP TR 38.901 UMi NLOS shadowing std (dB), decorrelation (m)
MEAS_STD = 2.0      # dB, L1 measurement noise
L3_A = 0.5          # L3 filter coefficient per step (k=4 -> a=0.5 at 200ms; applied per 100 ms step)
NOISE_DBM = -174 + 10 * np.log10(20e6) + 9.0
NOISE_LIN = 10 ** (NOISE_DBM / 10)
BW = 20e6
ACT = 0.15          # fraction of time/frequency neighbouring cells interfere (partial load)
Q_OUT, Q_HO = -8.0, -10.0    # dB: RLF threshold / HO-command reception threshold
RLF_STEPS, RLF_OUT_STEPS, HOF_OUT_STEPS = 10, 10, 5
T_PP = 5.0          # s ping-pong window
AREA = 1000.0


def pathloss_db(d2):
    d3 = np.sqrt(d2 ** 2 + (H_BS - H_UE) ** 2)
    d3 = np.maximum(d3, 1.0)
    return 35.3 * np.log10(d3) + 22.4 + 21.3 * np.log10(FC) - 0.3 * (H_UE - 1.5)


class Sim:
    def __init__(self, seed, density=200, speed_kmh=30.0, n_ue=60, t_end=300.0, mob='gm'):
        self.mob = mob
        self.seed, self.density, self.speed = seed, density, speed_kmh / 3.6
        self.U, self.t_end = n_ue, t_end
        self.C = int(round(density * (AREA / 1000.0) ** 2))
        self.cell_radius = np.sqrt(AREA ** 2 / (np.pi * self.C))

    # ---------------------------------------------------------------- run
    def run(self, method):
        U, C = self.U, self.C
        rng = np.random.default_rng(self.seed)           # channel/mobility stream
        cells = rng.uniform(0, AREA, size=(C, 2))
        pos = rng.uniform(0, AREA, size=(U, 2))
        v = np.full(U, self.speed) * rng.uniform(0.8, 1.2, U)
        th = rng.uniform(0, 2 * np.pi, U)
        v_mean, th_mean = v.copy(), th.copy()
        alpha, sig_v, sig_th = 0.85, 0.15 * self.speed, 0.35
        if self.mob == 'rwp':                                 # random waypoint (no pause), speed ~ U(0.5, 1.5) x mean
            wp = rng.uniform(0, AREA, size=(U, 2)); vrw = self.speed * rng.uniform(0.5, 1.5, U)
        elif self.mob == 'manhattan':                         # 100 m blocks, turn left/right/straight at each junction
            BLK = 100.0; hd = rng.integers(0, 4, U); vman = self.speed * rng.uniform(0.8, 1.2, U)
            DIRS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float)
            pos[hd % 2 == 0, 1] = np.round(pos[hd % 2 == 0, 1] / BLK) * BLK; pos[hd % 2 == 1, 0] = np.round(pos[hd % 2 == 1, 0] / BLK) * BLK
        S = rng.normal(0, SH_STD, (U, C))
        steps = int(self.t_end / DT)

        self.pos, self.cells = pos, cells
        self.t = 0.0
        # state
        dmat = self._dist(pos, cells)
        P = PTX - pathloss_db(dmat) - S
        F = P + rng.normal(0, MEAS_STD, (U, C))
        serving = np.argmax(F, axis=1)
        self.serving, self.prev_cell = serving, np.full(U, -1)
        self.t_left = np.full(U, -1e9)
        self.last_ho_t = np.full(U, -1e9)
        self.F = F
        self.W = 6
        self.Fhist = np.repeat(F[None], self.W, axis=0)
        self.speed_now = v
        self.vel = np.stack([v * np.cos(th), v * np.sin(th)], 1)
        tgt = np.full(U, -1)
        timer = np.zeros(U)
        outage = np.zeros(U, int)
        rlf_cnt = np.zeros(U, int)
        sinr_ema = np.full(U, 10.0)
        m = dict(ho=0, pp=0, rlf=0, hof=0, att=0, rep=0, thr=0.0, sinr=0.0, outsteps=0)
        method.reset(self)

        for k in range(steps):
            self.t = k * DT
            if self.mob == 'gm':
                # ---- mobility (Gauss-Markov)
                v = alpha * v + (1 - alpha) * v_mean + np.sqrt(1 - alpha ** 2) * sig_v * rng.normal(size=U)
                v = np.clip(v, 0.2, None)
                th = alpha * th + (1 - alpha) * th_mean + np.sqrt(1 - alpha ** 2) * sig_th * rng.normal(size=U)
                step = v * DT
                old = pos.copy()
                pos[:] = (pos + np.stack([step * np.cos(th), step * np.sin(th)], 1)) % AREA
            elif self.mob == 'rwp':
                v = vrw; step = v * DT; old = pos.copy()
                dv = wp - pos; dist = np.linalg.norm(dv, axis=1) + 1e-9; arr = dist <= step
                pos[:] = np.where(arr[:, None], wp, pos + dv / dist[:, None] * step[:, None])
                th = np.arctan2(dv[:, 1], dv[:, 0])
                if arr.any(): wp[arr] = rng.uniform(0, AREA, size=(int(arr.sum()), 2))
            else:
                v = vman; step = v * DT; old = pos.copy()
                new = (pos + DIRS[hd] * step[:, None]) % AREA
                ax = (hd % 2)
                crossed = np.floor(old[np.arange(U), ax] / BLK) != np.floor(new[np.arange(U), ax] / BLK)
                turn = crossed & (rng.random(U) < 0.5)
                hd = np.where(turn, (hd + rng.choice([1, 3], U)) % 4, hd)
                pos[:] = new; th = np.arctan2(DIRS[hd][:, 1], DIRS[hd][:, 0])
            vel = np.stack([v * np.cos(th), v * np.sin(th)], 1)
            self.vel, self.speed_now = vel, v
            # ---- channel
            rho = np.exp(-step / SH_DCORR)[:, None]
            S = rho * S + np.sqrt(1 - rho ** 2) * SH_STD * rng.normal(size=(U, C))
            dmat = self._dist(pos, cells)
            P = PTX - pathloss_db(dmat) - S
            meas = P + rng.normal(0, MEAS_STD, (U, C))
            F = L3_A * F + (1 - L3_A) * meas
            self.F = F
            self.Fhist = np.roll(self.Fhist, -1, axis=0)
            self.Fhist[-1] = F
            self.dmat = dmat
            lin = 10 ** (P / 10)
            tot = lin.sum(1)
            ar = np.arange(U)
            sinr_true = lin[ar, serving] / (ACT * (tot - lin[ar, serving]) + NOISE_LIN)
            sinr_db = 10 * np.log10(sinr_true)
            sinr_ema = 0.7 * sinr_ema + 0.3 * sinr_db
            self.sinr_inst = sinr_db
            # filtered-measurement SINR matrix (what the network "sees")
            linF = 10 ** (F / 10)
            self.sinrF = linF / (ACT * (linF.sum(1, keepdims=True) - linF) + NOISE_LIN)
            self.load = np.bincount(serving, minlength=C)
            self.tot_lin, self.lin = tot, lin

            ev_pp = np.zeros(U, bool); ev_fail = np.zeros(U, bool); ev_ho = np.zeros(U, bool)

            # ---- RLF detection
            rlf_cnt = np.where(sinr_ema < Q_OUT, rlf_cnt + 1, 0)
            rlf = (rlf_cnt >= RLF_STEPS) & (outage == 0)
            if rlf.any():
                idx = np.where(rlf)[0]
                m['rlf'] += len(idx)
                serving[idx] = np.argmax(F[idx], axis=1)
                outage[idx] = RLF_OUT_STEPS
                rlf_cnt[idx] = 0; tgt[idx] = -1; timer[idx] = 0
                ev_fail[idx] = True
                m['rep'] += 4 * len(idx)      # re-establishment signalling

            # ---- A3 evaluation
            Fm = F.copy(); Fm[ar, serving] = -np.inf
            b = np.argmax(Fm, axis=1)
            Ms, Mb = F[ar, serving], F[ar, b]
            self.b, self.Ms, self.Mb = b, Ms, Mb
            enter, ttt = method.decide(self, b, Ms, Mb)
            active = outage == 0
            enter &= active
            same = (tgt == b) & enter
            timer = np.where(same, timer + DT, 0.0)
            newc = enter & ~same
            tgt = np.where(enter, b, -1)
            timer = np.where(newc, 0.0, timer)
            fire = enter & (timer * 1000.0 >= ttt - 1e-9)
            if fire.any():
                idx = np.where(fire)[0]
                m['att'] += len(idx); m['rep'] += len(idx) * 7   # report + HO req/ack/cmd/complete/path switch
                bad = (sinr_db[idx] < Q_HO) | (10 * np.log10(lin[idx, b[idx]] / (ACT * (tot[idx] - lin[idx, b[idx]]) + NOISE_LIN)) < Q_HO)
                fi, oi = idx[bad], idx[~bad]
                if len(fi):                                   # handover failure -> re-establish
                    m['hof'] += len(fi); ev_fail[fi] = True; m['rep'] += 4 * len(fi)
                    serving[fi] = np.argmax(F[fi], axis=1)
                    outage[fi] = HOF_OUT_STEPS
                if len(oi):
                    new = b[oi]; oldc = serving[oi].copy()
                    pp = (new == self.prev_cell[oi]) & ((self.t - self.t_left[oi]) <= T_PP)
                    m['ho'] += len(oi); m['pp'] += int(pp.sum())
                    ev_ho[oi] = True; ev_pp[oi[pp]] = True
                    self.prev_cell[oi] = oldc; self.t_left[oi] = self.t; self.last_ho_t[oi] = self.t
                    serving[oi] = new
                    method.on_ho(self, oi, oldc, new, pp)
                tgt[idx] = -1; timer[idx] = 0
            method.observe(self, ev_ho, ev_pp, ev_fail)

            # ---- throughput / SINR bookkeeping (post-decision serving cell)
            ar = np.arange(U)
            sinr_s = lin[ar, serving] / (ACT * (tot - lin[ar, serving]) + NOISE_LIN)
            load = np.bincount(serving, minlength=C)
            share = 1.0 / np.maximum(load[serving], 1)
            thr = BW * share * np.log2(1 + sinr_s) * 0.75 / 1e6
            thr = np.where(outage > 0, 0.0, thr)
            thr = np.where(ev_ho, 0.5 * thr, thr)
            m['thr'] += thr.mean(); m['sinr'] += (10 * np.log10(sinr_s)).mean()
            m['outsteps'] += (outage > 0).mean()
            outage = np.maximum(outage - 1, 0)

        mins = self.t_end / 60.0 * U
        res = dict(HO_per_UEmin=m['ho'] / mins, PP_per_UEmin=m['pp'] / mins,
                   PP_rate_pct=100 * m['pp'] / max(m['ho'], 1),
                   RLF_per_UEmin=m['rlf'] / mins, HOF_per_UEmin=m['hof'] / mins,
                   HOF_rate_pct=100 * m['hof'] / max(m['att'], 1),
                   SINR_dB=m['sinr'] / steps, Thr_Mbps=m['thr'] / steps,
                   Signalling_per_UEmin=m['rep'] / mins, Outage_pct=100 * m['outsteps'] / steps)
        return res

    @staticmethod
    def _dist(pos, cells):
        d = np.abs(pos[:, None, :] - cells[None, :, :])
        d = np.minimum(d, AREA - d)
        return np.sqrt((d ** 2).sum(-1))

    # helper for predictors: margin history of candidate b vs serving over last W samples
    def margin_hist(self, b):
        ar = np.arange(self.U)
        return self.Fhist[:, ar, b] - self.Fhist[:, ar, self.serving]


def quant_ttt(ms):
    ms = np.asarray(ms, float)
    return TTT_SET[np.argmin(np.abs(ms[..., None] - TTT_SET), axis=-1)]
