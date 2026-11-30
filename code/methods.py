"""Handover decision methods. Each: reset(sim), decide(sim,b,Ms,Mb)->(enter,ttt_ms), on_ho, observe."""
import numpy as np
from sim import quant_ttt, T_PP, DT, TTT_SET


class Base:
    name = "base"
    def reset(self, sim): pass
    def on_ho(self, sim, idx, old, new, pp): pass
    def observe(self, sim, ev_ho, ev_pp, ev_fail): pass


def speed_class(v):   # m/s -> 0 low (<20 km/h), 1 mid, 2 high (>60 km/h)
    k = v * 3.6
    return np.where(k < 20, 0, np.where(k < 60, 1, 2))


class FixedA3(Base):
    name = "Fixed A3"
    def __init__(self, hys=3.0, ttt=160): self.hys, self.ttt = hys, ttt
    def decide(self, sim, b, Ms, Mb):
        return (Mb - Ms) > self.hys, np.full(sim.U, float(self.ttt))


class AdaptiveTTT(Base):
    """Speed-class adaptive TTT, fixed hysteresis. Representative of speed-aware TTT rules
    (cf. Alhammadi et al.); class values are NOT from that paper (its Table 2 was not available)."""
    name = "Adaptive-TTT"
    def __init__(self, hys=3.0, ttt=(320, 160, 80)): self.hys, self.t = hys, np.array(ttt, float)
    def decide(self, sim, b, Ms, Mb):
        return (Mb - Ms) > self.hys, self.t[speed_class(sim.speed_now)]


class AdaptiveHys(Base):
    """Speed-class adaptive hysteresis (4/3/2 dB by class, the speed-dependent HM values quoted in
    Mohamed et al.), fixed TTT."""
    name = "Adaptive-Hys"
    def __init__(self, hys=(4.0, 3.0, 2.0), ttt=160): self.h, self.ttt = np.array(hys), ttt
    def decide(self, sim, b, Ms, Mb):
        return (Mb - Ms) > self.h[speed_class(sim.speed_now)], np.full(sim.U, float(self.ttt))


class LoadAware(Base):
    """Load-aware method after Mohamed et al. (AHCPs-CL). Interpretation (paper ambiguous):
    candidate list = time-of-stay > T_th and target load < 1; margin AHM = max(0,HM_max(1-(Ps/Pt)^2)) on
    linear RSRP, relieved by serving load (AHM - L_s*AHM); TTT = 1000*(V*AHM)^0.974 ms (V in m/s),
    quantised to the 3GPP set."""
    name = "Load-aware"
    def __init__(self, hm_max=6.0, t_th=0.0, n_ref=10.0): self.hm, self.tth, self.nref = hm_max, t_th, n_ref
    def decide(self, sim, b, Ms, Mb):
        U = sim.U; ar = np.arange(U)
        ratio = 10 ** ((Ms - Mb) / 10)                    # Ps/Pt (linear)
        ahm = np.maximum(0.0, self.hm * (1 - ratio ** 2))
        ls = sim.load[sim.serving] / self.nref
        ahm_eff = ahm * (1 - np.clip(ls, 0, 1))
        v = np.maximum(sim.speed_now, 0.2)
        tos = 4 * sim.cell_radius / (np.pi * v)
        lt = (sim.load[b] + 1) / self.nref
        ok = (tos > self.tth) & (lt < 1.0)
        enter = ((Mb - Ms) > ahm_eff) & ((Mb - Ms) > 0.5) & ok
        ttt = quant_ttt(np.clip(1000 * (v * np.maximum(ahm, 1e-3)) ** 0.974, 40, 1280))
        return enter, ttt


def _tri(x, a, b, c):
    return np.maximum(np.minimum((x - a) / (b - a + 1e-12), (c - x) / (c - b + 1e-12)), 0.0)


class Fuzzy(Base):
    """Fuzzy handover after Hwang et al. (FLDHDT), Electronics 2022. Inputs: SINR (dB) and horizontal speed
    V=|v|cos(theta) (m/s); triangular input MFs and the 9-rule table as in the paper. Deviations (output MFs not
    specified in the paper): the 9 output terms A+..C- are placed on 9 evenly spaced levels of HOM in [0,5] dB
    and TTT in [0,200] ms (A+ highest), and defuzzification is the firing-strength-weighted mean of level centres
    (CoG for equal symmetric MFs). Trigger: filtered SINR_cand > SINR_serv + HOM for TTT, candidates with
    cos(angle to heading) > 0 only."""
    name = "Fuzzy (FLDHDT)"
    LV = {'A+': 8, 'A': 7, 'A-': 6, 'B+': 5, 'B': 4, 'B-': 3, 'C+': 2, 'C': 1, 'C-': 0}
    RULES = [('bad', 'fast', 'C-', 'C-'), ('bad', 'mid', 'C', 'B-'), ('bad', 'slow', 'C+', 'A-'),
             ('mid', 'fast', 'B-', 'C'), ('mid', 'mid', 'B', 'B'), ('mid', 'slow', 'B+', 'A'),
             ('good', 'fast', 'A-', 'C+'), ('good', 'mid', 'A', 'B+'), ('good', 'slow', 'A+', 'A+')]
    def decide(self, sim, b, Ms, Mb):
        ar = np.arange(sim.U)
        s = 10 * np.log10(sim.sinrF[ar, sim.serving]); sc = 10 * np.log10(sim.sinrF[ar, b])
        vec = sim.cells[b] - sim.pos
        vec = (vec + 500) % 1000 - 500                    # torus shortest vector
        vn = np.linalg.norm(sim.vel, axis=1) + 1e-9
        cosang = (vec * sim.vel).sum(1) / (np.linalg.norm(vec, axis=1) + 1e-9) / vn
        sv = serv_vec = sim.cells[sim.serving] - sim.pos
        serv_vec = (serv_vec + 500) % 1000 - 500
        cos_s = (-serv_vec * sim.vel).sum(1) / (np.linalg.norm(serv_vec, axis=1) + 1e-9) / vn
        V = np.clip(vn * np.abs(cos_s), 0, 20)            # horizontal speed wrt serving BS displacement
        P = np.clip(s, -10, 30)
        mp = {'bad': np.where(P <= 0, 1.0, np.maximum(0, 1 - P / 13)),
              'mid': _tri(P, 0, 13, 20),
              'good': np.where(P >= 20, 1.0, np.maximum(0, (P - 13) / 7))}
        mv = {'slow': np.maximum(0, 1 - V / 6), 'mid': _tri(V, 3, 10, 16),
              'fast': np.where(V >= 20, 1.0, np.maximum(0, (V - 13) / 7))}
        num_h = num_t = den = 0.0
        for p, vv, ho, tt in self.RULES:
            w = np.minimum(mp[p], mv[vv])
            num_h = num_h + w * self.LV[ho] * (5.0 / 8); num_t = num_t + w * self.LV[tt] * (200.0 / 8); den = den + w
        den = np.maximum(den, 1e-9)
        hom, ttt = num_h / den, num_t / den
        enter = ((sc - s) > hom) & (cosang > 0)
        return enter, quant_ttt(ttt)


class QLearn(Base):
    """Tabular Q-learning HCP selection (generic; NOT a faithful reproduction of any single paper).
    State: speed class x serving RSRP bin x recent-HO flag. Actions: (Hys,TTT) pairs. Shared table, trained
    offline on dev seeds, greedy at test. Reward per 1 s decision period: -(pp*10 + fail*20 + ho*1)."""
    name = "Q-learning HCP"
    HYS = [1.5, 3.0, 4.5, 6.0]; TTTS = [80, 160, 320]
    def __init__(self, Q=None, eps=0.0, seed=0, lr=0.1, gamma=0.8):
        self.A = [(h, t) for h in self.HYS for t in self.TTTS]
        self.Q = np.zeros((18, len(self.A))) if Q is None else Q
        self.eps, self.rng, self.lr, self.g = eps, np.random.default_rng(seed), lr, gamma
    def reset(self, sim):
        self.act = np.full(sim.U, 4); self.state = np.zeros(sim.U, int); self.rew = np.zeros(sim.U); self.k = 0
        self.prev_state = None
    def _state(self, sim):
        rs = np.digitize(sim.Ms, [-100, -90])
        recent = ((sim.t - sim.last_ho_t) < 5.0).astype(int)
        return speed_class(sim.speed_now) * 6 + rs * 2 + recent
    def decide(self, sim, b, Ms, Mb):
        if self.k % 10 == 0:
            s = self._state(sim)
            if self.prev_state is not None:
                r = self.rew; best = self.Q[s].max(1)
                self.Q[self.prev_state, self.act] += self.lr * (r + self.g * best - self.Q[self.prev_state, self.act])
            self.rew = np.zeros(sim.U)
            greedy = self.Q[s].argmax(1)
            rnd = self.rng.integers(0, len(self.A), sim.U)
            self.act = np.where(self.rng.random(sim.U) < self.eps, rnd, greedy)
            self.prev_state = s
        self.k += 1
        hys = np.array([a[0] for a in self.A])[self.act]; ttt = np.array([a[1] for a in self.A], float)[self.act]
        return (Mb - Ms) > hys, ttt
    def observe(self, sim, ev_ho, ev_pp, ev_fail):
        self.rew += -(10 * ev_pp + 20 * ev_fail + 1 * ev_ho)


class HATP(Base):
    """Proposed: History-Aware, Trend-Predictive A3 (HATP-A3)."""
    name = "HATP-A3"
    DEF = dict(hys0=3.0, kappa=2.0, hmax=9.0, tau=30.0, H=5, delta=1.0, c=1.0,
               ttt_lo=128, ttt_mid=160, ttt_hi=256, th_hi=-100.0, th_lo=-112.0,
               use_hist=True, use_trend=True, use_urg=True)
    def __init__(self, **kw): self.p = {**self.DEF, **kw}
    def reset(self, sim):
        self.score = np.zeros(sim.U); self.last_t = 0.0
    def on_ho(self, sim, idx, old, new, pp):
        self.score[idx[pp]] += 1.0
    def decide(self, sim, b, Ms, Mb):
        p = self.p; U = sim.U; now = sim.t
        self.score *= np.exp(-DT / p['tau'])
        margin = Mb - Ms
        urg = np.clip((p['th_hi'] - Ms) / (p['th_hi'] - p['th_lo']), 0, 1) if p['use_urg'] else np.zeros(U)
        if p['use_urg'] and p.get('sinr_hi') is not None:      # HATP-F: urgency from serving filtered SINR (interference-limited links)
            ssn = 10 * np.log10(sim.sinrF[np.arange(U), sim.serving])
            urg = np.clip((p['sinr_hi'] - ssn) / 10.0, 0, 1)
        hys = np.full(U, p['hys0'])
        if p.get('hys_min') is not None:                         # HATP-R: urgency-scaled margin relief (serving link degrading -> lower base margin)
            hys = p['hys0'] - urg * (p['hys0'] - p['hys_min'])
        if p['use_hist']:
            g = np.clip(1 - (now - sim.t_left) / T_PP, 0, 1)
            pen = p['kappa'] * (1 + self.score) * g * (b == sim.prev_cell) * (1 - urg)
            hys = np.clip(hys + pen, hys, p['hmax'])
        enter = margin > hys
        ttt = np.full(U, float(p['ttt_mid']))
        if p['use_trend']:
            W = sim.W; h = sim.margin_hist(b)                   # (W,U)
            kk = np.arange(W) - (W - 1) / 2.0
            slope = (kk[:, None] * (h - h.mean(0))).sum(0) / (kk ** 2).sum()   # dB/step
            mhat = margin + slope * p['H']
            rising = mhat >= hys + p['delta']
            falling = mhat < hys - p['c']
            cancel = falling & (urg < 0.5)
            enter = enter & ~cancel
            ttt = np.where(rising | (urg >= 0.5), p['ttt_lo'], p['ttt_hi']).astype(float)
        return enter, ttt


def make_all(tuned):
    """tuned: dict of per-method kwargs (from dev tuning)."""
    T = tuned
    return {
        'Fixed A3': lambda: FixedA3(**T.get('Fixed A3', {})),
        'Adaptive-TTT': lambda: AdaptiveTTT(**T.get('Adaptive-TTT', {})),
        'Adaptive-Hys': lambda: AdaptiveHys(**T.get('Adaptive-Hys', {})),
        'Load-aware': lambda: LoadAware(**T.get('Load-aware', {})),
        'Fuzzy (FLDHDT)': lambda: Fuzzy(),
        'HATP-A3': lambda: HATP(**T.get('HATP-A3', {})),
        'HATP w/o history': lambda: HATP(**{**T.get('HATP-A3', {}), 'use_hist': False}),
        'HATP w/o trend': lambda: HATP(**{**T.get('HATP-A3', {}), 'use_trend': False}),
        'HATP w/o urgency': lambda: HATP(**{**T.get('HATP-A3', {}), 'use_urg': False}),
    }
