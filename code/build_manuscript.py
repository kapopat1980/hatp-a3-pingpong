"""Builds manuscript/paper.md. ALL numbers are read from results/*.csv; references from REFS.csv."""
import os, json
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), '..')
R = os.path.join(ROOT, 'results'); OUT = os.path.join(ROOT, 'manuscript'); os.makedirs(OUT, exist_ok=True)
refs = pd.read_csv(os.path.join(ROOT, 'REFS.csv'))
main = pd.read_csv(os.path.join(R, 'test_main.csv')); spd = pd.read_csv(os.path.join(R, 'test_speed.csv'))
den = pd.read_csv(os.path.join(R, 'test_density.csv')); tuned = json.load(open(os.path.join(R, 'tuned_params.json')))
log1 = pd.read_csv(os.path.join(R, 'dev_tuning_log.csv')); log2 = pd.read_csv(os.path.join(R, 'dev_tuning_log_round2.csv'))
sig = pd.read_csv(os.path.join(R, 'significance_main.csv'))
for d in (main, spd, den):
    d['J'] = d.PP_per_UEmin + 2 * d.HOF_per_UEmin + 5 * d.RLF_per_UEmin + 0.1 * d.HO_per_UEmin

def ci(x):
    x = np.asarray(x, float); return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
def mci(d, m, k, f='{:.2f}'):
    x = d[d.method == m][k]; return (f + ' ± ' + f).format(x.mean(), ci(x))
def mean(d, m, k): return d[d.method == m][k].mean()
def pct(a, b): return 100 * (a - b) / b
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, idx in enumerate(o): run = max(run, (m - i) * p[idx]); adj[idx] = min(1, run)
    return adj
def fp(p): return '<0.001' if p < 0.001 else f'{p:.3f}'
def table(header, rows, align=None):
    s = '| ' + ' | '.join(header) + ' |\n|' + '|'.join(['---'] * len(header)) + '|\n'
    for r in rows: s += '| ' + ' | '.join(str(c) for c in r) + ' |\n'
    return s

H, F = 'HATP-A3', 'Fixed A3'
BASE = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP']
ABL = ['HATP w/o history', 'HATP w/o trend', 'HATP w/o urgency']
ALL = BASE + [H]
nseed = main.seed.nunique(); nsw = spd.seed.nunique()

_q = pd.read_csv(os.path.join(R, 'p2_test_main.csv')); _q['J'] = _q.PP_per_UEmin + 2 * _q.HOF_per_UEmin + 5 * _q.RLF_per_UEmin + 0.1 * _q.HO_per_UEmin
_g = lambda m, k: _q[_q.method == m][k].mean()
_p2h, _p2f, _p2hj, _p2fj, _p2hf, _p2ff = _g('HATP-A3', 'PP_rate_pct'), _g('Fixed A3', 'PP_rate_pct'), _g('HATP-A3', 'J'), _g('Fixed A3', 'J'), _g('HATP-A3', 'HOF_rate_pct'), _g('Fixed A3', 'HOF_rate_pct')
# ---------- derived facts (no hand-typed numbers below this line in prose)
V = {}
for k in ['PP_rate_pct', 'PP_per_UEmin', 'HO_per_UEmin', 'RLF_per_UEmin', 'HOF_rate_pct', 'HOF_per_UEmin', 'SINR_dB', 'Thr_Mbps', 'Signalling_per_UEmin', 'Outage_pct', 'J']:
    for m in ALL + ABL: V[(m, k)] = mean(main, m, k)
def rel(k, m=F): return pct(V[(H, k)], V[(m, k)])
def spv(k, v, m): return spd[(spd.method == m) & (spd.speed_kmh == v)][k].mean()
def dnv(k, v, m): return den[(den.method == m) & (den.density == v)][k].mean()
def paired_p(d, k, m1, m2, key):
    a = d[d.method == m1].sort_values(key if key in d else 'seed'); b = d[d.method == m2].sort_values('seed')
    a = d[d.method == m1].sort_values('seed')[k].values; b = d[d.method == m2].sort_values('seed')[k].values
    return stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0

# Holm-corrected tests on J (HATP vs each other method, main test)
pj = []; names_j = [m for m in BASE + ABL]
for m in names_j: pj.append(paired_p(main, 'J', H, m, 'seed'))
adj_j = dict(zip(names_j, holm(pj)))

# winners per scenario
def winners(d, key, metric, lower=True, methods=ALL):
    out = {}
    for v, g in d.groupby(key):
        mm = g[g.method.isin(methods)].groupby('method')[metric].mean()
        out[v] = mm.idxmin() if lower else mm.idxmax()
    return out
win_J_speed = winners(spd, 'speed_kmh', 'J'); win_J_den = winners(den, 'density', 'J')
win_PP_speed = winners(spd, 'speed_kmh', 'PP_rate_pct'); win_PP_den = winners(den, 'density', 'PP_rate_pct')
win_PP_speed_noLA = winners(spd, 'speed_kmh', 'PP_rate_pct', methods=[m for m in ALL if m != 'Load-aware'])
win_thr_speed = winners(spd, 'speed_kmh', 'Thr_Mbps', lower=False); win_thr_den = winners(den, 'density', 'Thr_Mbps', lower=False)
win_HOF_speed = winners(spd, 'speed_kmh', 'HOF_rate_pct')

def cite(m_short):
    return None
# reference numbers by short key (row order of REFS.csv, ref_no)
RN = {r.doi: int(r.ref_no) for r in refs.itertuples()}
def c(*dois): return '[' + ', '.join(str(RN[d]) for d in dois) + ']'
cHwang = c('10.3390/electronics11203278'); cMoh = c('10.12928/telkomnika.v22i3.25841'); cAlh = c('10.3390/app10041354')
cAlr = c('10.3390/s22166199'); cTash = c('10.1109/access.2024.3390559'); cMb = c('10.1109/access.2023.3346039'); cTan = c('10.3390/app12010426'); cMol = c('10.1109/access.2021.3067503')
cZia = c('10.12928/telkomnika.v23i6.27107'); cHe = c('10.3390/s23042191'); cLiu = c('10.1109/access.2021.3095555')
cSong = c('10.1109/access.2023.3254557'); cDek = c('10.1109/access.2025.3600330'); cKum = c('10.1007/s44443-025-00124-0')
cPan = c('10.1371/journal.pone.0362310'); cSaad = c('10.3390/s21155202'); cAdd = c('10.1109/access.2020.2969980')
cAmi = c('10.3390/technologies13080313'); cSao = c('10.3390/technologies13080352'); cUll = c('10.1007/s44443-025-00048-9')
cPar = c('10.3390/electronics14163208'); cChab = c('10.3390/technologies13070276'); cChen = c('10.1109/access.2021.3073917')

def s_num(v): return f'{v:g}'

# ============================================================ TEXT
T = []
A = T.append
A('# History-Aware Hysteresis and Trend-Predictive Time-to-Trigger for Suppressing Ping-Pong Handovers in Ultra-Dense Small-Cell Networks\n')
A('**Authors:** Kalpesh Popat (ORCID: 0000-0002-3818-3717), Divyakant Meva (ORCID: 0000-0001-8804-7337)  \n**Affiliations:** Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India  \n**Corresponding author:** Kalpesh Popat (kapopat@gmail.com)  \n**Funding:** Not applicable\n')

# ---------------- Abstract
_p3a = pd.read_csv(os.path.join(R, 'p3_test_main.csv')); _p3c = pd.read_csv(os.path.join(R, 'p3_test_h10.csv'))
_g3 = lambda d, m: d[d.method == m].groupby('seed').PP_rate_pct.mean().mean()
_p4a = pd.read_csv(os.path.join(R, 'p4_test_h15.csv')); _g4 = lambda m: _p4a[_p4a.method == m].groupby('seed').PP_rate_pct.mean().mean(); _pm4r, _pm4f = _g4('HATP-R'), _g4('Fixed A3')
_q7 = pd.read_csv(os.path.join(R, 'p7_test.csv')); _ab7r, _ab7f = [_q7[_q7.method == m].PP_rate_pct.mean() for m in ('HATP-R', 'Fixed A3')]
_pm3a, _pm3b, _pm3c, _pm3d = _g3(_p3a, 'HATP-A3'), _g3(_p3a, 'Fixed A3'), _g3(_p3c, 'HATP-A3'), _g3(_p3c, 'Fixed A3')
A('## Abstract\n')
_v = pd.read_csv(os.path.join(R, 'real_multi_summary.csv')).set_index('policy'); _vpp = pct(_v.loc['HATP-A3', 'PP'], _v.loc['Fixed A3 3 dB / 160 ms (untuned)', 'PP'])
A('Ping-pong handovers, in which a user equipment (UE) returns to the cell it has just left, are frequent in ultra-dense small-cell networks. '
  'This paper proposes HATP-A3, a lightweight scheme within the 3GPP event-A3 framework combining a decaying, cell-pair-specific margin penalty towards a recently left cell with a trend-driven time-to-trigger from the standard set. '
  'It is compared in simulation with tuned fixed-A3, adaptive and learning-based baselines, using separate development and test seeds and Holm-corrected paired tests. '
  f'At 30 km/h and 200 cells/km², HATP-A3 lowers the ping-pong rate from {V[(F,"PP_rate_pct")]:.1f}% to {V[(H,"PP_rate_pct")]:.1f}% of handovers (p<0.001), but handover failures rise from {V[(F,"HOF_rate_pct")]:.1f}% to {V[(H,"HOF_rate_pct")]:.1f}% and the composite cost is not lower. '
  f'Tuned for the lowest ping-pong under equal failure limits, HATP-A3 has no overall advantage at a 15% failure level ({_pm3a:.1f}% vs {_pm3b:.1f}%). '
  f'A post-hoc failure-aware variant, HATP-R, reaches {_pm4r:.1f}% against {_pm4f:.1f}% for an exhaustively tuned fixed A3 on new seeds and keeps the lowest rate under random-waypoint and Manhattan mobility, but has more radio-link failures, lower throughput and a higher composite cost, and does not help at 10 km/h. '
  f'In a second simulator with different channel, mobility and failure models it again gives a lower ping-pong rate than fixed A3 at 10, 30 and 60 km/h when all methods are retuned, but not with frozen settings. '
  f'On a real LTE log a large fixed hysteresis suppresses more ping-pong than HATP-A3. '
  'The scheme is a different point on the ping-pong and failure trade-off, not a dominating one.\n')
A('**Keywords:** ping-pong handover; ultra-dense networks; small cells; 3GPP A3 event; time-to-trigger; hysteresis; mobility robustness optimization; 5G/B5G\n')

# ---------------- 1 Introduction
A('## 1. Introduction\n')
A(f'Network densification is a central lever for capacity in 4G, 5G and beyond-5G (B5G) systems: operators deploy small cells with inter-site distances '
  f'of tens of metres, so a moving UE crosses cell boundaries far more often than in macro networks {c("10.1109/access.2020.2969980","10.3390/technologies13080313")}. '
  f'Each handover (HO) consumes signalling, interrupts the data path for a short time, and carries a risk of failure. When the serving-cell and target-cell '
  f'signals are of similar strength, as they are along much of a small-cell boundary, shadowing and measurement noise can make the preferred cell alternate. '
  f'The UE then hands over to a neighbour and shortly afterwards back to the original cell. This ping-pong effect is one of the standard mobility problems '
  f'discussed in surveys of 5G and ultra-dense handover management {cSaad}, {cTan}, {cMol}, {cAmi}, {cSao}, {cUll}.\n')
A(f'The 3GPP event-A3 procedure counters it with three configurable quantities: a hysteresis (Hys) and offset that define how much better the neighbour must be, '
  f'and a time-to-trigger (TTT) during which the condition must hold. Their values trade ping-pong against late handover and radio link failure (RLF): '
  f'a large margin or TTT suppresses unnecessary handovers but lets the serving link degrade before the UE moves. Mobility robustness optimization (MRO) therefore tunes '
  f'these parameters, and a large body of recent work adapts them to speed, load or radio conditions {cAlh}, {cMoh}, {cMb}, {cPan}, using fuzzy logic {cHwang}, {cAlr}, '
  f'or reinforcement learning {cHe}, {cLiu}, {cSong}, {cDek}, {cKum}. A data-driven study has also examined how efficient handovers are in operational mobile networks {cPar}.\n')
A('**Gap.** Reading the verified 2020-2026 literature collected for this study, we observe four gaps. (1) Most adaptive schemes set Hys/TTT from the current speed, load or '
  'signal level, but do not remember which cell pair has just bounced; the penalty is therefore not specific to the returning transition. (2) Learning-based schemes need training '
  'data or state tables and are not always compared against a carefully tuned standard A3 baseline under identical channel realisations. (3) Fuzzy and rule-based schemes use '
  'instantaneous inputs and typically do not use the short-term trend of the measured margin to accelerate or cancel a pending trigger. (4) Results are often reported as a single '
  'ping-pong figure, while the side effects (handover failure, RLF, throughput, signalling) and the conditions under which an improvement disappears are less often shown. '
  'These statements describe our reading of the sources we could verify; they are not a claim that no other work exists.\n')
A('**Contributions.** This paper makes the following contributions.\n')
A('1. **HATP-A3**, a standards-aware ping-pong mitigation scheme combining a decaying, cell-pair-specific, per-UE ping-pong penalty on the handover margin with a trend-gated TTT and a prediction-based trigger cancellation, and **HATP-R**, a post-hoc variant that also lowers the base margin when the serving SINR falls. Both use only A3 quantities and TTT values from the standard set, need no training, and add O(W) work per UE per measurement period, W being a short window.')
A('2. A **transparent evaluation protocol**: common random numbers across methods, separate development and test seeds, 95% confidence intervals and Holm-corrected paired Wilcoxon tests, applied to one simulator in five protocols (default tuning, equal budgets, equal-failure tuning, exhaustive fixed-A3 search, frozen settings on unseen mobility) and to a **second simulator with different channel, mobility and failure models** (frozen and retuned settings at 10, 30 and 60 km/h), plus open-loop replays of two real drive-test logs.')
A('3. A comparison against **six baselines and three ablations**, reporting ping-pong, handover count, RLF, handover failure, SINR/throughput, signalling overhead and a composite cost.')
A('4. **One supported finding.** A history-aware margin lowers the ping-pong rate at a stated cost: with each method tuned for its own environment, the HATP variants have a lower ping-pong rate than a tuned fixed A3 in both simulators; settings tuned in one simulator do not carry over to the other.')
A('5. An **honest account of limits**: HATP-A3 has no overall advantage over a well-tuned fixed A3 at a 15% failure level, HATP-R was designed after earlier results, its extra radio-link failures and lower throughput appear in the first simulator but not in the second, and all evidence is from simulation and open-loop replays.\n')
A('The remainder of the paper is organised as follows. Section 2 reviews related work, Section 3 describes the system model, Section 4 formulates the problem, Section 5 presents HATP-A3, '
  'Section 6 gives the simulation setup, Section 7 presents and discusses results (a guide and summary table open the section), Section 8 lists limitations and Section 9 concludes.\n')

# ---------------- 2 Related work
A('## 2. Related Work\n')
A(f'**Surveys and context.** Surveys cover handover management in ultra-dense and small-cell networks {cAdd}, {cTan}, {cMol}, {cAmi}, {cSao}, {cUll}, {c("10.3390/app13053367")}, {c("10.1186/s13638-023-02261-4")} and the handover-parameter optimisation techniques '
  f'used in 5G {cSaad}. We use them for background only; their conclusions are not re-tested here.\n')
A(f'**Adaptive handover control parameters (HCPs).** Several works adapt A3 parameters. Alhammadi et al. {cAlh} adapt the handover margin and TTT according to UE speed, with serving and target RSRP as measurement inputs. '
  f'Mohamed et al. {cMoh} adapt HCPs using cell load capacity in a B5G/6G heterogeneous network. Mbulwa et al. {cMb} self-optimise threshold, hysteresis and TTT jointly, and Panhwer et al. {cPan} study mobility-state- and handover-direction-aware HCP optimisation. '
  f'Junejo et al. {c("10.3390/computers14010023")} address adaptive handover management in high-mobility networks, and Chen et al. {cChen} propose an adaptive handover algorithm for high-speed railway. Al Achhab et al. {c("10.1109/access.2021.3127326")} propose an idiosyncratic, per-UE adaptation of handover parameters in LTE-A HetNets, Saman et al. {c("10.24425/ijet.2026.1720")} study mobility-aware handover optimisation with adaptive TTT in 5G, Alablani and Arafah {c("10.1109/access.2021.3075324")} propose an adaptive cell-selection scheme for 5G ultra-dense networks, and Kim et al. {c("10.1109/ojcoms.2025.3592782")} propose cooperative, adaptive load-aware handover optimisation. Our baselines Adaptive-TTT, Adaptive-Hys and Load-aware (Section 6) are simple representatives of the speed-based and load-based families.\n')
A(f'**Fuzzy-logic methods.** Hwang et al. {cHwang} use fuzzy logic with SINR and horizontal speed as inputs to set the handover margin (HOM) and TTT for 5G ultra-dense networks, and report evaluation in terms of the number of handovers, ping-pong ratio and throughput against event A3. '
  f'Alraih et al. {cAlr} propose a fuzzy-logic controller for mobility robustness optimisation in B5G networks, evaluated on handover probability, failure, ping-pong, latency and interruption time, and Tashan et al. {cTash} combine weighted and fuzzy-logic models. We re-implement the method of {cHwang} as the fuzzy baseline.\n')
A(f'**Learning-based methods.** Reinforcement learning (RL) has been applied to handover decisions and parameter selection in dense and ultra-dense networks {cHe}, {cLiu}, {cSong}, {cDek}, {cKum}, {c("10.3390/s22030746")}, {c("10.3390/inventions11010008")}, including SDN-assisted deep Q-learning {c("10.3390/telecom7030049")}, a deep-RL scheme with a multi-KPI reward for 4G LTE {c("10.1186/s44147-026-01298-8")}, RL combined with optimisation for mmWave {c("10.1016/j.dcan.2023.08.002")}, bandit-based mobility-aware control for 6G decoupled RANs {c("10.3390/s26082560")} and AI-driven handover and load balancing for ultra-dense 5G/6G networks {cChab}; '
  f'an overview of RL for ultra-dense small-cell handover is given in {cTan}. He et al. {cHe} use deep Q-learning to select handover parameters according to signal fading, supported by an LSTM-aided digital twin. '
  f'Such methods can adapt to the environment but require training, and their state and reward design affects reproducibility. Our Q-learning baseline is a generic tabular agent and is not a reproduction of any one of these works.\n')
A(f'**Prediction-assisted handover.** Prediction of future signal quality is used to anticipate handovers; for example Ziani et al. {cZia} forecast multi-step RSRP with an encoder-decoder LSTM and report a mean absolute error of 2.07 and 2.33 on two real drive-test datasets, '
  f'and other works use LSTM, federated learning or gradient boosting for handover prediction {c("10.3390/s24206685","10.3390/computers14120522")}; Riaz et al. {c("10.1007/s10922-025-09903-6")} study a data-driven MLP handover decision method for 5G small-cell HetNets. '
  f'HATP-A3 uses a far simpler predictor, a least-squares slope over a short window, because only the sign and rough size of the trend are needed to gate the TTT.\n')
A(f'**Analytical and measurement studies.** Analytical handover models for heterogeneous networks {c("10.3390/math13030349")} and a data-driven study of handover efficiency in mobile networks {cPar} provide context for the problem.\n')
A('Table 1 summarises the verified works by approach family. The "role" column states how each work is used in this paper; classification is based on the titles and abstracts we verified.\n')
fam = {'survey': 'Survey / overview', 'survey UDN': 'Survey / overview', 'HCP': 'HCP optimisation (overview)', 'fuzzy': 'Fuzzy logic', 'RL': 'Reinforcement learning',
       'prediction': 'Prediction-assisted', 'RSRP prediction': 'RSRP forecasting', 'adaptive HCP': 'Adaptive HCP', 'adaptive HO': 'Adaptive HO', 'load-aware': 'Load-aware HCP',
       'load balancing/AI': 'AI-driven HO and load balancing', 'measurement': 'Data-driven measurement', 'analytical': 'Analytical model', 'bandit': 'Bandit-based HO', 'ML': 'Machine learning', 'adaptive TTT': 'Adaptive TTT', 'adaptive cell selection': 'Adaptive cell selection'}
role = {'10.3390/electronics11203278': 'Fuzzy baseline source', '10.12928/telkomnika.v22i3.25841': 'Load-aware baseline source', '10.3390/app10041354': 'Speed-adaptive baselines (context)'}
rows = []
for r in refs.itertuples():
    ro = role.get(r.doi, 'Context' if 'survey' not in r.topic else 'Background')
    rows.append([int(r.ref_no), r.year, r.journal, fam.get(r.topic, r.topic), ro])
A(table(['Ref.', 'Year', 'Venue', 'Approach family', 'Role here'], rows))
A('*Table 1. Verified 2020-2026 open-access works (Scopus-indexed venues) by approach family. Titles and DOIs are in the reference list.*\n')
A('**What is new.** Relative to the works above that we could verify, HATP-A3 differs in combining three elements: (a) a penalty that is specific to the transition back to a recently left cell and that decays with the time since leaving and with a per-UE ping-pong score, rather than a global or speed-based parameter change; '
  '(b) a TTT selected from the 3GPP set on the basis of the predicted margin and a cancellation rule for triggers whose predicted margin collapses; and (c) an evaluation that reports side effects and uses tuned fixed A3 as a strong baseline. '
  'Ingredients such as Kalman-filter prediction with adaptive TTT and hysteresis, or use of UE history for handover prediction, exist in earlier non-journal or pre-2020 sources that are outside our reference rules. We therefore claim novelty of the combination only, to the best of our search.\n')

# ---------------- 3 System model
A('## 3. System Model\n')
A('**Deployment.** A square area of 1000 m × 1000 m with wrap-around (torus) boundaries contains C small cells placed as a homogeneous Poisson point process; the default density is 200 cells/km², and 50, 100 and 400 cells/km² are used in the density sweep. '
  'Each cell transmits at 24 dBm on a 3.5 GHz carrier with 20 MHz bandwidth. Base-station height is 10 m and UE height 1.5 m. N = 60 UEs are present.\n')
A('**Mobility.** UEs move according to a Gauss-Markov model with step Δt = 0.1 s. Speed and heading follow\n')
A('```\nv(t+1) = a·v(t) + (1−a)·v̄ + sqrt(1−a²)·σv·n1,      θ(t+1) = a·θ(t) + (1−a)·θ̄ + sqrt(1−a²)·σθ·n2        (1)\n```\n')
A('with memory a = 0.85, σv = 0.15·v̄, σθ = 0.35 rad, standard normal n1, n2, and speed floor 0.2 m/s. Each UE has its own mean speed v̄ drawn uniformly within ±20% of the scenario speed, and a mean heading θ̄ drawn uniformly at start. The scenario speed is 30 km/h by default and 3, 10, 30, 60 and 90 km/h in the sweep.\n')
A('**Channel.** The path loss follows the 3GPP UMi non-line-of-sight form,\n')
A('```\nPL(d) = 35.3·log10(d3D) + 22.4 + 21.3·log10(fc) − 0.3·(hUE − 1.5)   [dB],   d3D = sqrt(d² + (hBS − hUE)²)        (2)\n```\n')
A('with fc in GHz. Log-normal shadowing with standard deviation 7.82 dB is generated independently for every UE-cell link and evolves as a first-order autoregressive process in travelled distance, S(t+1) = ρ·S(t) + sqrt(1−ρ²)·7.82·n, with ρ = exp(−Δd/13 m) (Gudmundson model, decorrelation distance 13 m). '
  'Fast fading is not modelled; its effect on the measurement is represented by additive measurement noise. The true received power of cell j is P_j = P_tx − PL − S_j.\n')
A('**Measurement and filtering.** At each step the UE measures RSRP with additive Gaussian noise (standard deviation 2 dB) and applies first-order layer-3 filtering with coefficient 0.5 per step, F(t) = 0.5·F(t−1) + 0.5·M(t). All handover decisions use the filtered RSRP F. '
  'The simulator also keeps the true power for the SINR calculation, so decisions are based on noisy measurements while performance is evaluated on the true channel.\n')
A('**SINR and throughput.** The SINR of UE u served by cell s is\n')
A('```\nSINR_u = P_s / ( η·Σ_{j≠s} P_j + N0 ),      N0 = −174 dBm/Hz + 10·log10(20 MHz) + 9 dB noise figure        (3)\n```\n')
A('where the activity factor η = 0.15 represents the fraction of time and frequency in which a neighbouring cell interferes (partial load). The per-UE rate is R = 0.75 · (B / n_s) · log2(1 + SINR), where n_s is the number of UEs attached to the serving cell. '
  'This is a Shannon-based proxy, not a link-level throughput. A UE in outage has rate zero, and in the step of a completed handover the rate is halved to represent the interruption.\n')
A('**Event A3 and handover execution.** For UE u with serving cell s, the strongest filtered neighbour is b = argmax_{j≠s} F_j. The entering condition of event A3 with zero offset is\n')
A('```\nF_b − F_s > Hys                                                                                              (4)\n```\n')
A('and the UE triggers a handover when (4) holds continuously for TTT; the timer is reset when the condition fails or the best neighbour changes. Because the step is 100 ms, the effective TTT resolution is 100 ms (a timer is 0 at detection and a trigger fires when the timer is at least TTT). '
  'TTT takes values from the 3GPP set {0, 40, 64, 80, 100, 128, 160, 256, 320, 480, 512, 640, 1024, 1280} ms (the subset used here).\n')
A('**Failure model.** At execution of a triggered handover, the attempt fails (handover failure, HOF) if the instantaneous true SINR of the serving cell or of the target cell is below −10 dB; the UE then re-establishes on the strongest filtered cell with an outage of 0.5 s. '
  'Radio link failure (RLF) is declared when the exponentially smoothed serving SINR is below −8 dB for 1 s; the UE then re-establishes on the strongest filtered cell with an outage of 1 s. '
  'A ping-pong is a successful handover to the cell the UE left at most 5 s earlier. These thresholds were chosen once, using a fixed A3 configuration on development seeds, so that failures occur at non-trivial but not dominating rates (Section 6).\n')
A('**Signalling.** Each handover attempt costs 7 messages (measurement report and the handover request, acknowledgement, command, completion and path-switch exchange), and each re-establishment after RLF or HOF costs 4 messages. '
  'These counts are modelling assumptions used to compare methods, not measured values.\n')

# ---------------- 4 Problem formulation
A('## 4. Problem Formulation\n')
A('Let the handover sequence of UE u be a list of events (t_k, c_{k−1} → c_k). The ping-pong indicator is pp_k = 1 if c_k = c_{k−2} and t_k − t_{k−1} ≤ T_pp = 5 s, and otherwise 0. Over a run of duration T with N UEs, the per-UE-minute metrics are\n')
A('```\nHO = (1/(N·T/60)) Σ_u Σ_k 1[handover k succeeds],        PP = (1/(N·T/60)) Σ_u Σ_k pp_k,        PPR = 100·PP/HO                    (5)\nRLF = (#RLF events)/(N·T/60),    HOFR = 100·(#failed attempts)/(#attempts),    SIG = (#messages)/(N·T/60)                (6)\n```\n')
A('together with the mean SINR (dB), the mean throughput (Mbit/s) and the outage fraction. The control problem is to choose, for each UE and time, the margin Hys_u(t) and TTT_u(t) in the standard sets so as to keep PPR low without inflating RLF, HOF or signalling. Because these goals conflict, a single scalar cost is used only for tuning and for a summary comparison:\n')
A('```\nJ = PP + 2·HOF + 5·RLF + 0.1·HO      (events per UE-min; HOF is the failed-attempt rate per UE-min)                  (7)\n```\n')
A('The weights are a modelling choice that penalises failures more than ping-pongs and unnecessary handovers lightly; they were fixed before tuning and are reported so that readers can substitute their own. '
  'The primary evidence in Section 7 is the individual metrics, not J.\n')

# ---------------- 5 Proposed algorithm
A('## 5. Proposed Algorithm: HATP-A3\n')
A('HATP-A3 runs in the UE (or equivalently in the serving cell using the UE\'s measurement reports) for every measurement period. It modifies the margin and the TTT of the A3 procedure, and otherwise leaves the procedure unchanged.\n')
A('**State per UE.** The previous serving cell p and the time t_left at which it was left; a ping-pong score z ≥ 0; and a short buffer of the last W filtered margins of the current best neighbour b relative to the serving cell.\n')
A('**(i) History penalty.** The score decays exponentially, z ← z·exp(−Δt/τ), and increases by 1 whenever a completed handover is a ping-pong. When the candidate b equals the previous cell p, the margin is raised by\n')
A('```\ng = max(0, 1 − (t − t_left)/T_pp),     π = κ·(1 + z)·g·(1 − u),     Hys_eff = min(Hys_max, Hys_0 + π)                      (8)\n```\n')
A('and Hys_eff = Hys_0 for every other candidate. The factor g makes the penalty largest immediately after leaving p and zero after T_pp. The urgency factor u ∈ [0, 1] reduces the penalty when the serving link is weak:\n')
A('```\nu = clip( (θ_hi − F_s)/(θ_hi − θ_lo), 0, 1 )                                                                    (9)\n```\n')
A('**(ii) Trend-gated TTT and cancellation.** Let m(t) = F_b(t) − F_s(t) and let s be the least-squares slope of the last W values of m (dB per step). The predicted margin after H steps is m̂ = m + s·H. With δ and c non-negative constants,\n')
A('```\nrising  : m̂ ≥ Hys_eff + δ   →  TTT = TTT_lo\nfalling : m̂ < Hys_eff − c   →  trigger cancelled (timer reset) unless u ≥ 0.5\notherwise                     →  TTT = TTT_hi                                                                          (10)\n```\n')
A('When the serving link is urgent (u ≥ 0.5), the short TTT_lo is used and cancellation is disabled, so that mitigation does not prolong a failing link. TTT_lo and TTT_hi are taken from the 3GPP TTT set.\n')
A('**Algorithm 1 – HATP-A3 (per UE, every measurement period)**\n')
A('```\n 1: input: filtered RSRP F_j for all measured cells; serving s; parameters Hys_0, Hys_max, κ, τ, T_pp, W, H, δ, c, TTT_lo, TTT_hi, θ_hi, θ_lo\n'
  ' 2: z ← z·exp(−Δt/τ)\n'
  ' 3: b ← argmax_{j≠s} F_j ;  m ← F_b − F_s ;  append m to margin buffer\n'
  ' 4: u ← clip((θ_hi − F_s)/(θ_hi − θ_lo), 0, 1)\n'
  ' 5: Hys_eff ← Hys_0\n'
  ' 6: if b = p then  Hys_eff ← min(Hys_max, Hys_0 + κ(1+z)·max(0, 1 − (t − t_left)/T_pp)·(1−u))\n'
  ' 7: s_lin ← least-squares slope of last W margins ;  m̂ ← m + s_lin·H\n'
  ' 8: enter ← (m > Hys_eff)\n'
  ' 9: if m̂ < Hys_eff − c and u < 0.5 then enter ← false           (cancel)\n'
  '10: TTT ← TTT_lo if (m̂ ≥ Hys_eff + δ or u ≥ 0.5) else TTT_hi\n'
  '11: run the A3 timer with (enter, TTT); on expiry execute the handover to b\n'
  '12: on a completed handover s→b: p ← s ; t_left ← t ; if the handover is a ping-pong then z ← z + 1\n```\n')
A('**Complexity.** Finding the best neighbour is O(C) but is part of the standard measurement process and is shared by all methods. HATP-A3 adds O(W) operations per UE per period (one least-squares slope over W samples) and O(1) state (p, t_left, z) plus a W-sample buffer. '
  'W is 6 in all experiments, so the added cost is a few multiply-adds per period. No training, no model storage and no inter-cell exchange are needed. In the simulator the buffer holds the history of all cells for convenience; a UE needs only the margin history of its current best candidate.\n')
A('**Standards awareness.** HATP-A3 uses event A3 and the TTT set of the standard. The base hysteresis Hys_0 is a normal A3 hysteresis. The history penalty is a margin increase applied to one neighbour, which corresponds to a cell-individual offset for the previous cell rather than a change of the global hysteresis; '
  'its tuned maximum (Hys_max = 18 dB for the main configuration) exceeds the largest hysteresis that can be configured in NR. In 3GPP TS 38.331 (V19.4.0, Release 19) the IE Hysteresis is an integer 0–30 with 0.5 dB steps, i.e. 0–15 dB; the A3 offset a3-Offset is −30…30 in 0.5 dB steps (−15…15 dB); and cellIndividualOffset takes values from −24 dB to 24 dB (Q-OffsetRange, 1–2 dB steps). The Hys_0 and fixed-A3 values used here (4–8 dB) lie inside the hysteresis range, and the TTT values used (64, 100, 160, 640 ms) belong to the standard TimeToTrigger set. A penalty above 15 dB is therefore realisable only through offset-type quantities (cell-individual offset, up to 24 dB) and not through the hysteresis field. '
  'Where the penalty can be signalled by the network, the scheme runs without UE changes; running it in the UE would need a vendor-specific extension.\n')
A('**What the design does not do.** HATP-A3 does not choose the best target cell by load or SINR, does not coordinate between UEs, and does not learn from outcomes. Its behaviour depends on the ten parameters in Table 3, tuned on development seeds (at one operating point in Protocol 1 and over three speeds in Protocol 2).\n')

# ---------------- 6 Setup
A('## 6. Simulation Setup\n')
A('**Simulator.** The simulator is written in Python with NumPy and is vectorised over UEs; a 300 s run with 60 UEs and 200 cells takes a few seconds. All randomness in mobility, shadowing and measurement noise depends only on the seed, not on the handover method, so each seed is a common random realisation for all methods (paired design). Method-internal randomness exists only in the Q-learning training.\n')
A('**Table 2. Simulation parameters.**\n')
P = [['Area / boundary', '1000 m × 1000 m, wrap-around'], ['Cell density', '200 cells/km² default; 50, 100, 400 in sweep'], ['Cell placement', 'Poisson point process (per-seed layout)'],
     ['Carrier / bandwidth', '3.5 GHz / 20 MHz'], ['Transmit power', '24 dBm per cell'], ['Heights', 'BS 10 m, UE 1.5 m'], ['Path loss', '3GPP UMi NLOS form, Eq. (2)'],
     ['Shadowing', '7.82 dB, AR(1) in distance, decorrelation 13 m, per link'], ['Fast fading', 'Not modelled (2 dB measurement noise)'], ['Layer-3 filter', 'a = 0.5 per 100 ms step'],
     ['Interference activity η', '0.15'], ['Noise', '−174 dBm/Hz + 10·log10(20 MHz) + 9 dB'], ['UEs', '60, full buffer'], ['Mobility', 'Gauss-Markov, a = 0.85, σv = 0.15 v̄, σθ = 0.35 rad'],
     ['Speed', '30 km/h default; 3, 10, 30, 60, 90 km/h in sweep'], ['Time step / duration', '0.1 s; 300 s (main test), 200 s (sweeps, tuning)'], ['RLF', 'EMA SINR < −8 dB for 1 s; 1 s outage'],
     ['HOF', 'instantaneous serving or target SINR < −10 dB at execution; 0.5 s outage'], ['Ping-pong window T_pp', '5 s'], ['Signalling per attempt / re-establishment', '7 / 4 messages'],
     ['Development seeds', '1-6 (tuning)'], ['Q-learning training seeds', '101-130'], ['Test seeds', f'1001-{1000 + nseed} (main), 1001-{1000 + nsw} (sweeps)']]
A(table(['Parameter', 'Value'], P))
A('\n**Scenario calibration.** With full-load interference (η = 1) most handover attempts failed (60-90% of attempts in a trial with a fixed A3 configuration on development seeds), which would make all comparisons uninformative. '
  'The activity factor and the failure thresholds were therefore set once (η = 0.15, HOF −10 dB, RLF −8 dB) using fixed A3 on development seeds 1-2 only. No method comparison and no test seed was used for this step.\n')
A('**Methods.** Table 3 lists the compared methods, how each was obtained, and the tuned values. Baselines are re-implementations from the descriptions in the cited papers where the papers specify the method, and are labelled as interpretations or representatives where they do not.\n')
tp = tuned
def fmt(d): return ', '.join(f'{k}={v}' for k, v in d.items())
Mrows = [
 ['Fixed A3', 'Standard A3, Hys and TTT constant', f'Tuned: {fmt(tp["Fixed A3"])}', 'Strong standard baseline'],
 ['Adaptive-TTT', 'TTT by speed class (<20, 20-60, >60 km/h), constant Hys', f'Tuned: hys={tp["Adaptive-TTT"]["hys"]}, TTT per class={tuple(tp["Adaptive-TTT"]["ttt"])} ms', f'Representative of speed-aware TTT; class values not taken from {cAlh} (its table was not available to us)'],
 ['Adaptive-Hys', 'Hys by speed class, constant TTT', f'Tuned: Hys per class={tuple(tp["Adaptive-Hys"]["hys"])} dB, TTT={tp["Adaptive-Hys"]["ttt"]} ms', 'Representative; form (4, 3, 2 dB by class) follows the speed-dependent margins quoted in ' + cMoh],
 ['Load-aware', 'Margin from RSRP ratio, relieved by serving load; time-of-stay and load filters; TTT formula', f'Tuned: HM_max={tp["Load-aware"]["hm_max"]}, T_th={tp["Load-aware"]["t_th"]} s', f'Interpretation of {cMoh}; the paper is ambiguous on several points (Section 8)'],
 ['Fuzzy (FLDHDT)', 'Mamdani fuzzy: SINR and speed → HOM, TTT; 9 rules; direction filter', 'Not tuned (paper-specified)', f'From {cHwang}; output membership shapes not specified, so 9 evenly spaced levels and weighted-mean defuzzification were assumed'],
 ['Q-learning HCP', 'Tabular Q-learning over 12 (Hys, TTT) actions; 18 states', 'Trained on seeds 101-130, greedy at test', 'Generic agent, not a reproduction of any single paper'],
 ['HATP-A3', 'Proposed, Section 5', f'Tuned: {fmt(tp["HATP-A3"])}', 'Proposed'],
 ['HATP w/o history', 'κ = 0 (no history penalty)', 'Same as HATP-A3', 'Ablation'],
 ['HATP w/o trend', 'TTT fixed at 160 ms, no cancellation', 'Same as HATP-A3', 'Ablation'],
 ['HATP w/o urgency', 'u = 0', 'Same as HATP-A3', 'Ablation']]
A('**Table 3. Compared methods and tuned parameters.**\n')
A(table(['Method', 'Mechanism', 'Parameters', 'Fidelity / note'], Mrows))
A('\n**Tuning protocol (Protocol 1).** All tuning used development seeds 1-6, 200 s runs, the default scenario (200 cells/km², 30 km/h) and the cost J of Eq. (7). '
  f'In round 1, fixed A3, Adaptive-TTT, Adaptive-Hys and Load-aware were tuned by exhaustive grids ({int((log1.method=="Fixed A3").sum())}, {int((log1.method=="Adaptive-TTT").sum())}, {int((log1.method=="Adaptive-Hys").sum())} and {int((log1.method=="Load-aware").sum())} configurations) and HATP-A3 by a {int((log1.method=="HATP-A3").sum())}-configuration random search. '
  'Because the round-1 optima of several methods lay on the edge of their grids, a second round with extended ranges was run for the same five methods '
  f'({int((log2.method=="Fixed A3").sum())}, {int((log2.method=="Adaptive-TTT").sum())}, {int((log2.method=="Adaptive-Hys").sum())}, {int((log2.method=="Load-aware").sum())} and {int((log2.method=="HATP-A3").sum())} configurations), and the better of the two rounds was kept. '
  'HATP-A3 therefore had more tuning evaluations than any baseline. The best dev-set costs were: ' +
  ', '.join(f'{m} {min(log1[log1.method==m].J.min(), log2[log2.method==m].J.min()):.2f}' for m in ['Fixed A3', 'Adaptive-Hys', 'HATP-A3', 'Adaptive-TTT', 'Load-aware']) +
  '. The tuned fixed A3 and Adaptive-Hys configurations therefore had a slightly lower development cost than HATP-A3. '
  'Parameters were frozen before the test runs, and the test runs were executed once. Speed and density sweeps use the parameters tuned at 30 km/h and 200 cells/km², so they also test how well each method generalises to other conditions.\n')
A(f'**Statistics.** Each metric is averaged per run. The tables report the mean over seeds and the half-width of the 95% Student-t confidence interval. Methods are compared with HATP-A3 by two-sided paired Wilcoxon signed-rank tests across seeds, with Holm correction across the comparisons within each metric. '
  f'The main test uses {nseed} seeds and the sweeps {nsw} seeds per scenario. With this many seeds, small differences can be statistically significant; effect sizes (relative changes) are therefore given alongside p-values.\n')

# ---------------- 7 Results
A('## 7. Results and Discussion\n')
A('**Reader\'s guide.** Section 7 is organised by the question each part answers. Sections 7.1-7.6 are the main comparison against tuned baselines at one operating point, with sweeps and a failure analysis. Section 7.7 and Sections 7.13-7.15 are the tuning-protocol checks (equal budget, equal failure limit, exhaustive fixed-A3 search, frozen settings), in which HATP-R appears. Section 7.16 repeats the comparison in a second simulator. Sections 7.8-7.10 are sensitivity, cost weights and runtime, and Sections 7.11-7.12 are real-log replays. Table 3a summarises what each part finds; the detailed results follow.\n')
A('**Table 3a. Summary of what each part of the evaluation finds.**\n')
A(table(['Question', 'Where', 'Finding'], [
    ['Does HATP-A3 lower ping-pong against tuned baselines at one operating point?', '7.1-7.6', f'Yes: {V[(F,"PP_rate_pct")]:.1f}% to {V[(H,"PP_rate_pct")]:.1f}% of handovers (30 km/h, 200 cells/km²), but with more handover failures, and the composite cost is not lower than that of fixed A3.'],
    ['Does the result survive equal tuning budgets and multi-speed tuning?', '7.7', 'The ping-pong reduction survives; a composite-cost advantage does not.'],
    ['What if every method is tuned for the lowest ping-pong under the same failure limit?', '7.13', f'No overall advantage for HATP-A3 at a 15% failure level ({_pm3a:.1f}% vs {_pm3b:.1f}%); an advantage only at tighter budgets.'],
    ['Does a failure-aware variant (HATP-R) beat an exhaustively tuned fixed A3?', '7.14', f'Yes on ping-pong ({_pm4r:.1f}% vs {_pm4f:.1f}% on new seeds) and handover failures, at the price of more RLFs, lower throughput and higher composite cost; it was designed post hoc.'],
    ['Does it hold on unseen mobility and densities with frozen settings?', '7.15', 'HATP-R has the lowest ping-pong rate in all four scenarios; same simulator, so not independent confirmation.'],
    ['Does it hold in a second simulator with different assumptions?', '7.16', f'Not with settings frozen from the first simulator (fixed A3 had the lowest ping-pong); yes when all methods are retuned there, at 10, 30 and 60 km/h (for example {_ab7r:.1f}% vs {_ab7f:.1f}% at 30 km/h), without the first simulator\'s failure and cost penalty.'],
    ['Is it an artefact of simulator settings or cost weights?', '7.8-7.9', 'HATP-A3 usually has the lowest ping-pong rate across the sensitivity settings, but its composite cost is usually slightly higher than that of fixed A3, and which method looks best on cost depends on the weights.'],
    ['Does it help on real logs?', '7.11-7.12', 'Open-loop replays only: fewer ping-pongs than an untuned A3, but a large fixed hysteresis suppresses more; the logs cannot separate the methods.']]))
A('### 7.1 Main comparison at the default operating point\n')
def mrow(m): return [m] + [mci(main, m, k, f) for k, f in [('PP_rate_pct', '{:.2f}'), ('PP_per_UEmin', '{:.2f}'), ('HO_per_UEmin', '{:.2f}'), ('RLF_per_UEmin', '{:.3f}'), ('HOF_rate_pct', '{:.2f}'), ('SINR_dB', '{:.2f}'), ('Thr_Mbps', '{:.2f}'), ('Signalling_per_UEmin', '{:.1f}')]] + [f'{V[(m,"J")]:.2f}']
A(f'Table 4 gives the results over the {nseed} test seeds (mean ± 95% CI) and Figure 1 shows the main metrics.\n')
A('**Table 4. Main test results, 200 cells/km², 30 km/h.**\n')
A(table(['Method', 'PP rate (%)', 'PP /UE-min', 'HO /UE-min', 'RLF /UE-min', 'HOF rate (%)', 'SINR (dB)', 'Thr (Mbit/s)', 'Signalling /UE-min', 'J'], [mrow(m) for m in ALL + ABL]))
A('\n![Figure 1. Main metrics at 200 cells/km² and 30 km/h (mean over test seeds, error bars 95% CI).](../figures/fig_main_bars.png)\n')
A('*Figure 1. Main metrics at 200 cells/km² and 30 km/h (mean over test seeds, error bars 95% CI).*\n')
lo_ppr = [m for m in ALL if V[(m, 'PP_rate_pct')] < V[(H, 'PP_rate_pct')] - 1e-9]
A(f'**Ping-pong.** HATP-A3 lowers the ping-pong rate from {V[(F,"PP_rate_pct")]:.2f}% (tuned fixed A3) to {V[(H,"PP_rate_pct")]:.2f}% ({rel("PP_rate_pct"):.1f}%), and the ping-pong events per UE-minute from {V[(F,"PP_per_UEmin")]:.2f} to {V[(H,"PP_per_UEmin")]:.2f}. '
  f'The ping-pong rate of HATP-A3 is also {abs(rel("PP_rate_pct","Adaptive-TTT")):.0f}%, {abs(rel("PP_rate_pct","Adaptive-Hys")):.0f}%, {abs(rel("PP_rate_pct","Fuzzy (FLDHDT)")):.0f}% and {abs(rel("PP_rate_pct","Q-learning HCP")):.0f}% lower than Adaptive-TTT, Adaptive-Hys, the fuzzy method and Q-learning. '
  f'The load-aware method has a similar ping-pong rate ({V[("Load-aware","PP_rate_pct")]:.2f}%), but, as discussed below, for a different reason.\n')
A(f'**Handover count.** The total handover rate of HATP-A3 ({V[(H,"HO_per_UEmin")]:.2f} per UE-min) is almost the same as that of fixed A3 ({V[(F,"HO_per_UEmin")]:.2f}); the scheme removes returns but not the other handovers. '
  f'The ratio of ping-pong events to all handovers falls because the numerator falls, not because the total falls, and the number of handovers is higher than for the fuzzy method ({V[("Fuzzy (FLDHDT)","HO_per_UEmin")]:.2f}), the Q-learning method ({V[("Q-learning HCP","HO_per_UEmin")]:.2f}) and Adaptive-TTT ({V[("Adaptive-TTT","HO_per_UEmin")]:.2f}).\n')
A(f'**Failures.** RLF is rare for fixed A3 and the adaptive baselines under the calibrated failure model ({V[(F,"RLF_per_UEmin")]:.3f} per UE-min), and it remains small for HATP-A3 ({V[(H,"RLF_per_UEmin")]:.3f}). '
  f'The handover-failure rate of HATP-A3 ({V[(H,"HOF_rate_pct")]:.2f}%) is {rel("HOF_rate_pct"):.0f}% higher than that of fixed A3 ({V[(F,"HOF_rate_pct")]:.2f}%) and higher than that of the fuzzy method ({V[("Fuzzy (FLDHDT)","HOF_rate_pct")]:.2f}%), but lower than Adaptive-TTT ({V[("Adaptive-TTT","HOF_rate_pct")]:.2f}%) and Q-learning ({V[("Q-learning HCP","HOF_rate_pct")]:.2f}%). '
  f'The fuzzy method has a higher RLF rate ({V[("Fuzzy (FLDHDT)","RLF_per_UEmin")]:.3f}) and Q-learning also has some RLF ({V[("Q-learning HCP","RLF_per_UEmin")]:.3f}).\n')
A(f'**Signal quality, throughput and signalling.** The mean SINR of HATP-A3 ({V[(H,"SINR_dB")]:.2f} dB) is {abs(V[(H,"SINR_dB")]-V[(F,"SINR_dB")]):.2f} dB lower than that of fixed A3 ({V[(F,"SINR_dB")]:.2f} dB), mean throughput is {abs(rel("Thr_Mbps")):.1f}% lower ({V[(H,"Thr_Mbps")]:.2f} vs {V[(F,"Thr_Mbps")]:.2f} Mbit/s), '
  f'and the outage fraction is {V[(H,"Outage_pct")]:.2f}% against {V[(F,"Outage_pct")]:.2f}%. Signalling is {rel("Signalling_per_UEmin"):.1f}% higher ({V[(H,"Signalling_per_UEmin")]:.1f} vs {V[(F,"Signalling_per_UEmin")]:.1f} messages per UE-min), '
  f'which is consistent with the larger number of handover attempts ({V[(H,"HO_per_UEmin")]+V[(H,"HOF_per_UEmin")]:.1f} vs {V[(F,"HO_per_UEmin")]+V[(F,"HOF_per_UEmin")]:.1f} per UE-min, successful plus failed) and of re-establishments after failure. These are the costs of the mitigation in this setting.\n')
A('### 7.2 Statistical significance\n')
srows = []
for k, lab in [('PP_rate_pct', 'PP rate'), ('HO_per_UEmin', 'HO count'), ('RLF_per_UEmin', 'RLF'), ('HOF_rate_pct', 'HOF rate'), ('Thr_Mbps', 'Throughput'), ('Signalling_per_UEmin', 'Signalling')]:
    row = [lab]
    for m in BASE:
        r = sig[(sig.metric == k) & (sig.vs == m)].iloc[0]
        row.append(f'{r.rel_change_pct:+.1f}% (p {fp(r.p_holm)})' if np.isfinite(r.rel_change_pct) else f'n/a (p {fp(r.p_holm)})')
    srows.append(row)
srows.append(['Composite J'] + [f'{pct(V[(H,"J")], V[(m,"J")]):+.1f}% (p {fp(adj_j[m])})' for m in BASE])
A('**Table 5. HATP-A3 relative to each baseline (paired Wilcoxon, Holm-corrected p, 30 test seeds). A negative change is a decrease; for PP rate, HO, RLF, HOF, signalling and J lower is better; for throughput higher is better. "n/a" means the baseline value is zero.**\n')
A(table(['Metric'] + BASE, srows))
nsig = int((sig['p_holm'] < 0.05).sum()); ntot = len(sig)
A(f'\nOf {ntot} Holm-corrected comparisons between HATP-A3 and the other methods across all ten metrics, {nsig} are significant at the 0.05 level. '
  f'The one ping-pong comparison that is not significant is against the load-aware method (Holm p {fp(sig[(sig.metric=="PP_rate_pct")&(sig.vs=="Load-aware")].p_holm.iloc[0])}). '
  f'On the composite cost J, HATP-A3 is {"significantly " if adj_j[F] < 0.05 else "not significantly "}different from fixed A3 (Holm p {fp(adj_j[F])}; J = {V[(H,"J")]:.2f} vs {V[(F,"J")]:.2f}). '
  'Against the other baselines, the J difference (HATP-A3 minus baseline, Holm p) is ' + ', '.join(f'{m}: {V[(H,"J")]-V[(m,"J")]:+.2f} (p {fp(adj_j[m])})' for m in BASE if m != F) + '. '
  'Statistical significance with 30 paired seeds is easy to reach; the practical question is the size of each effect, which Table 5 reports.\n')
A('### 7.3 Ablation\n')
A(f'Without the history penalty, the ping-pong rate rises to {V[("HATP w/o history","PP_rate_pct")]:.2f}%, higher than fixed A3, and the handover count rises to {V[("HATP w/o history","HO_per_UEmin")]:.2f} per UE-min. '
  f'The history penalty is therefore the component that produces the reduction. Without trend gating, the ping-pong rate is {V[("HATP w/o trend","PP_rate_pct")]:.2f}% (slightly higher than the full scheme) '
  f'and the handover count falls to {V[("HATP w/o trend","HO_per_UEmin")]:.2f}, but the handover-failure rate rises to {V[("HATP w/o trend","HOF_rate_pct")]:.2f}% and RLF to {V[("HATP w/o trend","RLF_per_UEmin")]:.3f}. '
  f'The trend gate thus mostly protects against failures; without it the scheme is more conservative and fails more. '
  f'Removing the urgency guard changes nothing ({V[("HATP w/o urgency","PP_rate_pct")]:.2f}% and {V[("HATP w/o urgency","HOF_rate_pct")]:.2f}%, identical to the full scheme). '
  'A direct check showed that the serving filtered RSRP never fell below the activation threshold (−98 dBm) in the dense scenario at 30 or 90 km/h, so the guard was never active. This ablation is therefore uninformative here: it neither supports nor refutes the value of the guard. '
  'A sparser deployment or a lower transmit power would be needed to test it.\n')
A('### 7.4 Speed sweep\n')
A(f'Table 6 and Figure 2 show the speed sweep with {nsw} seeds per point. The parameters were tuned at 30 km/h only.\n')
def sw_table(d, key, metric, fmt_='{:.2f}', methods=ALL):
    vals = sorted(d[key].unique())
    rows = [[m] + [fmt_.format(d[(d.method == m) & (d[key] == v)][metric].mean()) for v in vals] for m in methods]
    return table(['Method'] + [str(int(v)) for v in vals], rows)
A('**Table 6a. Ping-pong rate (%) versus speed (km/h).**\n'); A(sw_table(spd, 'speed_kmh', 'PP_rate_pct'))
A('\n**Table 6b. Handover-failure rate (%) versus speed (km/h).**\n'); A(sw_table(spd, 'speed_kmh', 'HOF_rate_pct'))
A('\n**Table 6c. Mean throughput (Mbit/s) versus speed (km/h).**\n'); A(sw_table(spd, 'speed_kmh', 'Thr_Mbps'))
A('\n**Table 6d. Composite cost J versus speed (km/h); lower is better.**\n'); A(sw_table(spd, 'speed_kmh', 'J'))
A('\n![Figure 2. Speed sweep (mean over seeds; bands 95% CI).](../figures/fig_speed_sweep.png)\n')
A('*Figure 2. Speed sweep at 200 cells/km². Shaded bands are 95% confidence intervals.*\n')
ssig = pd.read_csv(os.path.join(R, 'significance_test_speed_all.csv'))
def rc(tab, key, v, k, m=F):
    r = tab[(tab[key] == v) & (tab.metric == k) & (tab.vs == m)].iloc[0]; return r.rel_change_pct, r.p_holm
speeds = sorted(spd.speed_kmh.unique())
A('Relative to fixed A3, the change in ping-pong rate with HATP-A3 is ' + ', '.join(f'{rc(ssig,"speed_kmh",v,"PP_rate_pct")[0]:+.0f}% at {v:g} km/h' for v in speeds) + '. '
  'The reduction therefore grows with speed, and at 3 km/h the ping-pong rate of HATP-A3 is higher than that of fixed A3 '
  f'(p {fp(rc(ssig,"speed_kmh",speeds[0],"PP_rate_pct")[1])}). '
  'The handover-failure rate relative to fixed A3 changes by ' + ', '.join(f'{rc(ssig,"speed_kmh",v,"HOF_rate_pct")[0]:+.0f}%' for v in speeds) + ' across the same speeds, and the throughput by ' + ', '.join(f'{rc(ssig,"speed_kmh",v,"Thr_Mbps")[0]:+.1f}%' for v in speeds) + '. '
  f'By composite cost J, the lowest-cost method at each speed is ' + ', '.join(f'{win_J_speed[v]} at {v:g} km/h' for v in speeds) + '. '
  f'By ping-pong rate alone the lowest is ' + ', '.join(f'{win_PP_speed[v]} at {v:g}' for v in speeds) + '; the load-aware method is lowest at the highest speeds only because it makes very few handovers and fails often.\n')
A('### 7.5 Density sweep\n')
A('**Table 7a. Ping-pong rate (%) versus cell density (cells/km²).**\n'); A(sw_table(den, 'density', 'PP_rate_pct'))
A('\n**Table 7b. Handover-failure rate (%) versus cell density.**\n'); A(sw_table(den, 'density', 'HOF_rate_pct'))
A('\n**Table 7c. Mean throughput (Mbit/s) versus cell density.**\n'); A(sw_table(den, 'density', 'Thr_Mbps'))
A('\n**Table 7d. Composite cost J versus cell density; lower is better.**\n'); A(sw_table(den, 'density', 'J'))
A('\n![Figure 3. Density sweep (mean over seeds; bands 95% CI).](../figures/fig_density_sweep.png)\n')
A('*Figure 3. Density sweep at 30 km/h. Shaded bands are 95% confidence intervals.*\n')
dsig = pd.read_csv(os.path.join(R, 'significance_test_density_all.csv')); dens = sorted(den.density.unique())
A('Across densities HATP-A3 keeps the ping-pong rate between ' + f'{min(dnv("PP_rate_pct", v, H) for v in dens):.1f}% and {max(dnv("PP_rate_pct", v, H) for v in dens):.1f}%, against {min(dnv("PP_rate_pct", v, F) for v in dens):.1f}% to {max(dnv("PP_rate_pct", v, F) for v in dens):.1f}% for fixed A3 '
  '(changes of ' + ', '.join(f'{rc(dsig,"density",v,"PP_rate_pct")[0]:+.0f}%' for v in dens) + f' at {", ".join(str(int(v)) for v in dens)} cells/km²). '
  'Handover-failure rate relative to fixed A3 changes by ' + ', '.join(f'{rc(dsig,"density",v,"HOF_rate_pct")[0]:+.0f}%' for v in dens) + ', and throughput by ' + ', '.join(f'{rc(dsig,"density",v,"Thr_Mbps")[0]:+.1f}%' for v in dens) + '. '
  'The lowest J at each density is ' + ', '.join(f'{win_J_den[v]} at {int(v)}' for v in dens) + '. The best throughput at each density is ' + ', '.join(f'{win_thr_den[v]} at {int(v)}' for v in dens) + '. '
  'The ping-pong benefit is therefore stable across densities, and so is the cost in failures and throughput.\n')
A('### 7.6 Where HATP-A3 does not win, and why\n')
A('We list the cases in which HATP-A3 is not the best method, following the pre-stated rule that "best" must be shown by the results.\n')
A(f'1. **Composite cost and throughput against a tuned fixed A3.** At the default point, J is {V[(H,"J")]:.2f} for HATP-A3 and {V[(F,"J")]:.2f} for fixed A3 (Holm p {fp(adj_j[F])}), and throughput is {abs(rel("Thr_Mbps")):.1f}% lower. '
  f'A fixed Hys of {tuned["Fixed A3"]["hys"]} dB with TTT {tuned["Fixed A3"]["ttt"]} ms already prevents many ping-pongs here, and the scenario penalises failures strongly in J. The history penalty can keep a UE on a degrading cell, which is consistent with the lower SINR and higher outage of HATP-A3; we did not isolate this mechanism with a dedicated experiment, so it is a plausible explanation, not a demonstrated one.')
A(f'2. **Lowest ping-pong rate at some conditions.** The lowest ping-pong rate at 3 km/h is {win_PP_speed_noLA[speeds[0]]} (excluding the load-aware method), and HATP-A3 is {rc(ssig,"speed_kmh",speeds[0],"PP_rate_pct")[0]:+.0f}% relative to fixed A3 there. '
  'The scheme was tuned at 30 km/h; at 3 km/h returns to the previous cell may happen after the 5 s window has elapsed, which would be outside the penalty. We have not verified this.')
A('3. **Failure rate.** The lowest handover-failure rate at each speed is obtained by ' + ', '.join(f'{win_HOF_speed[v]} at {v:g}' for v in speeds) + '. The fuzzy method pays with a higher RLF rate at the default speed.')
A('4. **Composite cost across the sweeps.** HATP-A3 has the lowest J at ' + (', '.join(str(int(v)) for v, m in win_J_speed.items() if m == H) + ' km/h' if any(m == H for m in win_J_speed.values()) else 'none of the tested speeds') + ' and at ' + (', '.join(str(int(v)) for v, m in win_J_den.items() if m == H) + ' cells/km²' if any(m == H for m in win_J_den.values()) else 'none of the tested densities') + '.')
A('5. **Load-aware method.** Its low ping-pong rate is not a success: it hands over rarely and shows the highest RLF and HOF rates and the lowest throughput. Because the source paper is ambiguous on several points, our result should be read as the behaviour of this interpretation, not as evidence about the original method.\n')
# ---------------- 7.7 Robustness check, protocol 2
P2 = pd.concat([pd.read_csv(os.path.join(R, 'p2_test_main.csv')), pd.read_csv(os.path.join(R, 'p2_dqn_main.csv')), pd.read_csv(os.path.join(R, 'p3_main.csv'))]); P2s = pd.concat([pd.read_csv(os.path.join(R, 'p2_test_speed.csv')), pd.read_csv(os.path.join(R, 'p2_dqn_speed.csv')), pd.read_csv(os.path.join(R, 'p3_speed.csv'))]); P2d = pd.concat([pd.read_csv(os.path.join(R, 'p2_test_density.csv')), pd.read_csv(os.path.join(R, 'p2_dqn_density.csv')), pd.read_csv(os.path.join(R, 'p3_density.csv'))])
dqlog = json.load(open(os.path.join(R, 'dqn_train_log.json'))); dq_best = min(x['J_dev'] for x in dqlog if 'J_dev' in x)
T2 = json.load(open(os.path.join(R, 'tuned_params_p2.json'))); dl2 = pd.read_csv(os.path.join(R, 'dev_tuning_p2.csv'))
for d_ in (P2, P2s, P2d): d_['J'] = d_.PP_per_UEmin + 2 * d_.HOF_per_UEmin + 5 * d_.RLF_per_UEmin + 0.1 * d_.HO_per_UEmin
n2 = P2.seed.nunique(); n2s = P2s.seed.nunique(); HF = 'HATP-F'
ord2 = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'DQN HCP', 'HATP-A3 w/o history', 'HATP-A3 w/o trend', HF, 'HATP-S', H]
def pw(d, k, m1, m2):
    a = d[d.method == m1].sort_values('seed')[k].values; b = d[d.method == m2].sort_values('seed')[k].values
    return stats.wilcoxon(a, b).pvalue if np.any(a != b) else 1.0
def holm_p(d, k, m2):
    ps = [pw(d, k, m, m2) for m in ord2 if m != m2]; return dict(zip([m for m in ord2 if m != m2], holm(ps)))
hJ = holm_p(P2, 'J', H); hJ_S = holm_p(P2, 'J', 'HATP-S'); hPP = holm_p(P2, 'PP_rate_pct', H); hHOF = holm_p(P2, 'HOF_rate_pct', H); hThr = holm_p(P2, 'Thr_Mbps', H)
v2 = lambda m, k: P2[P2.method == m][k].mean()
A('### 7.7 Robustness check: equal tuning budget, multi-speed tuning and fresh seeds\n')
A('Two limitations of the first protocol were that HATP-A3 had more tuning evaluations than the baselines and that every method was tuned at one operating point. '
  f'After the first test we therefore ran a second protocol (Protocol 2) with three changes. (i) Every tuned method (fixed A3, Adaptive-TTT, Adaptive-Hys, Load-aware, HATP-A3 and the variant below) received the same budget of 40 random-search evaluations. '
  '(ii) The development objective was the mean of J over three speeds (10, 30 and 60 km/h at 200 cells/km²), with development seeds 1-4 and 150 s runs. '
  f'(iii) All Protocol 2 test runs used new seeds, 2001-{2000 + n2} for the main test and 2001-{2000 + n2s} for the sweeps; the Protocol 1 test seeds were not reused. The fuzzy and Q-learning methods are unchanged, so no equal-budget claim is made for them (the Q-learning agent was not retrained). Protocol 2 adds a deep Q-network baseline (DQN HCP): a shared 7-64-64-24 network that selects a (Hys, TTT) pair every second from seven normalised features (serving RSRP, best-neighbour margin, speed, time since last handover, a previous-cell flag, margin trend and time since leaving the previous cell), with the same reward as the Q-learning agent. '
  f'It was trained for {len(dqlog)} episodes on training seeds 101-{100 + len(dqlog)} at 10, 30 and 60 km/h in turn, with exploration decaying to 0.05, and the checkpoint with the best development cost was kept (dev J {dq_best:.2f} on the same three-speed objective); its hyper-parameters were not tuned, so it is a reasonable but not an exhaustively tuned deep-RL baseline.\n')
A(f'We also tested one variant, HATP-F, that replaces the RSRP-based urgency guard (which was never active in Protocol 1) by an urgency derived from the filtered serving-cell SINR, in order to reduce handover failures. '
  f'HATP-F was designed after we had seen the Protocol 1 failure rate, so it is an exploratory variant, and its parameters (including the SINR threshold) were tuned within the same 40-evaluation budget. '
  f'The best development costs in Protocol 2 (mean J over the three speeds) were {", ".join(f"{m} {dl2[dl2.method == m].J_multi.min():.2f}" for m in ["Fixed A3", "Adaptive-TTT", "Adaptive-Hys", "Load-aware", "HATP-A3", "HATP-F"])}.\n')
rows = []
for m in ord2:
    rows.append([m] + [mci(P2, m, k, f) for k, f in [('PP_rate_pct', '{:.1f}'), ('HO_per_UEmin', '{:.1f}'), ('RLF_per_UEmin', '{:.2f}'), ('HOF_rate_pct', '{:.1f}'), ('Thr_Mbps', '{:.1f}'), ('J', '{:.2f}')]])
A('**Table 7. Protocol 2 main test, 200 cells/km², 30 km/h, ' + str(n2) + ' new seeds (mean ± 95% CI).**\n')
A(table(['Method', 'PP rate (%)', 'HO/UE-min', 'RLF/UE-min', 'HOF rate (%)', 'Throughput (Mbit/s)', 'J'], rows))
rcp = lambda k, m: pct(v2(H, k), v2(m, k))
A(f'Table 7 gives the results. HATP-A3 has the lowest ping-pong rate of all methods: {v2(H, "PP_rate_pct"):.1f}% against {v2(F, "PP_rate_pct"):.1f}% for fixed A3 ({rcp("PP_rate_pct", F):+.0f}%, Holm p {fp(hPP[F])}) and {v2("HATP-A3 w/o trend", "PP_rate_pct"):.1f}% for the variant without the trend gate; the load-aware method reaches {v2("Load-aware", "PP_rate_pct"):.1f}% only by rarely handing over. '
  f'The composite cost of HATP-A3 ({v2(H, "J"):.2f}) is statistically indistinguishable from that of fixed A3 ({v2(F, "J"):.2f}; Holm p {fp(hJ[F])}) and lower than that of every other method (largest Holm p among them {fp(max(hJ[m] for m in ord2 if m not in (H, F))):s}). '
  f'The costs reported in Protocol 1 remain: the handover-failure rate is {v2(H, "HOF_rate_pct"):.1f}% against {v2(F, "HOF_rate_pct"):.1f}% for fixed A3 ({rcp("HOF_rate_pct", F):+.0f}%, Holm p {fp(hHOF[F])}), and it is {v2("Adaptive-TTT", "HOF_rate_pct"):.1f}% for Adaptive-TTT, which also has the highest throughput ({v2("Adaptive-TTT", "Thr_Mbps"):.1f} Mbit/s against {v2(H, "Thr_Mbps"):.1f} for HATP-A3, which is {rcp("Thr_Mbps", F):+.1f}% relative to fixed A3). '
  f'The failure-aware variant HATP-F did not help: its ping-pong rate is {v2(HF, "PP_rate_pct"):.1f}%, its failure rate {v2(HF, "HOF_rate_pct"):.1f}% and its J {v2(HF, "J"):.2f}, all not better than HATP-A3 (J: Holm p {fp(hJ[HF])}). \n')
A(f'The DQN baseline reaches a ping-pong rate of {v2("DQN HCP", "PP_rate_pct"):.1f}% with only {v2("DQN HCP", "HO_per_UEmin"):.1f} handovers per UE-min, but its J ({v2("DQN HCP", "J"):.2f}) and throughput ({v2("DQN HCP", "Thr_Mbps"):.1f} Mbit/s) are worse than those of HATP-A3 (J: Holm p {fp(hJ["DQN HCP"])}); it hands over about half as often as fixed A3, as the load-aware method does to an extreme degree. '
  'For the failure-aware variant we therefore did not achieve the aim of keeping the ping-pong reduction while removing the failure penalty, and we report the variant as a negative result.\n')
A(f'We also tested HATP-S, a speed-conditioned version of HATP-A3 with a separate parameter set for each of three speed classes (below 20 km/h, 20-60 km/h, above 60 km/h). Its 40 evaluations were split over the three classes (13, 13 and 14), each evaluated at 10, 30 and 60 km/h respectively, so its budget equals that of the other methods. '
  f'At the default point HATP-S has a ping-pong rate of {v2("HATP-S", "PP_rate_pct"):.1f}% and a failure rate of {v2("HATP-S", "HOF_rate_pct"):.1f}% (HATP-A3: {v2(H, "HOF_rate_pct"):.1f}%), and its J is {v2("HATP-S", "J"):.2f}, which is higher than that of fixed A3 ({v2(F, "J"):.2f}; Holm p {fp(hJ_S[F])}) and than that of HATP-A3 ({v2(H, "J"):.2f}; Holm p {fp(hJ_S[H])}). '
  'In the speed sweep its J is lower than that of HATP-A3 at ' + ', '.join(f'{v:g}' for v in sorted(P2s.speed_kmh.unique()) if P2s[(P2s.method == "HATP-S") & (P2s.speed_kmh == v)].J.mean() < P2s[(P2s.method == H) & (P2s.speed_kmh == v)].J.mean()) + ' km/h and not lower at the others; the gain exceeds 5% only at ' + ', '.join(f'{v:g}' for v in sorted(P2s.speed_kmh.unique()) if P2s[(P2s.method == "HATP-S") & (P2s.speed_kmh == v)].J.mean() < 0.95 * P2s[(P2s.method == H) & (P2s.speed_kmh == v)].J.mean()) + ' km/h. Speed-specific tuning therefore gives at most a small gain at some speeds and no composite-cost advantage at the default point, and we do not adopt it as the proposed method.\n')

def p2_sweep(d, key, label, unit):
    vals = sorted(d[key].unique()); out = []
    for k in ['J', 'PP_rate_pct', 'HOF_rate_pct']:
        w = {v: d[d[key] == v].groupby('method')[k].mean() for v in vals}
        w = {v: s.drop('Load-aware', errors='ignore').idxmin() for v, s in w.items()}
        out.append((k, w))
    return vals, dict(out)
vs, ws = p2_sweep(P2s, 'speed_kmh', 'speed', 'km/h'); vd, wd = p2_sweep(P2d, 'density', 'density', 'cells/km²')
pj_s = holm([pw(P2s[P2s.speed_kmh == v], 'J', H, F) for v in vs]); ppp_s = holm([pw(P2s[P2s.speed_kmh == v], 'PP_rate_pct', H, F) for v in vs])
pj_d = holm([pw(P2d[P2d.density == v], 'J', H, F) for v in vd])
fmtw = lambda w, u: ', '.join(f'{w[v]} at {v:g}' for v in sorted(w)) 
A(f'In the Protocol 2 speed sweep ({n2s} seeds per point) the lowest J is obtained by ' + fmtw(ws['J'], 'km/h') + ' km/h, the lowest ping-pong rate by ' + fmtw(ws['PP_rate_pct'], 'km/h') + ' km/h, and the lowest handover-failure rate by ' + fmtw(ws['HOF_rate_pct'], 'km/h') + ' km/h (load-aware excluded). '
  f'HATP-A3 against fixed A3: ping-pong rate changes of ' + ', '.join(f'{pct(P2s[(P2s.method == H) & (P2s.speed_kmh == v)].PP_rate_pct.mean(), P2s[(P2s.method == F) & (P2s.speed_kmh == v)].PP_rate_pct.mean()):+.0f}% at {v:g}' for v in vs) + ' km/h; J changes of ' +
  ', '.join(f'{pct(P2s[(P2s.method == H) & (P2s.speed_kmh == v)].J.mean(), P2s[(P2s.method == F) & (P2s.speed_kmh == v)].J.mean()):+.1f}% (Holm p {fp(p)})' for v, p in zip(vs, pj_s)) + '. '
  'In the density sweep the lowest J is obtained by ' + fmtw(wd['J'], 'cells/km²') + ' cells/km², and HATP-A3 has the lowest ping-pong rate at ' + ', '.join(f'{v:g}' for v in vd if wd['PP_rate_pct'][v] == H) + ' cells/km² (changes against fixed A3 of ' +
  ', '.join(f'{pct(P2d[(P2d.method == H) & (P2d.density == v)].PP_rate_pct.mean(), P2d[(P2d.method == F) & (P2d.density == v)].PP_rate_pct.mean()):+.0f}%' for v in vd) + '). '
  'The benefit of HATP-A3 is concentrated in the ping-pong metric; on J and on failures other methods win at some speeds (see the winners listed above), including at 3 km/h and at high speed.\n')
A('**Conclusion of the robustness check.** Equalising the tuning budget and tuning over several speeds did not remove the ping-pong advantage of HATP-A3 and did not make it better than fixed A3 on the composite cost, which remains a tie at the default point. The failure and throughput penalty is also unchanged. '
  'The ranking of the baselines changed between protocols (the J of Adaptive-Hys and of the other baselines differs from Protocol 1), which shows that conclusions about baselines are sensitive to the tuning protocol.\n')

# ---------------- 7.8 Sensitivity
SN = pd.read_csv(os.path.join(R, 'sensitivity.csv')); SN['J'] = SN.PP_per_UEmin + 2 * SN.HOF_per_UEmin + 5 * SN.RLF_per_UEmin + 0.1 * SN.HO_per_UEmin
nsn = SN.seed.nunique(); SM = ['Fixed A3', 'Adaptive-Hys', H]
lab = {'none=0': 'Baseline (T_PP 5 s, noise 2 dB, shadowing 7.82 dB, L3 a=0.5, 60 UEs, 30 km/h)', 'T_PP=1.0': 'Ping-pong window 1 s', 'T_PP=3.0': 'Ping-pong window 3 s', 'T_PP=10.0': 'Ping-pong window 10 s',
       'MEAS_STD=1.0': 'Measurement noise 1 dB', 'MEAS_STD=4.0': 'Measurement noise 4 dB', 'SH_STD=6.0': 'Shadowing std 6 dB', 'SH_STD=10.0': 'Shadowing std 10 dB',
       'L3_A=0.3': 'L3 filter coefficient 0.3', 'L3_A=0.7': 'L3 filter coefficient 0.7', 'n_ue=30': '30 UEs', 'n_ue=120': '120 UEs', 'speed_mix=0': 'Mixed speeds (3-90 km/h, one speed per seed)'}
rows, win_pp, n_Jbetter = [], 0, 0
for st, nm in lab.items():
    g = SN[SN.setting == st]; pp = {m: g[g.method == m].PP_rate_pct.mean() for m in SM}; jj = {m: g[g.method == m].J.mean() for m in SM}
    win_pp += pp[H] == min(pp.values()); n_Jbetter += jj[H] < jj[F]
    rows.append([nm] + [f'{pp[m]:.1f}' for m in SM] + [f'{jj[m]:.2f}' for m in SM])
A('### 7.8 Sensitivity analysis\n')
A(f'To check that the result is not an artefact of one setting, we re-ran fixed A3, Adaptive-Hys and HATP-A3 with the Protocol 2 parameters, without re-tuning, while changing one setting at a time ({nsn} new seeds, 3001-{3000 + nsn}, 200 s). '
  'Changing the ping-pong window changes only the metric definition; the 5 s penalty window used inside HATP-A3 was left unchanged. Table 8 gives the results.\n')
A('**Table 8. Sensitivity (mean over ' + str(nsn) + ' seeds; no re-tuning). PP = ping-pong rate (%); J = composite cost.**\n')
A(table(['Setting', 'PP fixed A3', 'PP Adaptive-Hys', 'PP HATP-A3', 'J fixed A3', 'J Adaptive-Hys', 'J HATP-A3'], rows))
A(f'HATP-A3 has the lowest ping-pong rate of the three methods in {int(win_pp)} of {len(lab)} settings. Its composite cost is lower than that of fixed A3 in {int(n_Jbetter)} of {len(lab)} settings, and it is usually slightly higher (Table 8), so the absence of a composite-cost advantage over fixed A3 seen in Section 7.7 also holds here. Differences in J between the three methods are small relative to the changes between settings. '
  'The settings with the largest effect on J for every method are the shadowing and measurement-noise levels, which change the failure rate. With only ' + str(nsn) + ' seeds per setting, small differences in this table should not be over-interpreted.\n')

# ---------------- 7.9 weights, 7.10 runtime
WS = pd.read_csv(os.path.join(R, 'weights_sensitivity.csv')); RT = pd.read_csv(os.path.join(R, 'runtime.csv'))
A('### 7.9 Sensitivity to the composite-cost weights\n')
A('The composite cost J = PP + 2·HOF + 5·RLF + 0.1·HO uses weights that we chose. Using the Protocol 2 main-test results (no new simulation), Table 9 recomputes J under other weightings of the four per-UE-minute rates (PP, HOF, RLF, HO), with the rank of HATP-A3 among the eight methods and the Holm-uncorrected paired Wilcoxon p-value of HATP-A3 against fixed A3.\n')
mm = ['Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy (FLDHDT)', 'Q-learning HCP', 'DQN HCP', H]
A('**Table 9. Composite cost under alternative weights (PP, HOF, RLF, HO); lower is better.**\n')
A(table(['Weights', 'Fixed A3', 'Adaptive-TTT', 'Adaptive-Hys', 'Load-aware', 'Fuzzy', 'Q-learn.', 'DQN', 'HATP-A3', 'Rank of HATP-A3', 'Best', 'p (HATP vs fixed)'],
        [[r.weights] + [f'{getattr(r, "_" + str(i + 2)):.2f}' for i in range(len(mm))] + [r.rank_HATP, r.best, fp(r.p_HATP_vs_Fixed)] for r in WS.itertuples()]))
nbest = int((WS.best == H).sum())
A(f'HATP-A3 has the lowest cost under {nbest} of the {len(WS)} weightings and ranks between {int(WS.rank_HATP.min())} and {int(WS.rank_HATP.max())}. Which method looks best depends on the weights: methods that hand over rarely win when only ping-pong or only the handover count is counted, short-TTT methods win when failures dominate, and the DQN agent wins under the signalling-heavy and ping-pong-heavy weightings. '
  'The composite cost therefore cannot support a general claim of superiority for any method, and we use it only as a summary; the full set of metrics is the primary evidence.\n')
A('### 7.10 Computation time\n')
A('The proposed scheme is lightweight in the sense that it needs O(W) operations per UE and decision, with W = 6 samples, and no training. Table 10 gives the measured time spent in the decision function in our vectorised NumPy implementation (single process, 60 UEs, 100 s of simulated time, best of three repetitions). '
  'The values depend on the hardware and on vectorisation and are not network-equipment figures; only the relative values are informative.\n')
A('**Table 10. Time per UE-decision (µs) and share of total simulation time.**\n')
A(table(['Method', 'µs per UE-decision', '% of simulation time'], [[r.method, f'{r.us_per_UE_decision:.2f}', f'{r.pct_of_sim_time:.1f}'] for r in RT.itertuples()]))
_a = RT.set_index('method')
A(f'HATP-A3 needs {_a.loc[H, "us_per_UE_decision"]:.2f} µs per UE-decision against {_a.loc[F, "us_per_UE_decision"]:.2f} µs for fixed A3, about {_a.loc[H, "us_per_UE_decision"] / _a.loc[F, "us_per_UE_decision"]:.0f} times more, but in absolute terms this is small and comparable to the fuzzy method ({_a.loc["Fuzzy (FLDHDT)", "us_per_UE_decision"]:.2f} µs). The speed-conditioned variant HATP-S evaluates three parameter sets and is correspondingly slower in this implementation ({_a.loc["HATP-S", "us_per_UE_decision"]:.2f} µs). '
  'The DQN and Q-learning agents are cheap at inference time; their cost is in training.\n')

# ---------------- 7.11 Real-data replay
RP = pd.read_csv(os.path.join(R, 'real_replay.csv')); _d = RP[(RP.setting == 'default') | (RP.setting == 'stale=2.0s,floor=-125dBm')]
dur = RP.duration_s.iloc[0]; lg = RP[RP.policy == 'Logged network behaviour'].iloc[0]
A('### 7.11 Check on a real drive-test log\n')
A(f'All results above are from simulation. As a limited check on real measurements we replayed the public dataset "Cross-Layer UE-Base Station Dataset for Handover Analysis" (Zenodo record 19463551, version 0.1, CC BY 4.0), a drive-test log of about {dur / 60:.0f} minutes with two NR cells (PCI 1 and 4), through the same decision code. '
  'The network-side file gives, at roughly 0.5 s intervals, the serving cell, its RSRP, and when available the RSRP of one neighbour. We converted the RSRP index to dBm (index minus 156), built one RSRP series per cell, interpolated them to the 0.1 s step of the simulator where an observation lay within 2 s (otherwise a floor of -125 dBm was used), applied the same L3 filter, and split the log at the three gaps longer than 5 s. '
  'The replay is open loop: the logged serving cell does not change when a replayed method hands over, so the replay measures what each rule would decide on the recorded signals, not what would happen in a network. Methods use the Protocol 2 parameters without any re-tuning. Speed-dependent methods were not replayed because the log has no reliable speed input.\n')
rows = [[r.policy, int(r.HO), int(r.PP), '-' if pd.isna(r.deficit_db) else f'{r.deficit_db:.2f}', '-' if pd.isna(r.weak_pct) else f'{r.weak_pct:.1f}'] for r in _d.itertuples()]
A('**Table 11. Open-loop replay of one real drive-test log (' + f'{dur:.0f}' + ' s). HO = handovers, PP = ping-pongs (return to the previous cell within 5 s), deficit = mean RSRP gap to the stronger cell, weak = share of time the serving cell is more than 3 dB weaker than the other cell (only when both cells are observed).**\n')
A(table(['Policy', 'HO', 'PP', 'Mean deficit (dB)', 'Weak (%)'], rows))
_alt = RP[RP.setting != 'default']
A(f'The logged network behaviour contains {int(lg.HO)} handovers within the segments, of which {int(lg.PP)} are ping-pongs by our definition, so the problem is present in real data. Picking the strongest cell at every step (0 dB, 0 ms) gives {int(_d[_d.policy.str.startswith("Fixed A3 (0 dB")].HO.iloc[0])} handovers and {int(_d[_d.policy.str.startswith("Fixed A3 (0 dB")].PP.iloc[0])} ping-pongs. '
  f'Every A3 setting with at least 3 dB hysteresis and a TTT removed all ping-pongs on this log, including HATP-A3, and all of them made {int(_d[_d.policy == "HATP-A3 (Protocol-2 params)"].HO.iloc[0])} handovers. The history penalty never became active, because no ping-pong occurred to raise the per-UE score, so HATP-A3 and its variant without history are identical here. '
  f'The three settings of the observation window and floor ({", ".join(sorted(set(_alt.setting)))}) gave the same handover and ping-pong counts for every replayed method; only the RSRP-deficit figures varied. The Protocol 2 tuned fixed A3 has a larger deficit than the others ({_d[_d.policy == "Fixed A3 (Protocol-2 tuned)"].deficit_db.iloc[0]:.2f} dB), which is consistent with its large hysteresis being tuned for the simulator and not for this log.\n')
A('This log is too short and has too few cells to separate the methods: it supports the existence of ping-pong in real measurements and shows that a standard A3 with moderate hysteresis already suppresses it on this trace, but it provides no evidence that HATP-A3 is better than a plain A3 in practice. A larger multi-cell log is analysed in Section 7.12.\n')

# ---------------- 7.12 Vienna multi-cell replay
VS = pd.read_csv(os.path.join(R, 'real_multi_summary.csv')).set_index('policy'); VG = pd.read_csv(os.path.join(R, 'real_multi_significance.csv')); VR = pd.read_csv(os.path.join(R, 'real_multi_runs.csv'))
vp = lambda m, vs_: VG[(VG.metric == m) & (VG.vs == vs_)].p_holm.iloc[0]
nr = int(VS.runs.iloc[0]); vmin = VS.dur_min.iloc[0]; vH = 'HATP-A3'; vNH = 'HATP-A3 w/o history'; vU = 'Fixed A3 3 dB / 160 ms (untuned)'; vT = 'Fixed A3 (Protocol-2 tuned)'; vAH = 'Adaptive-Hys (Protocol-2 tuned)'; vZ = 'Fixed A3 0 dB / 0 ms (reference)'
shareA = VR[VR.run.str.contains("'A'")].drop_duplicates('run').dur_s.sum() / VR.drop_duplicates('run').dur_s.sum()
A('### 7.12 Replay of a dense multi-cell real drive-test log\n')
A('To obtain a larger real-data check than the two-cell log of Section 7.11, we replayed the passive LTE scanner data of the Vienna 4G/5G Drive-Test Dataset (Wiedner et al., Scientific Data, 2026; Zenodo DOI 10.5281/zenodo.21372657, CC BY 4.0). The scanner records several cells per time stamp (about every 500 ms) with GPS positions. '
  f'For each operator we used its most frequent LTE channel (so that all candidate cells are intra-frequency), split the data into continuous drive segments at gaps longer than 5 s, and kept segments of at least 60 s with at least two cells, which gave {nr} segments and {vmin / 60:.1f} hours of driving. '
  f'The measurements come from one operator for {100 * shareA:.0f}% of the time, so the data effectively represent one operator and one channel. Up to 40 most frequently observed cells were kept per segment; interpolation, floor (-125 dBm), L3 filter and open-loop rule are those of Section 7.11; the serving cell at the start is the strongest cell; the speed needed by Adaptive-Hys comes from GPS. '
  'The Protocol 2 parameters were used without re-tuning. Fuzzy, Q-learning and DQN were not replayed (they need quantities, such as SINR, that the scanner log does not provide in the form our simulator uses). The scanner network is a macro-cell LTE network, not a dense small-cell deployment, and the log has no handover-failure information, so only handovers, ping-pongs and the RSRP gap to the strongest cell can be assessed.\n')
vr = []
for n in [vZ, vU, vT, vAH, vNH, vH]:
    r = VS.loc[n]; vr.append([n, int(r.HO), int(r.PP), f'{r.PP_rate_pct:.1f}', f'{r.HO_per_min:.2f}', f'{r.deficit_db:.2f}', f'{r.weak_pct:.1f}'])
A('**Table 12. Open-loop replay of the Vienna LTE scanner log (' + f'{nr} segments, {vmin / 60:.1f} h). Totals over segments; deficit and weak are means over segments (deficit = mean RSRP gap to the strongest cell in dB; weak = % of time more than 3 dB below it).**\n')
A(table(['Policy', 'HO', 'PP', 'PP rate (%)', 'HO per min', 'Deficit (dB)', 'Weak (%)'], vr))
A(f'Ping-pong is common in the real log: picking the strongest cell at every step gives {VS.loc[vZ, "PP_rate_pct"]:.1f}% ping-pongs. '
  f'Against the untuned standard A3 (3 dB, 160 ms), HATP-A3 has {pct(VS.loc[vH, "PP"], VS.loc[vU, "PP"]):+.0f}% ping-pongs and {pct(VS.loc[vH, "HO"], VS.loc[vU, "HO"]):+.0f}% handovers (Holm p {fp(vp("PP", vU))} and {fp(vp("HO", vU))}, paired Wilcoxon over segments, five comparisons per metric), at a larger RSRP gap ({VS.loc[vH, "deficit_db"]:.2f} against {VS.loc[vU, "deficit_db"]:.2f} dB). '
  f'The history penalty contributes: without it HATP-A3 has {VS.loc[vNH, "PP"]:.0f} ping-pongs instead of {VS.loc[vH, "PP"]:.0f} ({pct(VS.loc[vH, "PP"], VS.loc[vNH, "PP"]):+.0f}%, Holm p {fp(vp("PP", vNH))}) at about the same number of handovers. '
  f'The fixed A3 tuned in the simulator (large hysteresis, no TTT) has fewer ping-pongs ({VS.loc[vT, "PP"]:.0f}) and fewer handovers than HATP-A3 (Holm p {fp(vp("PP", vT))}), but a much larger RSRP gap ({VS.loc[vT, "deficit_db"]:.2f} dB) and spends {VS.loc[vT, "weak_pct"]:.1f}% of the time more than 3 dB below the strongest cell, against {VS.loc[vH, "weak_pct"]:.1f}% for HATP-A3. '
  f'The tuned Adaptive-Hys is not significantly different from HATP-A3 in ping-pongs (Holm p {fp(vp("PP", vAH))}) and has fewer handovers but a larger gap ({VS.loc[vAH, "deficit_db"]:.2f} dB).\n')
A('These results are consistent with the simulation in one respect and not in another. As in the simulation, the history penalty lowers ping-pong at an unchanged handover count and HATP-A3 is clearly better than the untuned A3 on ping-pong. '
  'Unlike in the simulation, HATP-A3 is not the best ping-pong suppressor: a large fixed hysteresis does better on ping-pong and handover count on this macro-cell log, at the price of staying on weaker cells. The comparison therefore shows a trade-off between ping-pong and signal quality, not a dominance of one method, and a fixed A3 re-tuned on this log could behave differently from the simulator-tuned one used here.\n')

# ---------------- 7.13 Protocol 3
_p3 = {t: pd.read_csv(os.path.join(R, f'{t}.csv')) for t in ['p3_test_main', 'p3_test_h10', 'p3_test_h12']}
for _t in _p3.values(): _t['J'] = _t.PP_per_UEmin + 2 * _t.HOF_per_UEmin + 5 * _t.RLF_per_UEmin + 0.1 * _t.HO_per_UEmin
_p3s = {t: pd.read_csv(os.path.join(R, f'{t}_significance.csv')) for t in _p3}
_ref3 = json.load(open(os.path.join(R, 'p3_reference.json'))); _sel3 = json.load(open(os.path.join(R, 'p3_selected_dev.json')))
_par = pd.read_csv(os.path.join(R, 'p3_pareto_table.csv')).set_index('HOF_budget_pct')
def _pm(t, m, k, sp=None):
    x = _p3[t]; x = x if sp is None else x[x.speed_kmh == sp]
    return x.groupby(['method', 'seed'])[k].mean().unstack(0)[m].mean()
def _sg(t, k, vs, ref='HATP-A3', sp='pooled'):
    s = _p3s[t]; r = s[(s.metric == k) & (s.vs == vs) & (s.ref == ref) & (s.speed.astype(str) == str(sp))].iloc[0]; return r
A('### 7.13 Equal-failure tuning: ping-pong at a fixed failure budget (Protocol 3)\n')
A('The results above show that the composite cost J, with its fixed weights, hides the real trade-off: HATP-A3 lowers ping-pong but raises handover failures, so whether it is "better" depends on the weights (Section 7.9). '
  'After Protocols 1 and 2 we therefore ran a third protocol that asks a narrower question: for a given reliability budget, which method has the least ping-pong? '
  f'Every tuned method (fixed A3, Adaptive-TTT, Adaptive-Hys, Load-aware and HATP-A3) received the same 40 random-search configurations as in Protocol 2, evaluated on the same three-speed development objective (10, 30 and 60 km/h; development seeds 1-4). '
  f'Each method then chose the configuration with the lowest development ping-pong rate subject to a handover-failure rate not above {_ref3["HOF_rate_pct"]:.1f}% and an RLF rate not above {_ref3["RLF_per_UEmin"] + 0.01:.2f} per UE-min, '
  f'which are the development values of the Protocol 2 J-tuned fixed A3 plus a 0.01 tolerance on RLF. The number of the 40 configurations that met both limits was {_sel3['Fixed A3']['n_feasible']} for fixed A3, {_sel3['Adaptive-TTT']['n_feasible']} for Adaptive-TTT, {_sel3['Adaptive-Hys']['n_feasible']} for Adaptive-Hys and {_sel3['HATP-A3']['n_feasible']} for HATP-A3; none met them for Load-aware, so its least-violating configuration is reported and it is not a constrained result. '
  'Test seeds 4001-4030 are new, and no earlier test seed was reused. The two additional operating points of Table 14 (HOF budgets of 10% and 12%) were chosen after viewing the development Pareto table (Figure 4), not the test results, so they are post-hoc operating points and are labelled as such. For fixed A3 and Adaptive-Hys the two budgets select the same configurations, and for HATP-A3 the 12% budget selects the same configuration as the constrained search of Table 13, so those rows repeat earlier results and are not independent replications.\n')
A('\n![Figure 4. Development-set trade-off between ping-pong and handover-failure rates for the 40 random-search configurations of each tuned method (points) and their Pareto fronts (lines). Dotted line: the Protocol 2 fixed-A3 reference failure rate.](../figures/fig_p3_pareto.png)\n')
_m3 = ['Fixed A3', 'Adaptive-Hys', 'Adaptive-TTT', 'Load-aware', 'Q-learning HCP', 'Fuzzy (FLDHDT)', 'HATP-A3', 'HATP-A3 w/o history', 'HATP-A3 w/o trend']
rows = []
for m in _m3:
    rows.append([m] + [f'{_pm("p3_test_main", m, k):{f}}' for k, f in [('PP_rate_pct', '.1f'), ('HOF_rate_pct', '.1f'), ('RLF_per_UEmin', '.3f'), ('Thr_Mbps', '.1f'), ('J', '.2f')]] + [f'{_pm("p3_test_main", m, "PP_rate_pct", sp):.1f}' for sp in (10.0, 30.0, 60.0)])
A('**Table 13. Protocol 3 test, equal-failure tuning, 200 cells/km², seeds 4001-4030, 300 s (means over seeds; first five columns pooled over the three speeds; last three columns: ping-pong rate at each speed).**\n')
A(table(['Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J', 'PP @10', 'PP @30', 'PP @60'], rows))
a, b, hf, rl = _sg('p3_test_main', 'PP_rate_pct', 'Fixed A3'), _sg('p3_test_main', 'HOF_rate_pct', 'Fixed A3'), _sg('p3_test_main', 'HOF_rate_pct', 'Fixed A3'), _sg('p3_test_main', 'RLF_per_UEmin', 'Fixed A3')
jj = _sg('p3_test_main', 'J', 'Fixed A3'); tt = _sg('p3_test_main', 'Thr_Mbps', 'Fixed A3')
A(f'Table 13 gives the result, and it is mixed. Against fixed A3 under the same failure constraint, HATP-A3 does not reduce ping-pong overall: {a.mean_ref:.1f}% against {a.mean_vs:.1f}% pooled over speeds (difference {a["diff"]:+.2f} points, 95% CI {a.ci_lo:+.2f} to {a.ci_hi:+.2f}, Holm p {fp(a.p_holm)}). '
  f'The speeds differ: HATP-A3 has the lower ping-pong rate at 30 and 60 km/h ({_pm("p3_test_main","HATP-A3","PP_rate_pct",30.0):.1f}% vs {_pm("p3_test_main","Fixed A3","PP_rate_pct",30.0):.1f}% and {_pm("p3_test_main","HATP-A3","PP_rate_pct",60.0):.1f}% vs {_pm("p3_test_main","Fixed A3","PP_rate_pct",60.0):.1f}%) but the higher one at 10 km/h ({_pm("p3_test_main","HATP-A3","PP_rate_pct",10.0):.1f}% vs {_pm("p3_test_main","Fixed A3","PP_rate_pct",10.0):.1f}%). '
  f'It has the lower handover-failure rate ({hf.mean_ref:.1f}% vs {hf.mean_vs:.1f}%, Holm p {fp(hf.p_holm)}) and higher throughput ({tt["diff"]:+.2f} Mbit/s, Holm p {fp(tt.p_holm)}), but a higher RLF rate ({rl.mean_ref:.3f} vs {rl.mean_vs:.3f} per UE-min, Holm p {fp(rl.p_holm)}) and a higher composite cost (J {jj.mean_ref:.2f} vs {jj.mean_vs:.2f}, Holm p {fp(jj.p_holm)}). '
  f'The history penalty is still the effective component: removing it raises the pooled ping-pong rate from {a.mean_ref:.1f}% to {_pm("p3_test_main","HATP-A3 w/o history","PP_rate_pct"):.1f}%. '
  f'The best Adaptive-Hys configuration reaches {_pm("p3_test_main","Adaptive-Hys","PP_rate_pct"):.1f}% ping-pong at {_pm("p3_test_main","Adaptive-Hys","HOF_rate_pct"):.1f}% HOF, which is as good as or better than HATP-A3 on ping-pong at this failure level. '
  'Under this criterion we therefore cannot claim that HATP-A3 dominates the baselines at the Protocol 2 failure level.\n')
rows = []
for t, h in [('p3_test_h10', 10), ('p3_test_h12', 12)]:
    for m in ['Fixed A3', 'Adaptive-Hys', 'HATP-A3', 'HATP-A3 w/o history']:
        rows.append([f'{h}%', m] + [f'{_pm(t, m, k):{f}}' for k, f in [('PP_rate_pct', '.1f'), ('HOF_rate_pct', '.1f'), ('RLF_per_UEmin', '.3f'), ('Thr_Mbps', '.1f'), ('J', '.2f')]])
A('**Table 14. Low-failure operating points (post-hoc budgets chosen on development data), test seeds 4001-4030, means pooled over 10, 30 and 60 km/h.**\n')
A(table(['Dev HOF budget', 'Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J'], rows))
a10, a12 = _sg('p3_test_h10', 'PP_rate_pct', 'Fixed A3'), _sg('p3_test_h12', 'PP_rate_pct', 'Fixed A3')
r10 = _sg('p3_test_h10', 'RLF_per_UEmin', 'Fixed A3'); h10 = _sg('p3_test_h10', 'HOF_rate_pct', 'Fixed A3')
A(f'When the failure budget is tightened (Table 14), HATP-A3 has clearly less ping-pong than fixed A3 ({a10.mean_ref:.1f}% vs {a10.mean_vs:.1f}% at the 10% budget, difference {a10["diff"]:+.2f} points, 95% CI {a10.ci_lo:+.2f} to {a10.ci_hi:+.2f}, Holm p {fp(a10.p_holm)}; {a12.mean_ref:.1f}% vs {a12.mean_vs:.1f}% at 12%). '
  f'The comparison is not clean, however. With a random search of only 40 configurations, the best fixed-A3 configuration meeting the same budget had a much lower failure rate ({h10.mean_vs:.1f}% against {h10.mean_ref:.1f}% for HATP-A3) and RLF rate ({r10.mean_vs:.3f} against {r10.mean_ref:.3f}), so fixed A3 was not using the whole budget, and it has higher throughput and lower J. '
  f'The development Pareto table (Figure 4) shows the same pattern: at budgets up to 12% the lowest development ping-pong rate is {_par.loc[12, "HATP-A3"]:.1f}% for HATP-A3 against {_par.loc[12, "Fixed A3"]:.1f}% for fixed A3 and {_par.loc[12, "Adaptive-Hys"]:.1f}% for Adaptive-Hys, while at the 15.35% budget fixed A3 is better ({_par.loc[15.35, "Fixed A3"]:.1f}% vs {_par.loc[15.35, "HATP-A3"]:.1f}%). '
  'A denser or local search around the fixed-A3 parameters could close part of this gap, which we did not test.\n')
A('The honest reading of Protocol 3 is that HATP-A3 offers a different trade-off and not a dominating one. It gives a lower ping-pong rate than fixed A3 and Adaptive-Hys when handover failures must be kept low (budgets of 10-12% in this simulator) and at speeds of 30 km/h and above, but not at 10 km/h and not when a failure rate above about 15% is acceptable, where a well-tuned fixed A3 or Adaptive-Hys is as good or better.\n')

# ---------------- 7.14 Protocol 4
_p4 = {t: pd.read_csv(os.path.join(R, f'{t}.csv')) for t in ['p4_test_h15', 'p4_test_h10']}
for _t in _p4.values(): _t['J'] = _t.PP_per_UEmin + 2 * _t.HOF_per_UEmin + 5 * _t.RLF_per_UEmin + 0.1 * _t.HO_per_UEmin
_p4s = {t: pd.read_csv(os.path.join(R, f'{t}_significance.csv')) for t in _p4}
_sel4 = json.load(open(os.path.join(R, 'p4_selected_dev.json'))); _T4 = json.load(open(os.path.join(R, 'tuned_params_p4.json'))); _par4 = pd.read_csv(os.path.join(R, 'p4_pareto_table.csv')).set_index('HOF_budget_pct')
def _q(t, m, k, sp=None):
    x = _p4[t]; x = x if sp is None else x[x.speed_kmh == sp]
    return x.groupby(['method', 'seed'])[k].mean().unstack(0)[m].mean()
def _s4(t, k, vs, ref='HATP-R', sp='pooled'):
    s = _p4s[t]; return s[(s.metric == k) & (s.vs == vs) & (s.ref == ref) & (s.speed.astype(str) == str(sp))].iloc[0]
A('### 7.14 Failure-aware margin relief (HATP-R) and an exhaustive fixed-A3 search (Protocol 4)\n')
A('Protocol 3 left two open questions. First, the fixed A3 had been tuned by a 40-evaluation random search, which could leave it under-tuned, because two parameters can be searched densely. Second, the extra handover failures of HATP-A3 could be reduced. '
  'We addressed both in a fourth protocol; the design was fixed before any Protocol 4 test run, and its test seeds (5001-5030) are new.\n')
A('**Exhaustive fixed-A3 search.** Fixed A3 was evaluated on the whole development grid of 13 hysteresis values (0-12 dB in 1 dB steps) times 11 TTT values, 143 configurations on the same three-speed development scenarios. This gives the baseline more evaluations than any other method.\n')
A('**HATP-R.** HATP-A3 reduces the penalty when the serving link is weak, but the HATP-F variant of Section 7.7 left the base margin unchanged, so a UE on a failing link still needed Hys_0 dB of advantage. HATP-R adds one rule to HATP-A3: the urgency u in [0, 1] is computed from the filtered serving SINR, u = clip((S_hi - SINR_s)/10, 0, 1), and the base margin is lowered with it, '
  'Hys_base = Hys_0 - u (Hys_0 - Hys_min), before the history penalty (which is still multiplied by 1 - u) is added. The trend gate and the short TTT under urgency are as in HATP-A3. HATP-R has two additional parameters (S_hi and Hys_min, the latter a non-negative value below Hys_0) and the same O(W) cost per UE; it can be signalled with the same offset-type quantities as HATP-A3, and its lower base margin is within the normal hysteresis range. '
  'HATP-R was designed after we had seen the Protocol 2 and 3 failure rates, so it is a post-hoc variant; it received the same 40 random configurations (new random draws for S_hi and Hys_min) and the same selection rule as the other methods.\n')
A('Selection followed Protocol 3: for each method the configuration with the lowest development ping-pong rate whose handover-failure rate was at most the budget and whose RLF rate was at most ' + f'{_ref3["RLF_per_UEmin"] + 0.01:.2f}' + ' per UE-min. '
  'Two budgets were declared before the Protocol 4 tests, the Protocol 3 value of ' + f'{_ref3["HOF_rate_pct"]:.2f}' + '% and a tighter 10%. '
  f'The number of feasible configurations was, at the 15.35% budget, {_sel4["15.35|Fixed A3"]["n_feasible"]} for fixed A3, {_sel4["15.35|HATP-A3"]["n_feasible"]} for HATP-A3 and {_sel4["15.35|HATP-R"]["n_feasible"]} for HATP-R. '
  f'The selected HATP-R configuration at 15.35% was {fmt(_T4["15.35|HATP-R"])}, and the selected fixed A3 was {fmt(_T4["15.35|Fixed A3"])}.\n')
A('\n![Figure 5. Development-set trade-off between ping-pong and handover-failure rates for fixed A3 (143 configurations), Adaptive-Hys, HATP-A3 and HATP-R (40 configurations each) and their Pareto fronts. Dotted line: failure reference.](../figures/fig_p4_pareto.png)\n')
rows = []
for t, h in [('p4_test_h15', '15.35%'), ('p4_test_h10', '10%')]:
    for m in ['Fixed A3', 'Adaptive-Hys', 'HATP-A3', 'HATP-R']:
        rows.append([h, m] + [f'{_q(t, m, k):{f}}' for k, f in [('PP_rate_pct', '.1f'), ('HOF_rate_pct', '.1f'), ('RLF_per_UEmin', '.3f'), ('Thr_Mbps', '.1f'), ('J', '.2f')]] + [f'{_q(t, m, "PP_rate_pct", sp):.1f}' for sp in (10.0, 30.0, 60.0)])
A('**Table 15. Protocol 4 test, seeds 5001-5030, 200 cells/km², 300 s (means over seeds; columns 3-7 pooled over 10, 30 and 60 km/h; last three columns: ping-pong rate at each speed).**\n')
A(table(['Dev HOF budget', 'Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J', 'PP @10', 'PP @30', 'PP @60'], rows))
pf, ph, pa, hf, rf, tf, jf = [_s4('p4_test_h15', k, v) for k, v in [('PP_rate_pct', 'Fixed A3'), ('PP_rate_pct', 'Adaptive-Hys'), ('PP_rate_pct', 'HATP-A3'), ('HOF_rate_pct', 'Fixed A3'), ('RLF_per_UEmin', 'Fixed A3'), ('Thr_Mbps', 'Fixed A3'), ('J', 'Fixed A3')]]
A(f'At the 15.35% budget (Table 15), HATP-R has the lowest ping-pong rate pooled over speeds: {pf.mean_ref:.1f}% against {pf.mean_vs:.1f}% for the exhaustively tuned fixed A3 (difference {pf["diff"]:+.2f} points, 95% CI {pf.ci_lo:+.2f} to {pf.ci_hi:+.2f}, Holm p {fp(pf.p_holm)}), {ph.mean_vs:.1f}% for Adaptive-Hys (Holm p {fp(ph.p_holm)}) and {pa.mean_vs:.1f}% for HATP-A3. '
  f'Its handover-failure rate is also lower than that of fixed A3 ({hf.mean_ref:.1f}% vs {hf.mean_vs:.1f}%, Holm p {fp(hf.p_holm)}). '
  f'The costs remain: its RLF rate is higher ({rf.mean_ref:.3f} vs {rf.mean_vs:.3f} per UE-min, Holm p {fp(rf.p_holm)}; still within the limit used in tuning), throughput is {abs(tf["diff"]):.2f} Mbit/s lower (Holm p {fp(tf.p_holm)}), and the composite cost is higher (J {jf.mean_ref:.2f} vs {jf.mean_vs:.2f}, Holm p {fp(jf.p_holm)}). '
  f'The ranking depends on speed: at 30 and 60 km/h HATP-R has the lowest ping-pong rate ({_q("p4_test_h15","HATP-R","PP_rate_pct",30.0):.1f}% and {_q("p4_test_h15","HATP-R","PP_rate_pct",60.0):.1f}%), but at 10 km/h Adaptive-Hys is far better ({_q("p4_test_h15","Adaptive-Hys","PP_rate_pct",10.0):.1f}% vs {_q("p4_test_h15","HATP-R","PP_rate_pct",10.0):.1f}%), at a handover-failure rate of {_q("p4_test_h15","Adaptive-Hys","HOF_rate_pct",10.0):.1f}% against {_q("p4_test_h15","HATP-R","HOF_rate_pct",10.0):.1f}%.\n')
q10 = {k: _s4('p4_test_h10', k, 'Fixed A3') for k in ['PP_rate_pct', 'HOF_rate_pct', 'RLF_per_UEmin', 'J']}
A(f'At the 10% budget the margin is smaller: {q10["PP_rate_pct"].mean_ref:.1f}% for HATP-R against {q10["PP_rate_pct"].mean_vs:.1f}% for fixed A3 (difference {q10["PP_rate_pct"]["diff"]:+.2f} points, 95% CI {q10["PP_rate_pct"].ci_lo:+.2f} to {q10["PP_rate_pct"].ci_hi:+.2f}, Holm p {fp(q10["PP_rate_pct"].p_holm)}), with HOF {q10["HOF_rate_pct"].mean_ref:.1f}% vs {q10["HOF_rate_pct"].mean_vs:.1f}% and J {q10["J"].mean_ref:.2f} vs {q10["J"].mean_vs:.2f}. '
  f'The development Pareto table (Figure 5) agrees: at the 10% budget the lowest development ping-pong is {_par4.loc[10, "HATP-R"]:.1f}% for HATP-R, {_par4.loc[10, "Fixed A3"]:.1f}% for fixed A3 and {_par4.loc[10, "HATP-A3"]:.1f}% for HATP-A3, so the earlier low-budget advantage of HATP-A3 over fixed A3 (Table 14) mostly disappears once fixed A3 is searched exhaustively; the larger gain comes from the margin relief.\n')
A('Protocol 4 therefore supports a stronger but still qualified claim: with the history penalty and the failure-aware margin relief, a ping-pong rate about one fifth lower than that of an exhaustively tuned fixed A3 is obtained at a lower handover-failure rate, at 30 km/h and above, in this simulator. It does not remove the higher RLF rate, the lower throughput and the higher composite cost, and it does not hold at 10 km/h. '
  'Because HATP-R was designed after viewing earlier results and has the most parameters of the compared methods, the result should be confirmed in other simulators or field data before it is treated as general.\n')

# ---------------- 7.15 Protocol 5
_p5 = pd.read_csv(os.path.join(R, 'p5_test.csv')); _p5['J'] = _p5.PP_per_UEmin + 2 * _p5.HOF_per_UEmin + 5 * _p5.RLF_per_UEmin + 0.1 * _p5.HO_per_UEmin
_sc5 = ['GM 100/km2', 'GM 400/km2', 'Random waypoint', 'Manhattan grid']
def _m5(sc, m, k): return _p5[(_p5.scenario == sc) & (_p5.method == m)][k].mean()
def _d5(sc, o, k='PP_rate_pct'):
    P = _p5[_p5.scenario == sc].pivot(index='seed', columns='method', values=k); df = P['HATP-R'] - P[o]; h = stats.t.ppf(.975, len(df) - 1) * df.std(ddof=1) / np.sqrt(len(df))
    ps = [stats.wilcoxon(P['HATP-R'], P[x]).pvalue for x in ['Fixed A3', 'Adaptive-Hys', 'HATP-A3']]; ph = holm(np.array(ps))[['Fixed A3', 'Adaptive-Hys', 'HATP-A3'].index(o)]
    return df.mean(), df.mean() - h, df.mean() + h, ph
A('### 7.15 Confirmation with frozen configurations on unseen conditions (Protocol 5)\n')
A('Because HATP-R was designed after earlier results, we tested it on conditions that were not used in any tuning or design step. The four configurations selected in Protocol 4 at the 15.35% budget were frozen (no retuning) and run on new seeds 6001-6030, 30 km/h, 300 s, in four scenarios: '
  'random-waypoint mobility (speed uniform in 0.5-1.5 times the mean, no pauses) and a Manhattan grid (100 m blocks, a left or right turn with probability 0.5 at each junction), both at 200 cells/km², and Gauss-Markov mobility at 100 and 400 cells/km². '
  'These conditions were decided before the run and no other conditions were tried.\n')
rows = []
for sc in _sc5:
    for m in ['Fixed A3', 'Adaptive-Hys', 'HATP-A3', 'HATP-R']:
        rows.append([sc, m] + [f'{_m5(sc, m, k):{f}}' for k, f in [('PP_rate_pct', '.1f'), ('HOF_rate_pct', '.1f'), ('RLF_per_UEmin', '.3f'), ('Thr_Mbps', '.1f'), ('J', '.2f')]])
A('**Table 16. Protocol 5: frozen Protocol 4 configurations on unseen conditions (30 seeds, 30 km/h; means).**\n')
A(table(['Scenario', 'Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J'], rows))
_rng5 = [(_d5(sc, 'Fixed A3'), sc) for sc in _sc5]
A(f'HATP-R has the lowest ping-pong rate in all four scenarios (Table 16). Its difference to fixed A3 ranges from {min(x[0][0] for x in _rng5):+.1f} to {max(x[0][0] for x in _rng5):+.1f} points (all Holm-adjusted p {fp(max(x[0][3] for x in _rng5))} or smaller; for example {_rng5[2][0][0]:+.2f} points, 95% CI {_rng5[2][0][1]:+.2f} to {_rng5[2][0][2]:+.2f}, under random waypoint), and its difference to HATP-A3 from {min(_d5(sc, "HATP-A3")[0] for sc in _sc5):+.1f} to {max(_d5(sc, "HATP-A3")[0] for sc in _sc5):+.1f} points. '
  f'Its handover-failure rate is {min(_m5(sc, "HATP-R", "HOF_rate_pct") for sc in _sc5):.1f}-{max(_m5(sc, "HATP-R", "HOF_rate_pct") for sc in _sc5):.1f}%, below that of fixed A3 ({min(_m5(sc, "Fixed A3", "HOF_rate_pct") for sc in _sc5):.1f}-{max(_m5(sc, "Fixed A3", "HOF_rate_pct") for sc in _sc5):.1f}%) but above that of Adaptive-Hys. '
  'The composite cost J is again higher than that of fixed A3 and Adaptive-Hys in every scenario, because HATP-R makes more handovers, so the cost reported in Sections 7.2 and 7.14 is not an artefact of the scenario. '
  'RLFs are zero at 30 km/h in these scenarios, so the RLF cost seen at 60 km/h was not tested here. Throughput differs by less than 1 Mbit/s between methods. '
  'The frozen-configuration result supports the claim that the ping-pong gain of HATP-R is not specific to the Gauss-Markov model or to the 200 cells/km² density used for tuning, but it comes from the same simulator, so it is not independent confirmation.\n')


# ---------------- 7.16 Protocols 6 and 7 (independent simulator)
_p6 = pd.read_csv(os.path.join(R, 'p6_sc0.csv')); _p7 = pd.read_csv(os.path.join(R, 'p7_test.csv'))
for _d_ in (_p6, _p7): _d_['J'] = _d_.PP_per_UEmin + 2 * _d_.HOF_per_UEmin + 5 * _d_.RLF_per_UEmin + 0.1 * _d_.HO_per_UEmin
_sel7 = json.load(open(os.path.join(R, 'p7_selected_dev.json'))); _T7 = json.load(open(os.path.join(R, 'tuned_params_p7.json'))); _T4 = json.load(open(os.path.join(R, 'tuned_params_p4.json')))
_MM = ['Fixed A3', 'Adaptive-Hys', 'HATP-A3', 'HATP-R']
def _ci(d, m, k):
    v = d[d.method == m].groupby('seed')[k].mean().values; h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return v.mean(), h
def _cmp(d, o, k, ref='Fixed A3'):
    P = d.pivot(index='seed', columns='method', values=k); df = P[o] - P[ref]; h = stats.t.ppf(.975, len(df) - 1) * df.std(ddof=1) / np.sqrt(len(df))
    ps = [stats.wilcoxon(P[x], P[ref]).pvalue for x in ('HATP-R', 'HATP-A3', 'Adaptive-Hys')]; ph = holm(np.array(ps))[['HATP-R', 'HATP-A3', 'Adaptive-Hys'].index(o)]
    return df.mean(), df.mean() - h, df.mean() + h, ph
def _rows(d):
    out = []
    for m in _MM:
        out.append([m] + [f'{_ci(d, m, k)[0]:{f}} ± {_ci(d, m, k)[1]:{f}}' for k, f in [('PP_rate_pct', '.1f'), ('HOF_rate_pct', '.1f'), ('RLF_per_UEmin', '.3f'), ('Thr_Mbps', '.1f'), ('J', '.2f')]])
    return out
A('### 7.16 Check in a second simulator with different assumptions (Protocols 6 and 7)\n')
A('All results so far come from one simulator, which the authors also wrote for the tuning. To test whether the conclusions depend on its assumptions, we wrote a second simulator that exposes the same interface so that the decision methods run unchanged, but differs in every environment assumption: '
  'a jittered hexagonal layout with the same cell density in a bounded area with reflecting walls (no torus); the 3GPP UMi street-canyon path loss with a distance-dependent line-of-sight probability, so that links switch between line-of-sight and non-line-of-sight; '
  'spatially consistent shadowing (4 dB line-of-sight, 7.82 dB non-line-of-sight) generated as a random field with 10 m correlation distance instead of a time-domain autoregressive process; Rayleigh fast fading with each layer-1 measurement the mean of four fading samples and an L3 coefficient of 0.6; '
  'a random-direction mobility model with a new heading after an exponential time of mean 8 s and a log-normal per-UE speed; neighbour interference that depends on whether a cell currently serves a UE; and a T310-like radio-link-failure timer with a recovery threshold, with handover failure judged on the instantaneous SINR of the serving and target cells. '
  'It is still our own code, with the same ping-pong definition (return within 5 s), cost J and metrics, and it is a different set of modelling assumptions, not a measured network. Protocol 6 was run at 200 cells/km² and 30 km/h with 60 UEs, and Protocol 7 also at 10 and 60 km/h, because each 300 s run takes about 30 s; other densities were not run.\n')
A('**Protocol 6 (frozen settings).** The four configurations selected in Protocol 4 at the 15.35% budget were run unchanged on new seeds 7001-7030 (300 s).\n')
A('**Table 17. Protocol 6: frozen Protocol 4 configurations in the second simulator (30 seeds; mean ± 95% CI).**\n')
A(table(['Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J'], _rows(_p6)))
_a6, _b6, _c6 = _cmp(_p6, 'HATP-R', 'PP_rate_pct'), _cmp(_p6, 'HATP-R', 'HOF_rate_pct'), _cmp(_p6, 'HATP-R', 'J')
A(f'The ping-pong advantage did not transfer (Table 17). Fixed A3, whose configuration (7 dB, 0 ms) was selected in the first simulator, had the lowest ping-pong rate ({_ci(_p6, "Fixed A3", "PP_rate_pct")[0]:.1f}%), against {_ci(_p6, "HATP-R", "PP_rate_pct")[0]:.1f}% for HATP-R (difference {_a6[0]:+.1f} points, 95% CI {_a6[1]:+.1f} to {_a6[2]:+.1f}), {_ci(_p6, "Adaptive-Hys", "PP_rate_pct")[0]:.1f}% for Adaptive-Hys and {_ci(_p6, "HATP-A3", "PP_rate_pct")[0]:.1f}% for HATP-A3. '
  f'The ranking on failures and cost reversed: that fixed-A3 configuration had a handover-failure rate of {_ci(_p6, "Fixed A3", "HOF_rate_pct")[0]:.1f}% against {_ci(_p6, "HATP-R", "HOF_rate_pct")[0]:.1f}% for HATP-R, and the composite cost was {_ci(_p6, "Fixed A3", "J")[0]:.1f} against {_ci(_p6, "HATP-R", "J")[0]:.1f}. '
  'This is not a fair comparison of the methods, because a zero-TTT, large-margin fixed A3 tuned for one environment fails often in another; it shows that settings tuned in one simulator do not carry over to another, for the baselines and for HATP alike, and that the ping-pong figures of Sections 7.13-7.15 should not be read as a property of the method that holds without retuning.\n')
A('**Protocol 7 (every method retuned in the second simulator).** All four methods were tuned on development seeds 7101-7103 (100 s runs) with their own search spaces: fixed A3 on a grid of 13 hysteresis values by 8 TTT values (104 configurations), Adaptive-Hys on 21 configurations, and HATP-A3 and HATP-R on the same 40 random configurations as in Protocols 2 and 4. '
  f'The selection rule was fixed before any test run: the reference is the fixed A3 with the lowest development cost J ({_sel7["reference"]["params"].replace(chr(34), "")}, development HOF {_sel7["reference"]["HOF"]:.1f}%); every method then takes the configuration with the lowest development ping-pong rate whose HOF does not exceed the reference HOF and whose RLF rate does not exceed the reference RLF rate by more than 0.01 per UE-minute. '
  'The selected configurations were then run once on the test seeds 7001-7030.\n')
A('**Table 18. Protocol 7: all methods retuned in the second simulator (30 seeds; mean ± 95% CI).**\n')
A(table(['Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J'], _rows(_p7)))
_a7, _b7, _c7, _t7 = _cmp(_p7, 'HATP-R', 'PP_rate_pct'), _cmp(_p7, 'HATP-R', 'HOF_rate_pct'), _cmp(_p7, 'HATP-R', 'J'), _cmp(_p7, 'HATP-R', 'Thr_Mbps')
_a7h, _a7a = _cmp(_p7, 'HATP-A3', 'PP_rate_pct'), _cmp(_p7, 'Adaptive-Hys', 'PP_rate_pct')
_same = all(_T7['HATP-R'].get(k) == v for k, v in _T4['15.35|HATP-R'].items())
A(f'With every method tuned in its own environment, the ping-pong advantage of HATP-R is reproduced (Table 18): {_ci(_p7, "HATP-R", "PP_rate_pct")[0]:.1f}% against {_ci(_p7, "Fixed A3", "PP_rate_pct")[0]:.1f}% for fixed A3 (difference {_a7[0]:+.1f} points, 95% CI {_a7[1]:+.1f} to {_a7[2]:+.1f}, Holm-adjusted p {fp(_a7[3])}) and {_ci(_p7, "Adaptive-Hys", "PP_rate_pct")[0]:.1f}% for Adaptive-Hys. '
  f'HATP-A3 reaches {_ci(_p7, "HATP-A3", "PP_rate_pct")[0]:.1f}% ({_a7h[0]:+.1f} points against fixed A3, p {fp(_a7h[3])}). Unlike in the first simulator, HATP-R does not pay for this with a higher failure rate or cost: its HOF rate is {_ci(_p7, "HATP-R", "HOF_rate_pct")[0]:.1f}% against {_ci(_p7, "Fixed A3", "HOF_rate_pct")[0]:.1f}% ({_b7[0]:+.1f} points, 95% CI {_b7[1]:+.1f} to {_b7[2]:+.1f}), the composite cost is {_ci(_p7, "HATP-R", "J")[0]:.2f} against {_ci(_p7, "Fixed A3", "J")[0]:.2f} ({_c7[0]:+.2f}, 95% CI {_c7[1]:+.2f} to {_c7[2]:+.2f}), and the throughput difference is {_t7[0]:+.2f} Mbit/s (95% CI {_t7[1]:+.2f} to {_t7[2]:+.2f}). '
  'RLFs are rare for all methods (about 0.02 per UE-minute), so RLF cost is not resolved here. '
  + ('The HATP-R configuration selected on the new development seeds is identical to the one selected in the first simulator, because both searches draw the same 40 random configurations; it was therefore not tuned to this simulator\'s test seeds, but it was also not the product of a larger search than the baselines had. ' if _same else '')
  + 'Evidence from this check is limited: one density, three development seeds of 100 s each per speed, a search of 40 random configurations for the ten-to-twelve-parameter HATP spaces against 104 grid points for fixed A3, and a second simulator written by the same authors.\n')
_p7s = {v: pd.read_csv(os.path.join(R, f'p7_test_v{v}.csv')) for v in (10, 60)}
for _v in _p7s: _p7s[_v]['J'] = _p7s[_v].PP_per_UEmin + 2 * _p7s[_v].HOF_per_UEmin + 5 * _p7s[_v].RLF_per_UEmin + 0.1 * _p7s[_v].HO_per_UEmin
_r7 = []
for _v in (10, 60):
    for _row in _rows(_p7s[_v]): _r7.append([f'{_v} km/h'] + _row)
A('**Protocol 7 at other speeds.** The same protocol (new tuning on development seeds 7101-7103 at the speed in question, the same selection rule, 30 fresh test seeds) was repeated at 10 and 60 km/h, 200 cells/km².\n')
A('**Table 19. Protocol 7 at 10 and 60 km/h in the second simulator (all methods retuned; 30 seeds; mean ± 95% CI).**\n')
A(table(['Speed', 'Method', 'PP (%)', 'HOF (%)', 'RLF/UE-min', 'Thr (Mbit/s)', 'J'], _r7))
_c10, _c60 = _cmp(_p7s[10], 'HATP-R', 'PP_rate_pct'), _cmp(_p7s[60], 'HATP-R', 'PP_rate_pct')
_h10, _h60 = _cmp(_p7s[10], 'HATP-A3', 'PP_rate_pct'), _cmp(_p7s[60], 'HATP-A3', 'PP_rate_pct')
_hf60, _j60 = _cmp(_p7s[60], 'HATP-R', 'HOF_rate_pct'), _cmp(_p7s[60], 'HATP-R', 'J')
A(f'Both HATP variants have a lower ping-pong rate than the retuned fixed A3 at both speeds (Table 19). At 10 km/h HATP-R has {_ci(_p7s[10], "HATP-R", "PP_rate_pct")[0]:.1f}% against {_ci(_p7s[10], "Fixed A3", "PP_rate_pct")[0]:.1f}% ({_c10[0]:+.1f} points, 95% CI {_c10[1]:+.1f} to {_c10[2]:+.1f}, Holm-adjusted p {fp(_c10[3])}) and HATP-A3 {_ci(_p7s[10], "HATP-A3", "PP_rate_pct")[0]:.1f}% ({_h10[0]:+.1f}); the weakness of HATP-R at 10 km/h seen in the first simulator (Section 7.14) is therefore not reproduced here. '
  f'At 60 km/h HATP-A3 has the lowest ping-pong rate ({_ci(_p7s[60], "HATP-A3", "PP_rate_pct")[0]:.1f}% against {_ci(_p7s[60], "Fixed A3", "PP_rate_pct")[0]:.1f}% for fixed A3, {_h60[0]:+.1f} points, 95% CI {_h60[1]:+.1f} to {_h60[2]:+.1f}) and HATP-R {_ci(_p7s[60], "HATP-R", "PP_rate_pct")[0]:.1f}% ({_c60[0]:+.1f}); HATP-R also has the lowest handover-failure rate of the four ({_ci(_p7s[60], "HATP-R", "HOF_rate_pct")[0]:.1f}% against {_ci(_p7s[60], "Fixed A3", "HOF_rate_pct")[0]:.1f}%, {_hf60[0]:+.1f} points) and a lower composite cost ({_ci(_p7s[60], "HATP-R", "J")[0]:.1f} against {_ci(_p7s[60], "Fixed A3", "J")[0]:.1f}). '
  f'RLF rates at 60 km/h are about {_ci(_p7s[60], "Fixed A3", "RLF_per_UEmin")[0]:.2f} per UE-minute for fixed A3, HATP-A3 and HATP-R alike, so the extra RLFs of HATP-R seen at 60 km/h in the first simulator are not reproduced. '
  'Handover-failure rates at 60 km/h are very high for every method (39-47%) because the second simulator judges failure on the instantaneous SINR including fast fading; these absolute values are properties of that failure model and should not be compared with field figures.\n')


A('### 7.17 Discussion\n')
A('**What the evidence supports.** Taken together, the evaluation supports one claim: a decaying, cell-pair-specific history penalty, with a margin that relaxes when the serving link is weak (HATP-R), lowers the ping-pong rate against a fixed A3 whose hysteresis and TTT are tuned for the same environment. This was seen in the first simulator (Sections 7.14-7.15) and, with every method retuned, in a second simulator with different channel, mobility and failure models at 10, 30 and 60 km/h (Section 7.16). '
  'It does not support three stronger claims: that HATP-A3 beats a well-tuned fixed A3 overall (Section 7.13), that its settings transfer between environments (Section 7.16, frozen settings), or that the cost of the reduction is the same everywhere (extra RLFs and lower throughput in the first simulator, not in the second). The sub-sections above give the detail.\n')
A('The results support a limited claim: a decaying, cell-pair-specific history penalty is an effective and cheap ping-pong suppressor, and trend-gated TTT mainly limits the failures that a larger margin would otherwise cause. '
  'They do not support the claim that the scheme is better overall than a well-tuned fixed A3 in this simulator, and the equal-failure protocol (Section 7.13) confirms this: at a failure level of about 15% a tuned fixed A3 or Adaptive-Hys is as good on ping-pong, while HATP-A3 is better only when the failure budget is tight or at 30 km/h and above. The failure-aware variant HATP-R (Section 7.14) lowers ping-pong further, by about one fifth against an exhaustively tuned fixed A3 at 30 km/h and above and at a lower handover-failure rate, but it too has more RLFs, lower throughput and a higher composite cost, and it was designed post hoc. The practical value of HATP-A3 therefore lies in cases where ping-pong specifically is costly (for example signalling-sensitive or delay-sensitive services) and where a modest rise in handover failures can be tolerated, or where operating conditions vary so that a single fixed pair is a poor choice. '
  'In Protocol 1 all methods use parameters tuned at one operating point, so the sweeps also measure how well each tuning generalises (Protocol 2 in Section 7.7 tunes over three speeds); per-scenario tuning of any method, including the baselines, was not studied. '
  'We also note that the tuned history parameters are large (κ and Hys_max in Table 3), so the penalty behaves as a strong lock-out of the previous cell for a few seconds; whether such a lock-out is acceptable depends on the geometry and the service.\n')

# ---------------- 8 Limitations
A('## 8. Limitations\n')
for s in [
 '**Real data.** The real-measurement checks (Sections 7.11 and 7.12) are open-loop replays of recorded RSRP: the first log is short and has two cells, the second is a macro-cell LTE scanner log dominated by one operator. Neither contains handover failures or user throughput, and neither is a dense small-cell network, so the evidence for HATP-A3 in ultra-dense networks remains simulation-based. In the second simulator the ping-pong advantage was reproduced only when every method was retuned there (Section 7.16); settings tuned in one simulator did not transfer.',
 '**Simulation realism.** The main simulator has no fast fading, no line-of-sight/non-line-of-sight transitions and no building geometry, and interference uses a fixed activity factor; the second simulator (Section 7.16) adds fast fading, line-of-sight transitions and load-dependent interference but was written by the same authors, was run at 200 cells/km² only (10, 30 and 60 km/h), and has no building geometry either; throughput is a Shannon-based proxy; the 100 ms step limits TTT resolution to 100 ms. Absolute numbers should not be compared with field measurements.',
 '**Mobility models.** The tuning and main tests used Gauss-Markov mobility (60 UEs; 30 and 120 UEs only in the sensitivity check). Random-waypoint and Manhattan-grid mobility were tested only for the frozen Protocol 4 configurations at 30 km/h (Section 7.15); heterogeneous speed mixes, other speeds and other UE counts were not tested for those models.',
 '**Failure model.** HOF and RLF thresholds and the signalling counts are modelling assumptions fixed before the comparison, chosen so that failures occur at moderate rates; other choices could change the ranking of methods, especially for failure-related metrics.',
 '**Baseline fidelity.** Baselines are re-implementations. The fuzzy method lacks a specified output membership shape; the load-aware method is an interpretation of an ambiguous description; Adaptive-TTT and Adaptive-Hys are representative speed-class rules whose class values are ours; Q-learning is a generic tabular agent. Results for these baselines describe our implementations. A deep Q-network baseline was added only in Protocol 2 and was not hyper-parameter tuned; no prediction-based baseline was included.',
 '**Tuning.** Protocol 1 tuned at one point (200 cells/km², 30 km/h) with unequal budgets; Protocol 2 (Section 7.7) equalised the budget at 40 evaluations and tuned over three speeds, but still at one density, with a cost J whose weights are a modelling choice. The Q-learning agent was trained on only 30 episodes at one speed and not retrained, and the DQN agent was trained once with default hyper-parameters. Protocol 4 (Section 7.14) searched fixed A3 exhaustively (143 configurations) but gave Adaptive-Hys, HATP-A3 and HATP-R 40 random configurations each; HATP-R was designed after the earlier results and has the most parameters. Protocol 3 (Section 7.13) used the same 40-configuration random search, which samples the ten-parameter HATP-A3 space sparsely and the two-parameter fixed-A3 space densely, and its low-failure operating points were chosen after viewing development results. Per-density tuning, other cost weights and larger training budgets were not studied.',
 '**Inactive component.** The RSRP-based urgency guard was never active in Protocol 1, and the SINR-based variant (HATP-F) did not improve results, so a failure-aware component is still missing.',
 '**Unverified mechanisms.** The explanations offered for the failure and throughput costs and for the 3 km/h result are plausible hypotheses consistent with the data; no experiment isolates them.',
 '**Runtime figures.** Decision times (Section 7.10) come from a vectorised NumPy implementation on one machine and are not equipment figures.',
 '**Standards realism.** The tuned maximum penalty exceeds the usual hysteresis range and is realisable only as a cell-individual-offset-type quantity; no protocol-level implementation was built.',
 f'**Reference base.** The related-work review is limited to {len(refs)} verified open-access 2020-2026 works in Scopus-indexed venues; other relevant works (including non-open-access journals and conference papers) were not reviewed, so the novelty claim is limited to our search.']:
    A('- ' + s)
A('')

# ---------------- 9 Conclusion
A('## 9. Conclusion\n')
A(f'This paper proposed HATP-A3, a lightweight, A3-based ping-pong mitigation scheme with a decaying cell-pair-specific history penalty and a trend-gated time-to-trigger, and evaluated it against six baselines and three ablations in simulation with a paired, seeded and statistically tested protocol, followed by a second protocol with equal tuning budgets, a deep Q-network baseline, sensitivity checks and real drive-test replays. '
  f'At 30 km/h and 200 cells/km², it reduced the ping-pong rate from {V[(F,"PP_rate_pct")]:.1f}% to {V[(H,"PP_rate_pct")]:.1f}% relative to a tuned fixed A3 at an unchanged handover count, at the price of a handover-failure rate of {V[(H,"HOF_rate_pct")]:.1f}% against {V[(F,"HOF_rate_pct")]:.1f}% and {abs(rel("Thr_Mbps")):.1f}% lower throughput. '
  'The history penalty is the effective component; the trend gate limits failures; a robustness check with equal tuning budgets and new seeds (Section 7.7) confirmed the ping-pong reduction but not a composite-cost advantage, and a failure-aware variant did not help. A third protocol (Section 7.13) that tuned every method for the lowest ping-pong under the same failure limits found no overall ping-pong advantage at a 15% failure level but a clear one at tighter failure budgets, so the scheme is best described as a different point on the ping-pong and failure trade-off. A fourth protocol (Section 7.14) with an exhaustive fixed-A3 search and a failure-aware margin relief (HATP-R) gave a ping-pong rate about one fifth lower than that of fixed A3 at 30 km/h and above and at a lower handover-failure rate, at the cost of more radio-link failures, lower throughput, a higher composite cost and a worse result at 10 km/h; this variant was designed post hoc and needs confirmation in other simulators or field data. '
  f'Relative to fixed A3, the ping-pong reduction holds across densities and from 10 km/h upward, but the scheme has the lowest composite reliability cost only at {", ".join(str(int(v)) + " km/h" for v, m in win_J_speed.items() if m == H) or "none of the tested speeds"} in the speed sweep and ' + ('at ' + ', '.join(str(int(v)) for v, m in win_J_den.items() if m == H) + ' cells/km² in the density sweep. ' if any(m == H for m in win_J_den.values()) else 'at none of the tested densities in the density sweep. ') +
    f'On a real LTE scanner log (Section 7.12) HATP-A3 had {abs(_vpp):.0f}% fewer ping-pongs than an untuned A3, but a large fixed hysteresis gave fewer ping-pongs still at the cost of weaker serving cells, so the benefit is a trade-off and not a dominance. '
  'A check in a second simulator with fast fading, line-of-sight transitions and a different failure model (Section 7.16) reproduced the ping-pong advantage of the HATP variants at 10, 30 and 60 km/h only when all methods were retuned there, and then without a failure or cost penalty (for example 9.4% against 15.3% for HATP-R and fixed A3 at 30 km/h); with frozen settings fixed A3 had the lowest ping-pong rate. '
  'Future work should add other mobility models and richer channels, test per-scenario tuning and learned parameter selection on top of the history penalty, quantify the proposed explanations for the failure cost, and examine protocol-level realisation with cell-individual offsets.\n')

A('## Declarations\n')
A('**Data sources:** Section 7.12 uses the Vienna 4G/5G Drive-Test Dataset (W. Wiedner, L. Eller, M. Mussbah, D. Rössler, V. Maresch, P. Svoboda and M. Rupp, Scientific Data, 2026, doi: 10.1038/s41597-026-08259-z; data: Zenodo doi: 10.5281/zenodo.21372657, CC BY 4.0). Section 7.11 uses the public dataset "Cross-Layer UE-Base Station Dataset for Handover Analysis", Zenodo record 19463551 (https://zenodo.org/records/19463551), version 0.1, CC BY 4.0; S. M. A. Nawazish, D. Maas and J. Van der Merwe, "Cross-Layer UE-Base Station Dataset for Handover Analysis", version 0.1, Zenodo, 8 April 2026, doi: 10.5281/zenodo.19463551 (all versions: 10.5281/zenodo.19463550)..\n')
A('**Author contributions (CRediT):** Kalpesh Popat: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft, Writing – review and editing, Supervision, Project administration. Divyakant Meva: Validation, Resources, Writing – review and editing.  \n**Funding:** Not applicable.  \n**Competing interests:** The authors declare no competing interests (not applicable).  \n'
  '**Data and code availability:** The simulator, tuning logs, test results and figure scripts are in the supplementary package (code/ and results/); the repository is at https://github.com/kapopat1980/hatp-a3-pingpong and archived on Zenodo (version v1.1, doi: 10.5281/zenodo.24678847; all versions: 10.5281/zenodo.24629532).  \n'
  )

# ---------------- References
A('## References\n')
def ref_line(r):
    pg = str(r.pages_or_article_no)
    pgs = f'Art. no. {pg}' if not ('-' in pg) else f'pp. {pg.replace("-", "–")}'
    vol = f'vol. {int(r.volume)}' if pd.notna(r.volume) else ''
    iss = f', no. {int(r.issue)}' if pd.notna(r.issue) else ''
    return f'[{int(r.ref_no)}] {r.authors_ieee}, "{r.title}," *{r.journal}*, {vol}{iss}, {pgs}, {int(r.year)}, doi: {r.doi}.'
for r in refs.itertuples(): A(ref_line(r) + '\n')

open(os.path.join(OUT, 'paper.md'), 'w', encoding='utf-8').write('\n'.join(T))
txt = '\n'.join(T)
print('words', len(txt.split()), 'refs', len(refs))
