"""Builds the IEEE Access (two-column) main manuscript from manuscript/paper.md (the full paper, which becomes the supplementary material).
Usage: python build_ieee.py  -> ieee/main.tex (then pdflatex)"""
import re, os, csv, subprocess, json
B = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(B, '..'); OUT = os.path.join(W, 'ieee')
md = open(os.path.join(W, 'manuscript', 'paper.md'), encoding='utf-8').read()
# ---------- split
parts = re.split(r'\n(?=#{2,3} )', md); S = {}
for p in parts:
    h = p.split('\n')[0]; S[h] = p.split('\n', 1)[1] if '\n' in p else ''
def get(prefix):
    k = [h for h in S if h.startswith(prefix) and (prefix.endswith('.') or h[len(prefix):len(prefix)+1] == ' ')]; assert len(k) == 1, prefix; return S[k[0]]
def sent(text, start):
    i = text.index(start); m = re.search(r'(?<=[a-z\)\%0-9])\.(?=\s+[A-Z(])', text[i:]); return text[i:i + m.end()] if m else text[i:]
def paras(text): return [p for p in text.strip().split('\n\n')]
def pick_para(text, start):
    r = [p for p in paras(text) if p.startswith(start)]; assert len(r) == 1, start; return r[0]

# ---------- main composition: (kind, old-heading-prefix or custom, new title)
# ---------- full paper in IEEE format: every section is kept
MAIN = []; SECMAP = {'7': 'VII'}; _sub = 0; CUR = [None]
for h in S:
    m1 = re.match(r'## (\d+)\. (.*)', h); m2 = re.match(r'### 7\.(\d+) (.*)', h)
    if m1 and m1.group(1) != '7':
        MAIN.append(('1', m1.group(2), S[h], m1.group(1))); SECMAP[m1.group(1)] = roman_s[int(m1.group(1)) - 1] if False else ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX'][int(m1.group(1)) - 1]
    elif m1: MAIN.append(('1', m1.group(2), S[h], '7'))
    elif m2:
        SECMAP['7.' + m2.group(1)] = 'VII-' + chr(65 + _sub); _sub += 1; MAIN.append(('2', m2.group(2), S[h], '7.' + m2.group(1)))
SUPPSEC = set()
# Table 1 has no bold caption in the markdown: give it one
def fix_t1(b):
    b = re.sub(r'\n\*Table 1\. (.*?)\*\n', '\n', b)
    return re.sub(r'\n(\| Ref\. \| Year \|)', '\n**Table 1. Verified 2020-2026 open-access works (Scopus-indexed venues) by approach family. Titles and DOIs are in the reference list.**\n\n\\1', b, count=1)
MAIN = [(l, t, fix_t1(b), o) for l, t, b, o in MAIN]
body_all = '\n'.join(b for _, _, b, _ in MAIN)
tab_order = re.findall(r'\*\*Table (\d+[a-d]?)\.', body_all); fig_order = [int(x) for x in re.findall(r'!\[Figure (\d+)\.', body_all)]
def roman(n):
    out = ''
    for v, r in [(10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')]:
        while n >= v: out += r; n -= v
    return out
TABMAP = {o: 'Table ' + roman(i + 1) for i, o in enumerate(tab_order)}; FIGMAP = {o: 'Fig. ' + str(i + 1) for i, o in enumerate(fig_order)}
def fix_refs(t):
    t = t.replace('Eq. (7)', 'Eq. (6)')  # md eqs 5-6 merged into one IEEE equation
    def secrep(m):
        ids = re.findall(r'\d+(?:\.\d+)?', m.group(0)); out = [SECMAP.get(i, i) for i in ids]
        return ('Section' if len(ids) == 1 else 'Sections') + ' ' + (' and '.join(out) if len(out) == 2 else ', '.join(out))
    t = re.sub(r'Sections? \d+(?:\.\d+)?(?:(?:,| and) \d+(?:\.\d+)?)*', secrep, t)
    def lab(i):
        if CUR[0] == '7.5' and i == '7' and '7a' in TABMAP: return TABMAP['7a'].split()[1] + '-' + TABMAP['7d'].split()[1]
        if i in TABMAP: return TABMAP[i].split()[1]
        if i + 'a' in TABMAP: return TABMAP[i + 'a'].split()[1] + '-' + TABMAP[i + 'd'].split()[1]
        raise SystemExit('unmapped table ref ' + i)
    def tabrep(m):
        ids = re.findall(r'\d+[a-d]?(?![a-z])', m.group(0).split(' ', 1)[1]); out = [lab(i) for i in ids]
        return ('Table ' if len(ids) == 1 and '-' not in out[0] else 'Tables ') + (' and '.join(out) if len(out) == 2 else ', '.join(out))
    t = re.sub(r'Tables? \d+[a-d]?(?:(?:,| and) \d+[a-d]?)*', tabrep, t)
    t = re.sub(r'Figure (\d+)', lambda m: FIGMAP[int(m.group(1))], t)
    return t
# ---------- LaTeX helpers
SYM = {'Hys_0': r'$\mathrm{Hys}_0$', 'Hys_max': r'$\mathrm{Hys}_{\max}$', 'Hys_eff': r'$\mathrm{Hys}_{\mathrm{eff}}$', 'Hys_min': r'$\mathrm{Hys}_{\min}$', 'Hys_base': r'$\mathrm{Hys}_{\mathrm{base}}$',
       'TTT_lo': r'$\mathrm{TTT}_{\mathrm{lo}}$', 'TTT_hi': r'$\mathrm{TTT}_{\mathrm{hi}}$', 'T_pp': r'$T_{\mathrm{pp}}$', 'S_hi': r'$S_{\mathrm{hi}}$', 'SINR_s': r'$\mathrm{SINR}_s$', 'F_s': r'$F_s$', 'F_b': r'$F_b$', 't_left': r'$t_{\mathrm{left}}$', 'θ_hi': r'$\theta_{\mathrm{hi}}$', 'θ_lo': r'$\theta_{\mathrm{lo}}$'}
def esc(s):
    s = s.replace('\\', r'\textbackslash{}')
    for a, b in [('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#'), ('$', r'\$'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')]: s = s.replace(a, b)
    return s
def cell(c):
    c = c.strip(); c = re.sub(r'\*\*(.+?)\*\*', lambda m: '\x01' + m.group(1) + '\x02', c); c = esc(c); return c.replace('\x01', r'\textbf{').replace('\x02', '}')
def table_tex(caption, tbl):
    rows = [r.strip().strip('|').split('|') for r in tbl.strip().split('\n') if not re.match(r'^\|[-| ]+\|$', r.strip())]
    n = len(rows[0]); wide = n >= 8 or sum(len(c) for c in rows[1]) > 85
    col = 'l' * 1 + 'c' * (n - 1) if n < 3 or not all(len(r) == n for r in rows) else 'l' + ('l' if rows[1][1].strip()[:1].isalpha() else 'c') + 'c' * (n - 2)
    longtxt = max(len(c) for r in rows for c in r) > 38
    if longtxt: wide = True
    env = 'table*' if wide else 'table'; w = r'\textwidth' if wide else r'\columnwidth'
    if longtxt:
        body = ' \\\\\n'.join(' & '.join(cell(c) for c in r) for r in rows[1:])
        return (f'\\begin{{table*}}[!t]\n\\caption{{{esc(caption)}}}\n\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{3pt}}\n\\begin{{tabularx}}{{\\textwidth}}{{l' + '>{\\raggedright\\arraybackslash}X' * (n - 1) + '}\n\\toprule\n'
                + ' & '.join('\\textbf{' + cell(c) + '}' for c in rows[0]) + ' \\\\\n\\midrule\n' + body + ' \\\\\n\\bottomrule\n\\end{tabularx}\n\\end{table*}\n')
    body = ' \\\\\n'.join(' & '.join(cell(c) for c in r) for r in rows[1:])
    return (f'\\begin{{{env}}}[!t]\n\\caption{{{esc(caption)}}}\n\\centering\\scriptsize\\setlength{{\\tabcolsep}}{{2.5pt}}\n\\begin{{adjustbox}}{{max width={w}}}\n\\begin{{tabular}}{{{col}}}\n\\toprule\n'
            + ' & '.join('\\textbf{' + cell(c) + '}' for c in rows[0]) + ' \\\\\n\\midrule\n' + body + ' \\\\\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{' + env + '}\n')
EQ = {1: r'v_{t+1}=a\,v_t+(1-a)\bar v+\sqrt{1-a^2}\,\sigma_v n_1,\quad \theta_{t+1}=a\,\theta_t+(1-a)\bar\theta+\sqrt{1-a^2}\,\sigma_\theta n_2',
 2: r'PL(d)=35.3\log_{10}(d_{3D})+22.4+21.3\log_{10}(f_c)-0.3(h_{UE}-1.5)\ \mathrm{[dB]},\ d_{3D}=\sqrt{d^2+(h_{BS}-h_{UE})^2}',
 3: r'\mathrm{SINR}_u=\frac{P_s}{\eta\sum_{j\neq s}P_j+N_0},\quad N_0=-174\,\mathrm{dBm/Hz}+10\log_{10}(20\,\mathrm{MHz})+9\,\mathrm{dB}',
 4: r'F_b-F_s>\mathrm{Hys}',
 5: r'HO=\tfrac{1}{N T/60}\sum_u\sum_k \mathbb{1}[\text{HO } k\text{ succeeds}],\ PP=\tfrac{1}{N T/60}\sum_u\sum_k pp_k,\ PPR=100\,\tfrac{PP}{HO}',
 6: r'RLF=\tfrac{\#\mathrm{RLF}}{N T/60},\ HOFR=100\,\tfrac{\#\mathrm{failed}}{\#\mathrm{attempts}},\ SIG=\tfrac{\#\mathrm{messages}}{N T/60}',
 7: r'J=PP+2\,HOF+5\,RLF+0.1\,HO',
 8: r'g=\max\!\big(0,1-\tfrac{t-t_{\mathrm{left}}}{T_{\mathrm{pp}}}\big),\ \pi=\kappa(1+z)\,g\,(1-u),\ \mathrm{Hys}_{\mathrm{eff}}=\min(\mathrm{Hys}_{\max},\mathrm{Hys}_0+\pi)',
 9: r'u=\mathrm{clip}\!\big(\tfrac{\theta_{\mathrm{hi}}-F_s}{\theta_{\mathrm{hi}}-\theta_{\mathrm{lo}}},0,1\big)',
 10: r'\mathrm{TTT}=\begin{cases}\mathrm{TTT}_{\mathrm{lo}}&\hat m\ge \mathrm{Hys}_{\mathrm{eff}}+\delta\ \text{(rising)}\\ \text{cancel trigger}&\hat m<\mathrm{Hys}_{\mathrm{eff}}-c,\ u<0.5\\ \mathrm{TTT}_{\mathrm{hi}}&\text{otherwise}\end{cases}'}
for _n, (_a, _b) in {1: (r',\quad \theta', r',\\ \theta'), 2: (r'\ \mathrm{[dB]},\ d_{3D}', r'\ \mathrm{[dB]},\\ d_{3D}'), 3: (r',\quad N_0', r',\\ N_0'), 5: (r',\ PP=', r',\\ PP='), 6: (r',\ HOFR', r',\\ HOFR'), 8: (r',\ \pi=', r',\\ \pi=')}.items():
    assert _a in EQ[_n], _n; EQ[_n] = r'\begin{gathered}' + EQ[_n].replace(_a, _b, 1).replace(r'+21.3\log_{10}(f_c)', r'+21.3\log_{10}(f_c)\\') + r'\end{gathered}'
ALGO = r'''\begin{algorithm}[!t]\caption{HATP-A3 decision step for one UE (serving cell $s$, previous cell $p$)}\footnotesize
\begin{algorithmic}[1]
\STATE $z\leftarrow z\,e^{-\Delta t/\tau}$; $b\leftarrow\arg\max_{j\ne s}F_j$; $m\leftarrow F_b-F_s$; append $m$ to the margin buffer
\STATE $u\leftarrow\mathrm{clip}((\theta_{\mathrm{hi}}-F_s)/(\theta_{\mathrm{hi}}-\theta_{\mathrm{lo}}),0,1)$; $\mathrm{Hys}_{\mathrm{eff}}\leftarrow\mathrm{Hys}_0$
\IF{$b=p$}\STATE $\mathrm{Hys}_{\mathrm{eff}}\leftarrow\min(\mathrm{Hys}_{\max},\mathrm{Hys}_0+\kappa(1+z)\max(0,1-(t-t_{\mathrm{left}})/T_{\mathrm{pp}})(1-u))$\ENDIF
\STATE $s_{\mathrm{lin}}\leftarrow$ least-squares slope of the last $W$ margins; $\hat m\leftarrow m+s_{\mathrm{lin}}H$; $\mathit{enter}\leftarrow(m>\mathrm{Hys}_{\mathrm{eff}})$
\IF{$\hat m<\mathrm{Hys}_{\mathrm{eff}}-c$ \AND $u<0.5$}\STATE $\mathit{enter}\leftarrow$ false (cancel)\ENDIF
\STATE $\mathrm{TTT}\leftarrow\mathrm{TTT}_{\mathrm{lo}}$ if ($\hat m\ge\mathrm{Hys}_{\mathrm{eff}}+\delta$ or $u\ge0.5$), else $\mathrm{TTT}_{\mathrm{hi}}$
\STATE run the A3 timer with $(\mathit{enter},\mathrm{TTT})$; on expiry hand over to $b$
\STATE on a completed handover $s\to b$: $p\leftarrow s$, $t_{\mathrm{left}}\leftarrow t$; if it is a ping-pong, $z\leftarrow z+1$
\end{algorithmic}\end{algorithm}
'''
RAW = []
def raw(x): RAW.append(x); return f'\n\nZZRAW{len(RAW) - 1}ZZ\n\n'
def prep(body):
    """markdown -> markdown with placeholders for tables, figures, equations, algorithm (restored after pandoc)"""
    def blk(m):
        code = m.group(1); mm = re.search(r'\((\d+)\)\s*$', code.strip().split('\n')[-1])
        if code.strip().startswith('1:'): return raw(ALGO)
        if mm and int(mm.group(1)) in EQ: n = int(mm.group(1)); return raw('\\begin{equation}\n' + EQ[n] + '\n\\end{equation}\n')
        raise SystemExit('unhandled code block: ' + code[:60])
    body = re.sub(r'```\n(.*?)```', blk, body, flags=re.S)
    body = re.sub(r'\*\*Table \d+[a-d]?\. (.*?)\*\*\n\n((?:\|[^\n]*\n?)+)', lambda m: raw(table_tex(fix_refs(m.group(1)), m.group(2))), body, flags=re.S)
    body = re.sub(r'!\[Figure \d+\. (.*?)\]\((.*?)\)', lambda m: raw('\\begin{figure}[!t]\\centering\\includegraphics[width=\\columnwidth]{figures/' + os.path.basename(m.group(2)) + '}\\caption{' + esc(fix_refs(m.group(1))) + '}\\end{figure}\n'), body, flags=re.S)
    body = fix_refs(body)
    for k, v in SYM.items(): body = re.sub(r'(?<![\w$])' + re.escape(k) + r'(?![\w])', lambda m, v=v: v, body)
    body = re.sub(r'(?<![\w$\\])([A-Za-z])_(\{[^}]+\}|[A-Za-z0-9]+)(?![\w])', lambda m: '$' + m.group(1) + '_{' + m.group(2).strip('{}').replace('≠', '\\neq ') + '}$', body)
    body = body.replace('σv', '$\\sigma_v$').replace('σθ', '$\\sigma_\\theta$')
    return body
def fix_refs_caption(c): return fix_refs(c)
def pandoc(md_text):
    r = subprocess.run(['pandoc', '-f', 'markdown-smart+raw_tex', '-t', 'latex', '--wrap=preserve'], input=md_text, capture_output=True, text=True); assert r.returncode == 0, r.stderr
    t = r.stdout
    t = re.sub(r'ZZRAW(\d+)ZZ', lambda m: RAW[int(m.group(1))], t)
    t = re.sub(r'\\hypertarget\{[^}]*\}\{%?\n?', '', t); t = t.replace('\\tightlist\n', '')
    return t
tex = []
for lvl, title, body, old in MAIN:
    CUR[0] = old
    tex.append(('\\section{' if lvl == '1' else '\\subsection{') + esc(title).replace('\\&', '\\&') + '}')
    if body.strip(): tex.append(pandoc(prep(body)))
body_tex = '\n'.join(tex)
ACR = [("a moving UE crosses", "a moving user equipment (UE) crosses"), ("The 3GPP event-A3 procedure", "The Third Generation Partnership Project (3GPP) event-A3 procedure"),
       ("serving and target RSRP as", "serving and target reference signal received power (RSRP) as"), ("when the serving SINR falls. Both", "when the serving signal-to-interference-plus-noise ratio (SINR) falls. Both"),
       ("in LTE-A HetNets", "in Long Term Evolution-Advanced (LTE-A) heterogeneous networks"), ("direction-aware HCP optimisation", "direction-aware handover control parameter (HCP) optimisation"),
       ("an LSTM-aided digital twin", "a long short-term memory (LSTM)-aided digital twin"), ("multi-KPI reward", "multi-key-performance-indicator (KPI) reward"),
       ("3GPP UMi non-line-of-sight form", "3GPP urban micro (UMi) non-line-of-sight (NLOS) form"), ("configured in NR.", "configured in New Radio (NR).")]
for _a, _b in ACR:
    assert body_tex.count(_a) >= 1, _a
    body_tex = body_tex.replace(_a, _b, 1)
# ---------- front matter
abstract = re.search(r'## Abstract\n\n(.*?)\n\n\*\*Keywords', md, re.S).group(1).strip()
abstract = pandoc(abstract).strip()
KW = 'Handover, ping-pong, ultra-dense networks, small cells, 3GPP A3 event, time-to-trigger, hysteresis, mobility robustness optimization, 5G, B5G'
# ---------- references
refs = list(csv.DictReader(open(os.path.join(W, 'REFS.csv'), encoding='utf-8')))
def bib(r):
    s = f"{esc(r['authors_ieee'])}, ``{esc(r['title'])},'' \\textit{{{esc(r['journal'])}}}"
    if r['volume']: s += f", vol. {esc(r['volume'])}"
    if r['issue']: s += f", no. {esc(r['issue'])}"
    if r['pages_or_article_no']: s += f", {'pp.' if '-' in r['pages_or_article_no'] or '–' in r['pages_or_article_no'] else 'Art. no.'} {esc(r['pages_or_article_no'])}"
    s += f", {r['year']}"
    if r['doi']: s += f", doi: {esc(r['doi'])}"
    return f"\\bibitem{{r{r['ref_no']}}} {s}."
bibtex = '\\begin{thebibliography}{99}\n\\footnotesize\n' + '\n'.join(bib(r) for r in sorted(refs, key=lambda r: int(r['ref_no']))) + '\n\\end{thebibliography}\n'
uni = {'00B1': r'\ensuremath{\pm}', '2212': r'\ensuremath{-}', '00B7': r'\ensuremath{\cdot}', '00B2': r'\ensuremath{^2}', '2013': '--', '2014': '---', '03B8': r'\ensuremath{\theta}', '2190': r'\ensuremath{\leftarrow}', '2192': r'\ensuremath{\rightarrow}',
       '2265': r'\ensuremath{\geq}', '00B5': r'\ensuremath{\mu}', '03BC': r'\ensuremath{\mu}', '03B7': r'\ensuremath{\eta}', '03A3': r'\ensuremath{\Sigma}', '03BA': r'\ensuremath{\kappa}', '0394': r'\ensuremath{\Delta}', '03B4': r'\ensuremath{\delta}', '03C1': r'\ensuremath{\rho}',
       '2260': r'\ensuremath{\neq}', '03C4': r'\ensuremath{\tau}', '00D7': r'\ensuremath{\times}', '03C0': r'\ensuremath{\pi}', '2026': r'\ldots', '2264': r'\ensuremath{\leq}', '2208': r'\ensuremath{\in}', '03C3': r'\ensuremath{\sigma}', '0304': '', '0302': '', '03B1': r'\ensuremath{\alpha}', '00A0': '~', '2009': r'\,', '2248': r'\ensuremath{\approx}'}
pre = '\\documentclass{ieeeaccess}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n' + ''.join(f'\\DeclareUnicodeCharacter{{{k}}}{{{v}}}\n' for k, v in uni.items()) + r'''\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}\usepackage{algorithmic}\usepackage{algorithm}\usepackage{graphicx}\usepackage{textcomp}\usepackage{booktabs}\usepackage{adjustbox}\usepackage{tabularx}\usepackage{longtable}\usepackage{url}
\renewcommand{\thetable}{\Roman{table}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}
\begin{document}
\newlength{\xfigwd}\setlength{\xfigwd}{\columnwidth}
\history{Manuscript submitted for review.}
\doi{10.1109/ACCESS.2026.DOI-PLACEHOLDER}
\title{History-Aware Hysteresis and Trend-Predictive Time-to-Trigger for Suppressing Ping-Pong Handovers in Ultra-Dense Small-Cell Networks}
\author{\uppercase{Kalpesh Popat}\authorrefmark{1} (ORCID: 0000-0002-3818-3717) AND \uppercase{Divyakant Meva}\authorrefmark{1} (ORCID: 0000-0001-8804-7337)}
\address[1]{Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India}
\corresp{Corresponding author: Kalpesh Popat (e-mail: kapopat@gmail.com).}
\tfootnote{[FUNDING: not applicable]}
\markboth{Popat and Meva: Suppressing ping-pong handovers in ultra-dense small-cell networks}{Popat and Meva: Suppressing ping-pong handovers in ultra-dense small-cell networks}
\begin{abstract}
''' + abstract + r'''
\end{abstract}
\begin{keywords}
''' + KW + r'''
\end{keywords}
\titlepgskip=-15pt
\maketitle
'''
back = r'''
\section*{Data and Code Availability}
The simulator, tuning logs, test results and figure scripts are at https://github.com/kapopat1980/hatp-a3-pingpong and are archived on Zenodo (version v1.1, doi: 10.5281/zenodo.24678847; all versions: 10.5281/zenodo.24629532). The real-data replays use the Utah dataset (S. M. A. Nawazish, D. Maas and J. Van der Merwe, ``Cross-Layer UE-Base Station Dataset for Handover Analysis,'' version 0.1, Zenodo, 2026, doi: 10.5281/zenodo.19463551, CC BY 4.0) and the Vienna 4G/5G Drive-Test Dataset (Wiedner et al., Scientific Data, 2026, doi: 10.1038/s41597-026-08259-z; data: Zenodo doi: 10.5281/zenodo.21372657, CC BY 4.0).

\section*{Author Contributions (CRediT)}
Kalpesh Popat: conceptualization, methodology, software, validation, formal analysis, investigation, data curation, visualization, writing (original draft, review and editing), supervision, project administration. Divyakant Meva: validation, resources, writing (review and editing).

\section*{Competing Interests}
The authors declare no competing interests.

'''
bios = r'''
\begin{biography}[{\includegraphics[width=1in,height=1.25in,keepaspectratio]{images/popat}}]{Kalpesh Popat}
received his B.C.A. and M.C.A. degrees in computer applications, and his Ph.D. degree in computer science from Gujarat Technological University, Ahmedabad, India, in 2017.

From 2006 to 2010, he served as a Senior Lecturer at Smt. J. J. Kundalia College, Rajkot, India. In July 2010, he joined the Faculty of Computer Applications at Marwadi University (Marwadi Education Foundation's Group of Institutions), Rajkot, India, as an Assistant Professor, and was promoted to Associate Professor in November 2021. He has authored numerous research papers in peer-reviewed journals and international conference proceedings. His current research interests include mobile computing, cellular and ad hoc networks, artificial intelligence, machine learning, and the Internet of Things.
\end{biography}
\begin{biography}[{\includegraphics[width=1in,height=1.25in,keepaspectratio]{images/meva}}]{Divyakant Meva}
received his M.C.A. degree from Saurashtra University, Rajkot, India, in 2002, his M.Phil. degree in computer science from Madurai Kamaraj University, Madurai, India, in 2008, and his Ph.D. degree in computer science from Saurashtra University, Rajkot, India, in 2015.

From 2002 to 2005, he was a Lecturer at Smt. R. O. Patel Women's College, Morbi, India, and from 2005 to 2010, he served as a Lecturer and Senior Lecturer at C. U. Shah College of Master of Computer Applications, Wadhwan, India. In 2010, he joined the Faculty of Computer Applications at Marwadi University (Marwadi Education Foundation's Group of Institutions), Rajkot, India, where he is currently an Associate Professor. He has authored over 60 research papers in peer-reviewed journals and international conferences. His current research interests include artificial intelligence, machine learning, deep learning applications in medical imaging and agriculture, biometric authentication, image processing, cybersecurity, and blockchain technology.
\end{biography}
\EOD
\end{document}
'''
body_tex = body_tex.replace('Proposed, Section 5', 'Proposed, Section V').replace('several points (Section 8)', 'several points (Section VIII)')
open(os.path.join(OUT, 'main.tex'), 'w', encoding='utf-8').write(pre + body_tex + back + bibtex + bios)
print('wrote main.tex', len(body_tex.split()), 'words (latex source)')
