"""ieee/main.tex -> IEEE-style two-column Word file (Popat_Meva_HATP-A3_IEEE_Access_manuscript.docx)"""
import re, os, subprocess, shutil
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
W = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); T = '/tmp/dx'
shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
for d in ('figures', 'images'): shutil.copytree(f'{W}/ieee/{d}', f'{T}/{d}')
s = open(f'{W}/ieee/main.tex').read()
body = s[s.index(r'\maketitle') + 10:s.index(r'\begin{biography}')]
abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', s, re.S).group(1).strip()
kw = re.search(r'\\begin\{keywords\}(.*?)\\end\{keywords\}', s, re.S).group(1).strip()
decl = ''.join(re.findall(r'\\DeclareUnicodeCharacter\{[^}]*\}\{.*\}\n', s))
# equations: gathered -> array, add numbers
n = [0]
def eq(m):
    n[0] += 1
    b = re.sub(r'\\begin\{gathered\}(.*?)\\end\{gathered\}', lambda k: r'\begin{array}{l}' + k.group(1) + r'\end{array}', m.group(1), flags=re.S)
    return r'\begin{equation}' + b.strip() + r'\qquad\text{(%d)}' % n[0] + r'\end{equation}'
body = re.sub(r'\\begin\{equation\}(.*?)\\end\{equation\}', eq, body, flags=re.S)
# inline math -> plain text with real subscripts (robust in every renderer)
def inl(m):
    x = m.group(1)
    for _ in range(3): x = re.sub(r'\\mathrm\{([^{}]*)\}', r'\1', x)
    x = x.replace('\\sigma', 'σ').replace('\\theta', 'θ').replace('\\max', 'max')
    x = re.sub(r'_\{([^{}]*)\}', lambda k: r'\textsubscript{%s}' % k.group(1), x)
    x = re.sub(r'_(\w)', r'\\textsubscript{\1}', x)
    return x
body = re.sub(r'\\\((.*?)\\\)', inl, body, flags=re.S)

ALG = r"""\textbf{Algorithm 1 -- HATP-A3 decision step for one UE (serving cell s, previous cell p), every measurement period}
\begin{enumerate}
\item Update z ← z·exp(−Δt/τ); find the best neighbour b = argmax\textsubscript{j≠s} F\textsubscript{j}; compute m ← F\textsubscript{b} − F\textsubscript{s}; append m to the margin buffer.
\item Compute the urgency u ← clip((θ\textsubscript{hi} − F\textsubscript{s})/(θ\textsubscript{hi} − θ\textsubscript{lo}), 0, 1); set Hys\textsubscript{eff} ← Hys\textsubscript{0}.
\item If b = p: Hys\textsubscript{eff} ← min(Hys\textsubscript{max}, Hys\textsubscript{0} + κ(1 + z)·max(0, 1 − (t − t\textsubscript{left})/T\textsubscript{pp})·(1 − u)).
\item Compute the least-squares slope s\textsubscript{lin} of the last W margins; m̂ ← m + s\textsubscript{lin}·H; enter ← (m > Hys\textsubscript{eff}).
\item If m̂ < Hys\textsubscript{eff} − c and u < 0.5: enter ← false (cancel).
\item TTT ← TTT\textsubscript{lo} if (m̂ ≥ Hys\textsubscript{eff} + δ or u ≥ 0.5), else TTT\textsubscript{hi}.
\item Run the A3 timer with (enter, TTT); on expiry hand over to b.
\item On a completed handover s → b: p ← s, t\textsubscript{left} ← t; if it is a ping-pong, z ← z + 1.
\end{enumerate}
"""
body = re.sub(r'\\textbf\{Algorithm 1.*?\\end\{algorithmic\}\\end\{algorithm\}', lambda m: ALG, body, flags=re.S)
body = re.sub(r'\\begin\{adjustbox\}\{[^}]*\}', '', body).replace(r'\end{adjustbox}', '')

def roman_n(i):
    out = ''
    for v, r_ in ((10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I')):
        while i >= v: out += r_; i -= v
    return out
tn = [0]
def fix_table(m):
    blk = m.group(0); i = blk.find('\\caption{')
    if i < 0: return blk
    j = i + 9; depth = 1
    while depth:
        depth += {'{': 1, '}': -1}.get(blk[j], 0); j += 1
    cap = blk[i + 9:j - 1]; tn[0] += 1
    blk = blk[:i] + blk[j:]
    blk = re.sub(r'^\\begin\{table\*?\}(\[[^\]]*\])?', lambda _: '\\begin{table}' + '\n\n' + '\\textbf{TABLE %s. %s}' % (roman_n(tn[0]), cap) + '\n\n', blk)
    return blk.replace('\\end{table*}', '\\end{table}')
body = re.sub(r'\\begin\{table\*?\}.*?\\end\{table\*?\}', fix_table, body, flags=re.S)

def tx(m):
    first = m.group(2).split('\\\\')[0]
    n_ = first.count('&') + 1
    return '\\begin{tabular}{' + 'l' * n_ + '}' + m.group(2) + '\\end{tabular}'
body = re.sub(r'\\begin\{tabularx\}\{[^\n]*\}\n(.*?)\\end\{tabularx\}', lambda m: tx(type('M', (), {'group': lambda self, i: {2: m.group(1)}[i]})()), body, flags=re.S)
# references -> numbered paragraphs
body = body.replace(r'\begin{thebibliography}{99}', r'\section*{References}')
body = body.replace(r'\end{thebibliography}', '')
k = [0]
def bib(m): k[0] += 1; return '\n\n[%d] ' % k[0]
body = re.sub(r'\\bibitem\{[^}]*\}\s*', bib, body)
pre = '\\documentclass{article}\n\\usepackage{amsmath,amssymb,graphicx,booktabs,tabularx,longtable,url,adjustbox,algorithmic,algorithm,textcomp}\n\\newlength{\\xfigwd}\n' + decl
open(f'{T}/b.tex', 'w').write(pre + '\\begin{document}\n' + body + '\n\\end{document}\n')
r = subprocess.run(['pandoc', 'b.tex', '-f', 'latex', '-t', 'docx', '-o', 'b.docx', '--resource-path=.'], cwd=T, capture_output=True, text=True)
print('pandoc warnings:', r.stderr.count('Could not'))
d = Document(f'{T}/b.docx')
FONT = 'Times New Roman'
STY = {st.name: st for st in d.styles}
def setfont(st, size, bold=None, italic=None):
    st.font.name = FONT; st.font.size = Pt(size)
    rpr = st.element.get_or_add_rPr(); rf = rpr.find(qn('w:rFonts'))
    if rf is None: rf = OxmlElement('w:rFonts'); rpr.append(rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'): rf.set(qn(a), FONT)
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    if bold is not None: st.font.bold = bold
    if italic is not None: st.font.italic = italic
    st.font.color.rgb = None
for name in ('Normal', 'Body Text', 'First Paragraph', 'Compact'):
    st = STY[name]; setfont(st, 10)
    pf = st.paragraph_format; pf.space_before = Pt(0); pf.space_after = Pt(0 if name == 'Compact' else 3); pf.line_spacing = 1.0
    if name != 'Compact': pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for name in ('Heading 1', 'Heading 2'):
    st = STY[name]; setfont(st, 10, bold=False, italic=(name == 'Heading 2'))
    st.paragraph_format.space_before = Pt(8); st.paragraph_format.space_after = Pt(3); st.paragraph_format.keep_with_next = True
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == 'Heading 1' else WD_ALIGN_PARAGRAPH.LEFT
for name in ('Table Caption', 'Image Caption', 'Captioned Figure', 'Figure'):
    st = STY[name]; setfont(st, 8, italic=False); st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER; st.paragraph_format.space_after = Pt(3)
STY['Table Caption'].paragraph_format.keep_with_next = True
# headings: numbering
def roman(i): return ['I','II','III','IV','V','VI','VII','VIII','IX','X','XI','XII','XIII','XIV'][i-1]
UNNUM = ('data and code', 'author contributions', 'competing', 'references', 'acknowledg')
h1 = h2 = 0
for p in d.paragraphs:
    if p.style.name == 'Heading 1':
        t = p.text.strip()
        if t.lower().startswith(UNNUM): txt = t.upper()
        else: h1 += 1; h2 = 0; txt = f'{roman(h1)}. {t.upper()}'
        for r_ in p.runs[1:]: r_._r.getparent().remove(r_._r)
        p.runs[0].text = txt
    elif p.style.name == 'Heading 2':
        h2 += 1; t = p.text.strip()
        for r_ in p.runs[1:]: r_._r.getparent().remove(r_._r)
        p.runs[0].text = f'{chr(64 + h2)}. {t}'
# paragraph "References" is a section* heading -> pandoc makes Heading 1 already
# images
for sh in d.inline_shapes:
    ratio = sh.height / sh.width; w = Cm(8.6); sh.width = w; sh.height = int(w * ratio)
# tables
for t in d.tables:
    tblPr = t._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for e in ('top', 'bottom', 'insideH'):
        el = OxmlElement(f'w:{e}'); el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), '4'); el.set(qn('w:color'), '808080'); b.append(el)
    tblPr.append(b)
    tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), '5000'); tw.set(qn('w:type'), 'pct')
    for old in tblPr.findall(qn('w:tblW')): tblPr.remove(old)
    tblPr.append(tw)
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'autofit'); tblPr.append(lay)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for r_ in p.runs: r_.font.size = Pt(6.5); r_.font.name = FONT
    for c in t.rows[0].cells:
        for p in c.paragraphs:
            for r_ in p.runs: r_.bold = True
# page setup: Letter, two columns
def set_cols(sec, n, space=0.5):
    sp = sec._sectPr; cols = sp.find(qn('w:cols'))
    if cols is None: cols = OxmlElement('w:cols'); sp.append(cols)
    cols.set(qn('w:num'), str(n)); cols.set(qn('w:space'), str(int(space / 2.54 * 1440)))
sec = d.sections[0]
sec.page_width = Cm(21.59); sec.page_height = Cm(27.94)
sec.left_margin = sec.right_margin = Cm(1.6); sec.top_margin = Cm(1.9); sec.bottom_margin = Cm(1.9)
set_cols(sec, 2)
ty = OxmlElement('w:type'); ty.set(qn('w:val'), 'continuous'); sec._sectPr.insert(0, ty)
# bibliography paragraphs smaller
inref = False
for p in d.paragraphs:
    if p.style.name == 'Heading 1': inref = p.text.strip() == 'REFERENCES'
    elif inref:
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.7); p.paragraph_format.first_line_indent = Cm(-0.7); p.paragraph_format.space_after = Pt(2)
        for r_ in p.runs: r_.font.size = Pt(8)
# ---- front matter (one column) inserted at top
first = d.paragraphs[0]
def para_before(text='', size=10, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.CENTER, after=2, runs=None):
    p = first.insert_paragraph_before(style=STY['Normal'])
    p.alignment = align; p.paragraph_format.space_after = Pt(after)
    for t_, b_, i_ in (runs or [(text, bold, italic)]):
        r_ = p.add_run(t_); r_.font.size = Pt(size); r_.bold = b_; r_.italic = i_; r_.font.name = FONT
    return p
para_before('History-Aware Hysteresis and Trend-Predictive Time-to-Trigger for Suppressing Ping-Pong Handovers in Ultra-Dense Small-Cell Networks', size=22, bold=True, after=8)
para_before('KALPESH POPAT (ORCID: 0000-0002-3818-3717) AND DIVYAKANT MEVA (ORCID: 0000-0001-8804-7337)', size=11, after=3)
para_before('Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India', size=9, italic=True, after=3)
para_before('Corresponding author: Kalpesh Popat (e-mail: kapopat@gmail.com).', size=9, after=3)
para_before('Funding: not applicable.', size=9, after=8)
ab = subprocess.run(['pandoc', '-f', 'latex', '-t', 'plain', '--wrap=none'], input=abstract, capture_output=True, text=True).stdout.strip()
kws = subprocess.run(['pandoc', '-f', 'latex', '-t', 'plain', '--wrap=none'], input=kw, capture_output=True, text=True).stdout.strip()
pa = para_before(runs=[('ABSTRACT ', True, True), (ab, False, False)], size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4)
pk = para_before(runs=[('INDEX TERMS ', True, True), (kws, False, False)], size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4)
# section break (continuous) after the keywords paragraph: single-column section above
sp = OxmlElement('w:sectPr')
sp.append(OxmlElement('w:type')); sp[0].set(qn('w:val'), 'continuous')
pg = OxmlElement('w:pgSz'); pg.set(qn('w:w'), str(int(21.59 / 2.54 * 1440))); pg.set(qn('w:h'), str(int(27.94 / 2.54 * 1440))); sp.append(pg)
mg = OxmlElement('w:pgMar')
for k_, v in (('top', 1.9), ('right', 1.6), ('bottom', 1.9), ('left', 1.6), ('header', 0.8), ('footer', 0.8)): mg.set(qn(f'w:{k_}'), str(int(v / 2.54 * 1440)))
sp.append(mg)
c1 = OxmlElement('w:cols'); c1.set(qn('w:num'), '1'); sp.append(c1)
pk._p.get_or_add_pPr().append(sp)
# ---- biographies (end, two-column table)
d.add_paragraph().add_run()
h = d.add_paragraph(style=STY['Heading 1']); h.add_run('AUTHOR BIOGRAPHIES')
bios = [('popat.jpg', 'Kalpesh Popat', "received his B.C.A. and M.C.A. degrees in computer applications, and his Ph.D. degree in computer science from Gujarat Technological University, Ahmedabad, India, in 2017. From 2006 to 2010, he served as a Senior Lecturer at Smt. J. J. Kundalia College, Rajkot, India. In July 2010, he joined the Faculty of Computer Applications at Marwadi University (Marwadi Education Foundation's Group of Institutions), Rajkot, India, as an Assistant Professor, and was promoted to Associate Professor in November 2021. He has authored numerous research papers in peer-reviewed journals and international conference proceedings. His current research interests include mobile computing, cellular and ad hoc networks, artificial intelligence, machine learning, and the Internet of Things."),
        ('meva.jpg', 'Divyakant Meva', "received his M.C.A. degree from Saurashtra University, Rajkot, India, in 2002, his M.Phil. degree in computer science from Madurai Kamaraj University, Madurai, India, in 2008, and his Ph.D. degree in computer science from Saurashtra University, Rajkot, India, in 2015. From 2002 to 2005, he was a Lecturer at Smt. R. O. Patel Women's College, Morbi, India, and from 2005 to 2010, he served as a Lecturer and Senior Lecturer at C. U. Shah College of Master of Computer Applications, Wadhwan, India. In 2010, he joined the Faculty of Computer Applications at Marwadi University (Marwadi Education Foundation's Group of Institutions), Rajkot, India, where he is currently an Associate Professor. He has authored over 60 research papers in peer-reviewed journals and international conferences. His current research interests include artificial intelligence, machine learning, deep learning applications in medical imaging and agriculture, biometric authentication, image processing, cybersecurity, and blockchain technology.")]
for img, name, txt in bios:
    tb = d.add_table(rows=1, cols=2); tb.autofit = False
    tp = tb._tbl.tblPr
    for old in tp.findall(qn('w:tblW')): tp.remove(old)
    tw_ = OxmlElement('w:tblW'); tw_.set(qn('w:w'), str(int(8.6 / 2.54 * 1440))); tw_.set(qn('w:type'), 'dxa'); tp.append(tw_)
    lay_ = OxmlElement('w:tblLayout'); lay_.set(qn('w:type'), 'fixed'); tp.append(lay_)
    for gc, wcm in zip(tb._tbl.tblGrid.findall(qn('w:gridCol')), (2.4, 6.2)): gc.set(qn('w:w'), str(int(wcm / 2.54 * 1440)))
    c0, c1_ = tb.rows[0].cells; c0.width = Cm(2.4); c1_.width = Cm(6.2)
    c0.paragraphs[0].add_run().add_picture(f'{W}/ieee/images/{img}', width=Cm(2.2))
    pp = c1_.paragraphs[0]; pp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r_ = pp.add_run(name.upper() + ' '); r_.bold = True; r_.font.size = Pt(8)
    r2 = pp.add_run(txt); r2.font.size = Pt(8)
    d.add_paragraph().paragraph_format.space_after = Pt(2)
out = f'{W}/Popat_Meva_HATP-A3_IEEE_Access_manuscript.docx'
d.save(out)
subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', W, out], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('ok')
