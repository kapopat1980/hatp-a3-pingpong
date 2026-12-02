"""paper.md -> paper.docx (pandoc) with table borders/small font -> paper.pdf (LibreOffice)."""
import re, subprocess, os
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
W = os.path.join(os.path.dirname(__file__), '..'); os.chdir(W)
md = open('manuscript/paper.md', encoding='utf-8').read()
md = re.sub(r'!\[Figure [^\]]*\]\(', '![](', md)          # caption is the italic line below the image

BIO = """

## Author biographies

![](popat.jpg){width=3.2cm}

**Kalpesh Popat** received his B.C.A. and M.C.A. degrees in computer applications, and his Ph.D. degree in computer science from Gujarat Technological University, Ahmedabad, India, in 2017. From 2006 to 2010, he served as a Senior Lecturer at Smt. J. J. Kundalia College, Rajkot, India. In July 2010, he joined the Faculty of Computer Applications at Marwadi University (Marwadi Education Foundation's Group of Institutions), Rajkot, India, as an Assistant Professor, and was promoted to Associate Professor in November 2021. He has authored numerous research papers in peer-reviewed journals and international conference proceedings. His current research interests include mobile computing, cellular and ad hoc networks, artificial intelligence, machine learning, and the Internet of Things.

![](meva.jpg){width=3.2cm}

**Divyakant Meva** received his M.C.A. degree from Saurashtra University, Rajkot, India, in 2002, his M.Phil. degree in computer science from Madurai Kamaraj University, Madurai, India, in 2008, and his Ph.D. degree in computer science from Saurashtra University, Rajkot, India, in 2015. From 2002 to 2005, he was a Lecturer at Smt. R. O. Patel Women's College, Morbi, India, and from 2005 to 2010, he served as a Lecturer and Senior Lecturer at C. U. Shah College of Master of Computer Applications, Wadhwan, India. In 2010, he joined the Faculty of Computer Applications at Marwadi University, Rajkot, India, where he is currently an Associate Professor. He has authored over 60 research papers in peer-reviewed journals and international conferences. His current research interests include artificial intelligence, machine learning, deep learning applications in medical imaging and agriculture, biometric authentication, image processing, cybersecurity, and blockchain technology.
"""
md += BIO
open('manuscript/_tmp.md', 'w', encoding='utf-8').write(md)
subprocess.run(['pandoc', 'manuscript/_tmp.md', '-o', 'paper.docx', '--resource-path=manuscript'], check=True)
os.remove('manuscript/_tmp.md')
d = Document('paper.docx')
for s in d.sections:
    s.left_margin = s.right_margin = Cm(2.5); s.top_margin = s.bottom_margin = Cm(2.5)
for st in ('Normal', 'Body Text', 'First Paragraph', 'Compact'):
    try: d.styles[st].font.name = 'Times New Roman'; d.styles[st].font.size = Pt(12)
    except KeyError: pass
for st in ('Body Text','First Paragraph'):
    try: d.styles[st].paragraph_format.line_spacing = 1.5
    except KeyError: pass
for sh in d.inline_shapes:
    r = sh.height / sh.width; w = Cm(3.2) if r > 1.1 else Cm(16.0); sh.width = w; sh.height = int(w * r)
for t in d.tables:
    tblPr = t._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for e in ('top', 'bottom', 'insideH'):
        el = OxmlElement(f'w:{e}'); el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), '4'); el.set(qn('w:color'), '808080'); b.append(el)
    tblPr.append(b)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs: r.font.size = Pt(7.5)
    for c in t.rows[0].cells:
        for p in c.paragraphs:
            for r in p.runs: r.bold = True
d.save('paper.docx')
subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', 'paper.docx'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
