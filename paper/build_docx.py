# -----------------------------------------------------------------------------
# Shared precision fluctuations break Markov blankets: superstatistics links
# nonadditive entropy to the free energy principle -- code accompanying the paper.
#
# Author:      Bruno Duarte Gomes <brunodgomes@ufpa.br>
# Affiliation: Laboratório de Neurofisiologia Eduardo Oswaldo Cruz, Instituto de
#              Ciências Biológicas, and Laboratório de Simulação e Biologia
#              Computacional, Centro de Computação de Alto Desempenho e
#              Inteligência Artificial, Universidade Federal do Pará (UFPA),
#              Belém, PA, Brazil
# Repository:  https://github.com/labneoc/superstatistical-markov-blankets
# Licence:     MIT (see LICENSE). Copyright (c) 2026 Bruno Duarte Gomes
# -----------------------------------------------------------------------------
r"""Build a submission-quality Word version of manuscript.tex (or supplementary.tex).

    python build_docx.py manuscript      # needs manuscript.aux from a pdflatex run

What it does
1. Resolves \cite and \ref from the .aux file, so the Word file carries the same
   reference and equation numbers as the PDF.
2. Turns the bibliography into a numbered list, prefixes figure captions with
   "Figure n." and marks numbered equations.
3. Converts with pandoc (equations become native, editable Word equations).
4. Post-processes with python-docx: Times New Roman 12 pt, double spacing,
   continuous line numbers, page numbers, equation numbers flush right,
   a page break after the abstract.
"""
import copy, re, subprocess, sys
from docx import Document
from docx.enum.text import WD_LINE_SPACING, WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

name = sys.argv[1]
aux = open(name + ".aux").read()
cites = dict(re.findall(r"\\bibcite\{([^}]*)\}\{\{?(\d+)", aux))
labels = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux))


def compress(nums):
    nums = sorted(set(nums)); out = []; i = 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(str(nums[i]) if j == i else (f"{nums[i]},{nums[j]}" if j == i + 1 else f"{nums[i]}–{nums[j]}"))
        i = j + 1
    return "[" + ",".join(out) + "]"


src = open(name + ".tex").read()
pre, body = src.split("\\begin{document}", 1)
cmds = "".join(l + "\n" for l in pre.splitlines() if l.startswith("\\newcommand"))

# citations and cross-references
body = re.sub(r"\s*\\cite\{([^}]*)\}",
              lambda m: " " + compress([int(cites[k.strip()]) for k in m.group(1).split(",")]), body)
body = re.sub(r"\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), body)

# numbered equations -> display math followed by a marker paragraph
eq_counter = [0]
def eq(m):
    eq_counter[0] += 1
    inner = re.sub(r"\\label\{[^}]*\}", "", m.group(1))
    return f"\\[{inner}\\]\n\n@@EQ{eq_counter[0]}@@\n\n"
body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eq, body, flags=re.S)
body = re.sub(r"\\label\{[^}]*\}", "", body)

# figure and table captions get their numbers
tab_prefix = "S" if "\\thetable}{S" in pre else ""
counters = {"figure": 0, "table": 0}
def env(m):
    kind = m.group(1); counters[kind] += 1
    label = f"Figure {counters[kind]}." if kind == "figure" else f"Table {tab_prefix}{counters[kind]}."
    inner = m.group(2).replace("\\caption{", f"\\caption{{\\textbf{{{label}}} ", 1)
    inner = re.sub(r"\\adjustbox\{[^}]*\}\{(\\begin\{tabular\}.*?\\end\{tabular\})\}", r"\1", inner, flags=re.S)
    return f"\\begin{{{kind}}}{inner}\\end{{{kind}}}"
body = re.sub(r"\\begin\{(figure|table)\}(.*?)\\end\{\1\}", env, body, flags=re.S)
fig_counter = [counters["figure"]]
# bibliography -> numbered paragraphs
def bib(m):
    items = re.split(r"\\bibitem\{[^}]*\}", m.group(1))[1:]
    paras = [f"{i}. {it.strip()}" for i, it in enumerate(items, 1)]
    return "\\section*{References}\n\n" + "\n\n".join(paras) + "\n"
body = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", bib, body, flags=re.S)
body = re.sub(r"\\setlength\{\\itemsep\}\{[^}]*\}", "", body)

# page break after the title page / abstract
body = body.replace("\\end{titlepage}", "\n\n@@PAGEBREAK@@\n\n\\end{titlepage}")
for cmd in ("\\linenumbers", "\\onehalfspacing"):
    body = body.replace(cmd, "")

tmp = "_docx_tmp.tex"
open(tmp, "w").write("\\documentclass{article}\n" + cmds + "\\begin{document}" + body)
subprocess.run(["pandoc", tmp, "-o", name + ".docx", "--resource-path=.", "--number-sections"], check=True)

# ------------------------------------------------------------------ post-process
doc = Document(name + ".docx")
FONT = "Times New Roman"

def set_font(style, size=None, bold=None, italic=None, color=True):
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rfonts.get(qn(a)) is not None:
            del rfonts.attrib[qn(a)]
    if size: style.font.size = Pt(size)
    if bold is not None: style.font.bold = bold
    if italic is not None: style.font.italic = italic
    if color: style.font.color.rgb = RGBColor(0, 0, 0)

for st in doc.styles:
    if st.type != 1:  # paragraph and character styles only
        continue
    try:
        set_font(st)
    except Exception:
        pass
for sname, size, bold in [("Normal", 12, None), ("Body Text", 12, None), ("First Paragraph", 12, None),
                          ("Compact", 12, None), ("Heading 1", 13, True), ("Heading 2", 12, True),
                          ("Heading 3", 12, True), ("Image Caption", 11, None), ("Caption", 11, None)]:
    match = [s for s in doc.styles if s.name and s.name.lower() == sname.lower()]
    if match:
        st = match[0]
        set_font(st, size, bold, False if sname.startswith("Heading") else None)
        pf = st.paragraph_format
        pf.line_spacing_rule = WD_LINE_SPACING.DOUBLE
        if sname.startswith("Heading"):
            pf.space_before, pf.space_after = Pt(12), Pt(6)
        elif sname in ("Image Caption", "Caption"):
            pf.space_before, pf.space_after = Pt(4), Pt(12)
        else:
            pf.space_before, pf.space_after = Pt(0), Pt(0)
            if sname in ("Body Text",):
                pf.first_line_indent = Cm(0)

sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin = sec.bottom_margin = Cm(2.5)
text_width = sec.page_width - sec.left_margin - sec.right_margin

# continuous line numbers
ln = OxmlElement("w:lnNumType")
ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "283")
pgMar = sec._sectPr.find(qn("w:pgMar"))
for a, v in (("w:header", "709"), ("w:footer", "709"), ("w:gutter", "0")):
    if pgMar.get(qn(a)) is None:
        pgMar.set(qn(a), v)
pgMar.addnext(ln)

# page number in the footer
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fp.add_run()
    if kind:
        fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), kind); r._r.append(fc)
    else:
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; r._r.append(it)
    r.font.name = FONT; r.font.size = Pt(11)

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
body_el = doc.element.body
paras = list(doc.paragraphs)
for i, p in enumerate(paras):
    t = p.text.strip()
    m = re.fullmatch(r"@@EQ(\d+)@@", t)
    if m:
        # find the preceding paragraph holding display math
        j = i - 1
        while j >= 0 and paras[j]._p.find(".//" + M + "oMathPara") is None:
            j -= 1
        target = paras[j]._p
        omp = target.find(".//" + M + "oMathPara")
        omath = omp.find(M + "oMath")
        # borderless 3-cell table: spacer | display equation (centred) | number (right)
        tw = int(text_width / 635); widths = (int(tw * 0.1), int(tw * 0.8), tw - 2 * int(tw * 0.1))
        newp = OxmlElement("w:tbl")
        tblPr = OxmlElement("w:tblPr")
        tblW = OxmlElement("w:tblW"); tblW.set(qn("w:w"), str(tw)); tblW.set(qn("w:type"), "dxa"); tblPr.append(tblW)
        jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); tblPr.append(jc)
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "nil"); borders.append(e)
        tblPr.append(borders)
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
        newp.append(tblPr)
        grid = OxmlElement("w:tblGrid")
        for w in widths:
            gc = OxmlElement("w:gridCol"); gc.set(qn("w:w"), str(w)); grid.append(gc)
        newp.append(grid)
        tr = OxmlElement("w:tr")
        for k, w in enumerate(widths):
            tc = OxmlElement("w:tc"); tcPr = OxmlElement("w:tcPr")
            tcW = OxmlElement("w:tcW"); tcW.set(qn("w:w"), str(w)); tcW.set(qn("w:type"), "dxa"); tcPr.append(tcW)
            va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
            tc.append(tcPr)
            cp = OxmlElement("w:p"); cpp = OxmlElement("w:pPr")
            sp = OxmlElement("w:spacing"); sp.set(qn("w:before"), "60"); sp.set(qn("w:after"), "60")
            sp.set(qn("w:line"), "240"); sp.set(qn("w:lineRule"), "auto"); cpp.append(sp)
            al = OxmlElement("w:jc"); al.set(qn("w:val"), ("left", "center", "right")[k]); cpp.append(al)
            cp.append(cpp)
            if k == 1:
                para = OxmlElement("m:oMathPara"); para.append(copy.deepcopy(omath)); cp.append(para)
            elif k == 2:
                rr = OxmlElement("w:r"); tt = OxmlElement("w:t"); tt.text = f"({m.group(1)})"; rr.append(tt); cp.append(rr)
            tc.append(cp); tr.append(tc)
        newp.append(tr)
        # equation paragraphs that hold only the display math are replaced; otherwise insert after
        if target.find(".//" + qn("w:t")) is None and len(target.findall(".//" + M + "oMathPara")) == 1:
            target.addprevious(newp); target.getparent().remove(target)
        else:
            omp.getparent().remove(omp) if omp.getparent().tag == qn("w:p") else None
            target.addnext(newp)
        p._p.getparent().remove(p._p)
    elif t == "@@PAGEBREAK@@":
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        br = OxmlElement("w:br"); br.set(qn("w:type"), "page")
        run = OxmlElement("w:r"); run.append(br); p._p.append(run)

# schema order inside m:dPr is begChr, sepChr, endChr, grow
for dpr in body_el.iter(M + "dPr"):
    kids = {c.tag: c for c in dpr}
    order = [M + t for t in ("begChr", "sepChr", "endChr", "grow", "shp", "ctrlPr")]
    present = [kids[t] for t in order if t in kids]
    for c in present: dpr.remove(c)
    for c in present: dpr.append(c)

# figures: full text width
for shape in doc.inline_shapes:
    ratio = shape.height / shape.width
    shape.width = int(text_width); shape.height = int(text_width * ratio)

# turn off line numbering on the reference list is not needed; keep continuous numbering
doc.save(name + ".docx")
subprocess.run(["rm", "-f", tmp])
left = [p.text for p in Document(name + ".docx").paragraphs if "@@" in p.text]
print(f"{name}.docx written; {eq_counter[0]} numbered equations, {fig_counter[0]} figures; leftover markers: {len(left)}")

# put pandoc's XML into strict schema order (see fix_docx_order.py)
subprocess.run([sys.executable, "fix_docx_order.py", name + ".docx"], check=True)
