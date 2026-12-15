#!/usr/bin/env python3
"""Turn the Docs export into a submission .docx: A4, 2.54 cm margins,
Times New Roman 12 pt body; tables and figure captions 10 pt; figures full text width."""
import sys
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

src, dst = sys.argv[1], sys.argv[2]
d = Document(src)

for s in d.sections:
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.54)

# document defaults (used by runs without explicit size) -> TNR 12 pt
rpr = d.styles.element.find(qn("w:docDefaults")).find(qn("w:rPrDefault")).find(qn("w:rPr"))
fonts = rpr.find(qn("w:rFonts"))
for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
    fonts.set(qn(a), "Times New Roman")
for tag in ("w:sz", "w:szCs"):
    rpr.find(qn(tag)).set(qn("w:val"), "24")

def set_style(name, size, bold=None, before=0, after=6):
    st = d.styles[name]
    st.font.name, st.font.size = "Times New Roman", Pt(size)
    if bold is not None:
        st.font.bold = bold
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
    st.paragraph_format.line_spacing = 1.0

set_style("Normal", 12)
set_style("Heading 1", 15, True, 0, 6)
set_style("Heading 2", 12.5, True, 8, 3)

# remove the Docs byline (date + author chip) right under the title
title = d.paragraphs[0]
byline = d.paragraphs[1]
if "·" in byline.text and len(byline.text) < 40:
    byline._element.getparent().remove(byline._element)

for p in d.paragraphs:
    p.paragraph_format.line_spacing = 1.0
    if p.paragraph_format.space_after is None or p.paragraph_format.space_after > Pt(6):
        p.paragraph_format.space_after = Pt(6)
    text = p.text.strip()
    is_caption = text.startswith(("Figure ", "Table ")) and len(text) < 260
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(10 if is_caption else (r.font.size.pt if r.font.size and r.font.size.pt > 12 else 12))
    if p._element.findall(".//" + qn("w:drawing")):          # figure paragraph
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        for shape in p._element.iter(qn("wp:extent")):
            cx, cy = int(shape.get("cx")), int(shape.get("cy"))
            new_cx = int(Cm(15.9))
            shape.set("cx", str(new_cx)); shape.set("cy", str(int(cy * new_cx / cx)))
        for ext in p._element.iter(qn("a:ext")):
            if ext.get("cx"):
                cx, cy = int(ext.get("cx")), int(ext.get("cy"))
                new_cx = int(Cm(15.9))
                ext.set("cx", str(new_cx)); ext.set("cy", str(int(cy * new_cx / cx)))

for t in d.tables:
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
                for r in p.runs:
                    r.font.name, r.font.size = "Times New Roman", Pt(10)
d.save(dst)
print("saved", dst)
