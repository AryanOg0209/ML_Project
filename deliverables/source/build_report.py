"""Build matching Markdown, PDF and Word reports from one template.

Run: python deliverables/source/build_report.py   (needs Google Chrome)
"""
import json
import re
import sys
from pathlib import Path

import markdown
from bs4 import BeautifulSoup, NavigableString
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from playwright.sync_api import sync_playwright
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).parent))
import evidence

SRC = Path(__file__).resolve().parent
OUT = SRC.parent / "final_report"
NAME = "PID7_Nexus"  # <Problem ID>_<Team Name>
MAX_PAGES = 9
CSS = """
@page { size: A4; margin: 14mm 17mm 15mm 17mm; }
body { font-family: 'Times New Roman', serif; font-size: 10.8pt; line-height: 1.1; color: #000; margin: 0; }
h1 { font-size: 16pt; text-align: center; margin: 0 0 4pt; }
h2 { font-size: 12.3pt; margin: 6pt 0 2pt; break-after: avoid; }
h3 { font-size: 10.8pt; margin: 4pt 0 1.5pt; break-after: avoid; }
p { margin: 0 0 3.6pt; text-align: justify; hyphens: auto; orphans: 2; widows: 2; }
p.authors { text-align: center; line-height: 1.15; margin-bottom: 3pt; }
a { color: #000; overflow-wrap: anywhere; }
img[src$="app.png"] { width: 92mm; border: .5pt solid #777; }
p.caption { font-size: 9.3pt; text-align: center; margin: 3pt 0 4pt; line-height: 1.08; }
p.caption:has(+ table) { break-after: avoid; }
p:has(> img) { text-align: center; margin: 2pt 0 0; break-after: avoid; }
p.equation { text-align: center; font-size: 10pt; margin: 3pt 0 5pt; }
img { max-width: 100%; }
.pair { display: flex; justify-content: center; align-items: center; gap: 4mm; break-after: avoid; }
.pair img { height: 50mm; }
table { border-collapse: collapse; width: 100%; margin: 0 0 4pt; font-size: 9pt; line-height: 1.04; break-inside: avoid;
  border-top: 1pt solid #000; border-bottom: 1pt solid #000; }
th { border-bottom: .6pt solid #000; } th, td { padding: .6pt 3.5pt; } th:first-child { text-align: left; }
.refs ol, .refs ul { margin: 0; padding-left: 18pt; font-size: 9.2pt; line-height: 1.07; } .refs li { margin: 0 0 1pt; }
"""


def render():
    text = (SRC / "report_template.md").read_text(encoding="utf-8")
    vals, tables = evidence.values()
    used = set(re.findall(r"\{\{([a-z0-9_:A-Z]+)\}\}", text))
    missing = {key for key in used if not key.startswith("table:") and key not in vals}
    missing |= {key for key in used if key.startswith("table:") and key[6:] not in tables}
    if missing:
        raise SystemExit(f"No evidence for: {sorted(missing)}")
    unused = sorted(set(vals) - used)
    text = re.sub(r"\{\{table:(\w+)\}\}", lambda m: tables[m[1]], text)
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(vals[m[1]]), text)
    text = re.sub(r"(?<![\w-])-(?=\$?\d)", "−", text)
    return text, {key: vals[key] for key in sorted(used) if key in vals}, unused


def html(text):
    body = markdown.markdown(text.replace('<div class="', '<div markdown="1" class="'), extensions=["tables", "md_in_html"])
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><title>CasaCast final report</title><style>{CSS}</style><body>{body}</body></html>'


def pdf(page_html):
    page_file = SRC / ".report.html"
    page_file.write_text(page_html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.goto(page_file.as_uri())
        page.pdf(path=str(OUT / f"{NAME}.pdf"), prefer_css_page_size=True, print_background=True,
                 display_header_footer=True, header_template="<span></span>",
                 footer_template="<div style=\"width:100%;text-align:center;font:9px 'Times New Roman';color:#000\">"
                                 '<span class="pageNumber"></span></div>')
        browser.close()
    page_file.unlink()
    return len(PdfReader(OUT / f"{NAME}.pdf").pages)


def docx(page_html):
    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Mm(210), Mm(297)
    s.left_margin = s.right_margin = Mm(18)
    s.top_margin = s.bottom_margin = Mm(16)
    for style, size in (("Normal", 10.8), ("Title", 16), ("Heading 1", 12.5), ("Heading 2", 11), ("List Number", 9.2), ("List Bullet", 9.2)):
        st = doc.styles[style]
        st.font.name, st.font.size, st.font.color.rgb = "Times New Roman", Pt(size), RGBColor(0, 0, 0)
        fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for key in list(fonts.attrib):
            if "Theme" in key:
                del fonts.attrib[key]
        for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(key), "Times New Roman")
        st.paragraph_format.space_after, st.paragraph_format.space_before = Pt(3), Pt(5 if "Heading" in style else 0)
        st.font.bold = style not in {"Normal", "List Number", "List Bullet"}
    for border in doc.styles["Title"].element.iter(qn("w:pBdr")):
        border.getparent().remove(border)
        break

    def runs(par, node, size=None, **fmt):
        for child in node.children:
            if isinstance(child, NavigableString):
                text = re.sub(r"\s+", " ", str(child))
                if text:
                    run = par.add_run(text)
                    run.bold, run.italic = fmt.get("bold"), fmt.get("italic")
                    run.font.subscript = fmt.get("sub")
                    if size:
                        run.font.size = Pt(size)
            elif child.name == "br":
                par.add_run().add_break()
            else:
                extra = {"b": "bold", "strong": "bold", "i": "italic", "em": "italic", "sub": "sub"}.get(child.name)
                runs(par, child, size, **{**fmt, **({extra: True} if extra else {})})

    def edge(cell, **sides):
        borders = OxmlElement("w:tcBorders")
        for side in ("top", "bottom"):
            if side in sides:
                el = OxmlElement(f"w:{side}")
                for key, value in (("val", "single"), ("sz", str(sides[side])), ("color", "000000")):
                    el.set(qn(f"w:{key}"), value)
                borders.append(el)
        cell._tc.get_or_add_tcPr().append(borders)

    def walk(node):
        for el in node.children:
            if isinstance(el, NavigableString):
                continue
            if el.name == "h1":
                runs(doc.add_paragraph(style="Title"), el)
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif el.name in ("h2", "h3"):
                runs(doc.add_paragraph(style="Heading 1" if el.name == "h2" else "Heading 2"), el)
            elif el.name == "div" and "pair" in el.get("class", []):
                par = doc.add_paragraph()
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for img in el.find_all("img"):
                    par.add_run().add_picture(str(SRC / img["src"]), height=Mm(50))
                    par.add_run("  ")
            elif el.name == "div":
                walk(el)
            elif el.name == "p" and el.find("img"):
                doc.add_picture(str(SRC / el.img["src"]), width=Mm(92 if el.img["src"].endswith("app.png") else 170))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                doc.paragraphs[-1].paragraph_format.keep_with_next = True
            elif el.name == "p":
                kind = (el.get("class") or [""])[0]
                par = doc.add_paragraph()
                runs(par, el, {"caption": 9.3, "equation": 10}.get(kind))
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER if kind else WD_ALIGN_PARAGRAPH.JUSTIFY
                following = el.find_next_sibling()
                par.paragraph_format.keep_with_next = bool(kind == "caption" and following and following.name == "table")
            elif el.name in ("ol", "ul"):
                for item in el.find_all("li"):
                    runs(doc.add_paragraph(style="List Number" if el.name == "ol" else "List Bullet"), item)
            elif el.name == "table":
                rows = el.find_all("tr")
                grid = doc.add_table(len(rows), len(rows[0].find_all(["th", "td"])))
                for i, row in enumerate(rows):
                    for j, source in enumerate(row.find_all(["th", "td"])):
                        cell = grid.cell(i, j)
                        par = cell.paragraphs[0]
                        par.paragraph_format.space_after = Pt(0)
                        runs(par, source, 9, bold=source.name == "th")
                        if "right" in source.get("style", ""):
                            par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                        sides = {"top": 8, "bottom": 5} if i == 0 else {"bottom": 8} if i == len(rows) - 1 else {}
                        edge(cell, **sides)
                doc.add_paragraph().paragraph_format.space_after = Pt(0)

    walk(BeautifulSoup(page_html, "html.parser").body)
    par = s.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        run = par.add_run()
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.text = text
        run._r.append(el)
    doc.core_properties.title = "Predicting Real Estate Prices — CasaCast"
    doc.core_properties.author = "Hemant Jagnani; Surya Karthik; Aryan Malik; Aangir Doshi"
    doc.save(OUT / f"{NAME}.docx")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence.figures()
    text, used, unused = render()
    (OUT / f"{NAME}.md").write_text(text.replace("](figures/", "](../source/figures/"), encoding="utf-8")
    (SRC / "report_values.json").write_text(json.dumps(used, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    page_html = html(text)
    docx(page_html)
    pages = pdf(page_html)
    print(f"pages={pages} words={len(re.findall(r'[A-Za-z]+', text))} values={len(used)} unused={unused}")
    if pages > MAX_PAGES:
        raise SystemExit(f"Rejected: {pages} pages is more than {MAX_PAGES}")


if __name__ == "__main__":
    main()
