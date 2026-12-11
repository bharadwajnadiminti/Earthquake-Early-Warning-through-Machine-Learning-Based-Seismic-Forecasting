"""Fill the VIT MSc DS report template with the chapter text in this folder.

The template (docs/MSc_DS_Project_Report_Format.docx) is opened as-is and only
its text is changed: placeholders are filled, and the sample content of each
chapter is replaced by paragraphs that copy the template's own formatting
(Heading 3 sections, 14 pt justified Body Text, centred captions with Word
SEQ fields). Nothing about page layout, styles or front matter is generated.

Chapter text files use a light markup:
    ## 1.1<TAB>Title          section heading
    ### 1.1.1<TAB>Title       sub-section heading
    (i)<TAB>text              list item (hanging indent)
    [FIGURE path | caption]   figure, caption below
    [TABLE caption] ... [/TABLE]   table, caption above, rows split on " | "
    anything else             body paragraph (blank line separates paragraphs)

Run:  py -3.14 docs/report/build_report.py
"""

import html
import re
import shutil
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "docs" / "MSc_DS_Project_Report_Format.docx"
OUT = ROOT / "docs" / "report" / "Project_Report_draft.docx"
HERE = Path(__file__).resolve().parent

DETAILS = {
    "title": "An Automatic Earthquake Forecasting System Using Machine Learning Approach",
    "name": "Bharadwaj Nadiminti",
    "reg_no": "24EMDT7067",
}

# (placeholder as it appears in document.xml, replacement)
PLACEHOLDERS = [
    ("&lt;&lt;Title of the Project&gt;&gt;", DETAILS["title"]),
    ("&lt;&lt;Name of the Learner&gt;&gt;", DETAILS["name"]),
    ("&lt;&lt;Learner Reg. No&gt;&gt;", DETAILS["reg_no"]),
    ("&lt;&lt;Learner Reg. No&gt;", DETAILS["reg_no"]),
    ("&lt;&lt;Learner Name&gt;&gt;", DETAILS["name"]),
    ("&lt;&lt;LEARNER NAME&gt;&gt;", DETAILS["name"].upper()),
    ("&lt;&lt;Project Title&gt;&gt;", DETAILS["title"]),
    ("degree of Master of Business Administration", "degree of Master of Data Science"),
    ("pursuing my online MBA Program.", "pursuing the Online M.Sc. Data Science programme."),
]

TEXT_WIDTH_EMU = int(6.0 * 914400)   # text block is ~6.4 in between the template's indents


def esc(s):
    return html.escape(s, quote=False)


def run(text, size=28, bold=False, color=None):
    rpr = "<w:b/>" if bold else ""
    rpr += f'<w:color w:val="{color}"/>' if color else ""
    rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/><w:lang w:val="en-IN"/>'
    parts = text.split("\t")
    body = '<w:tab/>'.join(f'<w:t xml:space="preserve">{esc(p)}</w:t>' for p in parts)
    return f"<w:r><w:rPr>{rpr}</w:rPr>{body}</w:r>"


def body_para(text):
    return ('<w:p><w:pPr><w:pStyle w:val="BodyText"/>'
            '<w:spacing w:before="22" w:after="160" w:line="288" w:lineRule="auto"/>'
            '<w:ind w:left="760" w:right="981"/><w:jc w:val="both"/>'
            '<w:rPr><w:sz w:val="28"/><w:szCs w:val="28"/><w:lang w:val="en-IN"/></w:rPr></w:pPr>'
            f"{run(text)}</w:p>")


def list_para(text):
    return ('<w:p><w:pPr><w:pStyle w:val="BodyText"/>'
            '<w:tabs><w:tab w:val="left" w:pos="1240"/></w:tabs>'
            '<w:spacing w:before="22" w:after="100" w:line="288" w:lineRule="auto"/>'
            '<w:ind w:left="1240" w:right="981" w:hanging="480"/><w:jc w:val="both"/>'
            '<w:rPr><w:sz w:val="28"/><w:szCs w:val="28"/><w:lang w:val="en-IN"/></w:rPr></w:pPr>'
            f"{run(text)}</w:p>")


def heading_para(text, level):
    # Section and sub-section headings are 16 pt (Heading 3 is 16 pt bold).
    tab = 761 if level == 2 else 1000
    return ('<w:p><w:pPr><w:pStyle w:val="Heading3"/><w:keepNext/>'
            f'<w:tabs><w:tab w:val="left" w:pos="{tab}"/></w:tabs>'
            '<w:spacing w:before="248" w:after="120"/>'
            f'<w:ind w:left="{tab}" w:hanging="{tab - 279}"/><w:jc w:val="left"/>'
            '<w:rPr><w:lang w:val="en-IN"/></w:rPr></w:pPr>'
            f'{run(text, size=32, bold=True, color="0E4660")}</w:p>')


def caption_para(kind, text, keep_next=False):
    keep = "<w:keepNext/>" if keep_next else ""
    rpr = '<w:sz w:val="28"/><w:szCs w:val="28"/>'
    return ('<w:p><w:pPr><w:pStyle w:val="Caption"/>' + keep +
            '<w:spacing w:before="60" w:after="240"/><w:ind w:left="760" w:right="981"/><w:jc w:val="center"/>'
            f'<w:rPr>{rpr}</w:rPr></w:pPr>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{kind} </w:t></w:r>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:instrText xml:space="preserve"> SEQ {kind} \\* ARABIC </w:instrText></w:r>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr><w:noProof/>{rpr}</w:rPr><w:t>{{n}}</w:t></w:r>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">: {esc(text)}</w:t></w:r></w:p>')


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def figure_para(rid, pic_id, path):
    w, h = png_size(path)
    cx = TEXT_WIDTH_EMU
    cy = int(cx * h / w)
    name = esc(Path(path).name)
    return ('<w:p><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="0"/>'
            '<w:ind w:left="760" w:right="981"/><w:jc w:val="center"/></w:pPr>'
            '<w:r><w:rPr><w:noProof/></w:rPr><w:drawing>'
            '<wp:inline distT="0" distB="0" distL="0" distR="0" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{pic_id}" name="Picture {pic_id}"/>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{pic_id}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            '<pic:blipFill><a:blip r:embed="' + rid + '" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
            '<a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def table_xml(rows):
    ncol = len(rows[0])
    widths = [3700, 5300] if ncol == 2 else [9000 // ncol] * ncol
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    out = ['<w:tbl><w:tblPr><w:tblStyle w:val="TableGrid"/><w:tblW w:w="0" w:type="auto"/>'
           '<w:jc w:val="center"/><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" '
           'w:firstColumn="1" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr>'
           f"<w:tblGrid>{grid}</w:tblGrid>"]
    for i, row in enumerate(rows):
        hdr = '<w:trPr><w:tblHeader/><w:jc w:val="center"/></w:trPr>' if i == 0 else '<w:trPr><w:jc w:val="center"/></w:trPr>'
        cells = []
        for w, cell in zip(widths, row):
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>'
                         '<w:p><w:pPr><w:pStyle w:val="BodyText"/><w:spacing w:before="40" w:after="40"/>'
                         '<w:ind w:left="80" w:right="80"/></w:pPr>'
                         f"{run(cell, size=24, bold=(i == 0))}</w:p></w:tc>")
        out.append(f"<w:tr>{hdr}{''.join(cells)}</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


class Builder:
    def __init__(self, unpacked):
        self.dir = unpacked
        self.fig_no = 0
        self.tab_no = 0
        self.rels = []          # (rid, target)
        self.pic_id = 900

    def render(self, text):
        out = []
        lines = text.splitlines()
        para = []

        def flush():
            if para:
                out.append(body_para(" ".join(para)))
                para.clear()

        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            if not line:
                flush()
            elif line.startswith("### "):
                flush(); out.append(heading_para(line[4:], 3))
            elif line.startswith("## "):
                flush(); out.append(heading_para(line[3:], 2))
            elif re.match(r"\((?:[ivx]+|[a-z])\)\t", line):
                flush(); out.append(list_para(line))
            elif line.startswith("[FIGURE "):
                flush()
                path, cap = [s.strip() for s in line[8:-1].split("|", 1)]
                out.append(self.figure(ROOT / path, cap))
            elif line.startswith("[TABLE "):
                flush()
                cap = line[7:-1].strip()
                rows = []
                i += 1
                while lines[i].strip() != "[/TABLE]":
                    rows.append([c.strip() for c in lines[i].split(" | ")])
                    i += 1
                self.tab_no += 1
                out.append(caption_para("Table", cap, keep_next=True).replace("{n}", str(self.tab_no)))
                out.append(table_xml(rows))
                out.append(body_para(""))
            else:
                para.append(line)
            i += 1
        flush()
        return "".join(out)

    def figure(self, path, caption):
        self.fig_no += 1
        self.pic_id += 1
        rid = f"rIdRpt{self.pic_id}"
        target = f"media/report_{self.pic_id}{path.suffix}"
        shutil.copy(path, self.dir / "word" / target)
        self.rels.append((rid, target))
        return (figure_para(rid, self.pic_id, path)
                + caption_para("Figure", caption).replace("{n}", str(self.fig_no)))


def para_text(p):
    return html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", p)))


def replace_chapter_body(xml, start_marker, end_marker, new_xml):
    """Swap everything between the paragraph containing start_marker and the
    section-break paragraph that precedes end_marker."""
    paras = [(m.start(), m.end()) for m in re.finditer(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>", xml, flags=re.S)]
    start = next(s for s, e in paras if start_marker in para_text(xml[s:e]))
    end_heading = next(s for s, e in paras if s > start and end_marker in para_text(xml[s:e]))
    sect = max(s for s, e in paras if s < end_heading and "<w:sectPr" in xml[s:e])
    return xml[:start] + new_xml + xml[sect:]


def main():
    work = OUT.parent / "_build"
    shutil.rmtree(work, ignore_errors=True)
    with zipfile.ZipFile(TEMPLATE) as z:
        z.extractall(work)

    doc_path = work / "word" / "document.xml"
    xml = doc_path.read_text(encoding="utf8")

    for old, new in PLACEHOLDERS:
        xml = xml.replace(old, esc(new))
    # Certificate line has the title placeholder missing its opening "<<".
    xml = xml.replace("Project Title&gt;&gt;”", esc(DETAILS["title"]) + "”")

    b = Builder(work)
    ch1 = b.render((HERE / "ch1_introduction.txt").read_text(encoding="utf8"))
    xml = replace_chapter_body(xml, "<<Section  1.1>>", "CHAPTER – 2", ch1)
    doc_path.write_text(xml, encoding="utf8")

    rels_path = work / "word" / "_rels" / "document.xml.rels"
    rels = rels_path.read_text(encoding="utf8")
    extra = "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                    f'relationships/image" Target="{t}"/>' for rid, t in b.rels)
    rels_path.write_text(rels.replace("</Relationships>", extra + "</Relationships>"), encoding="utf8")

    OUT.unlink(missing_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    print(f"wrote {OUT}  ({b.fig_no} figures, {b.tab_no} tables)")


if __name__ == "__main__":
    main()
