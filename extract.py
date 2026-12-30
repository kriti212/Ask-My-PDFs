"""PDF -> ordered list of headings, paragraphs and table rows, using PyMuPDF.

Handles three things plain text extraction gets wrong in this brochure:
  * struck-through text (superseded dates) is removed
  * tables keep the link between each value and its column heading
  * text drawn as vector shapes (exam city lists) is read with OCR
"""
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pymupdf

BULLET = re.compile(r"^[•▪●○\-–]\s*$|^[•▪●○]\s*")
CAPTION = re.compile(r"^Table\s*\d+[a-z]?\s*[:.]")
LABEL = re.compile(r"^[A-Z][A-Za-z ]{2,25}:")
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
DATE_OR_MONEY = re.compile(rf"₹\s*\d|\b({MONTHS})[a-z]*\.?\s+\d|\d(st|nd|rd|th)?\s+({MONTHS})")


@dataclass
class Line:
    text: str
    bbox: pymupdf.Rect
    size: float = 11.0
    bold: bool = False


@dataclass
class Element:
    kind: str            # "heading", "text" or "table"
    page: int            # 1-based PDF page
    text: str = ""
    level: int = 0       # headings only
    rows: list = field(default_factory=list)  # tables only: one sentence per row


# --------------------------------------------------------------------------
# Page clean-up
# --------------------------------------------------------------------------
def remove_struck_text(page) -> None:
    """Delete words that have a thin line drawn through their middle."""
    lines = [d["rect"] for d in page.get_drawings()
             if d["rect"].height < 1.5 and d["rect"].width > 8]
    struck = []
    for word in page.get_text("words"):
        r = pymupdf.Rect(word[:4])
        for line in lines:
            y = (line.y0 + line.y1) / 2
            overlap = min(r.x1, line.x1) - max(r.x0, line.x0)
            if r.y0 + .35 * r.height < y < r.y0 + .75 * r.height and overlap > .6 * r.width:
                struck.append(r)
                break
    for r in struck:
        # A thin strip is enough to remove the word without touching its neighbours.
        page.add_redact_annot(pymupdf.Rect(
            r.x0 + .5, r.y0 + .4 * r.height, r.x1 - .5, r.y0 + .6 * r.height))
    if struck:
        page.apply_redactions(images=0, graphics=0, text=0)


_ocr_engine = None


def ocr_outlined_text(page) -> list[Line]:
    """Read text that the PDF stores as filled curves instead of characters."""
    shapes = [d["rect"] for d in page.get_drawings()
              if d["type"] == "f" and d["rect"].height < 40
              and sum(item[0] == "c" for item in d["items"]) > 12]
    if sum(r.width for r in shapes) < 60:
        return []
    region = pymupdf.Rect(shapes[0])
    for r in shapes:
        region |= r
    region = (region + (-8, -8, 8, 8)) & page.rect

    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr import RapidOCR
        _ocr_engine = RapidOCR(params={"Global.log_level": "error"})
    dpi = 200
    pix = page.get_pixmap(dpi=dpi, clip=region, alpha=False)
    image = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, ::-1]
    result = _ocr_engine(image)
    if result.txts is None:
        return []

    real_words = [pymupdf.Rect(w[:4]) for w in page.get_text("words")]
    scale, found = 72 / dpi, []
    for box, text in zip(result.boxes, result.txts):
        xs, ys = box[:, 0] * scale + region.x0, box[:, 1] * scale + region.y0
        rect = pymupdf.Rect(xs.min(), ys.min(), xs.max(), ys.max())
        covered = sum((rect & w).get_area() for w in real_words if rect.intersects(w))
        if covered < .3 * rect.get_area():   # skip text we already have
            found.append(Line(text.strip(), rect))
    return found


def read_lines(page) -> list[Line]:
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for raw in block.get("lines", []):
            spans = [s for s in raw["spans"] if s["text"].strip()]
            if spans:
                text = " ".join("".join(s["text"] for s in raw["spans"]).split())
                lines.append(Line(
                    text, pymupdf.Rect(raw["bbox"]), max(s["size"] for s in spans),
                    all(s["flags"] & 16 or "Bold" in s["font"] for s in spans)))
    return lines


def join_same_row(lines: list[Line]) -> list[Line]:
    """Merge fragments that sit on the same visual line, left to right."""
    merged = []
    for line in sorted(lines, key=lambda l: (l.bbox.y0 + l.bbox.y1)):
        if merged:
            last = merged[-1]
            shared = min(last.bbox.y1, line.bbox.y1) - max(last.bbox.y0, line.bbox.y0)
            if shared > .6 * min(last.bbox.height, line.bbox.height):
                first, second = sorted((last, line), key=lambda l: l.bbox.x0)
                merged[-1] = Line(f"{first.text} {second.text}", last.bbox | line.bbox,
                                  max(last.size, line.size), last.bold and line.bold)
                continue
        merged.append(line)
    return merged


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------
def tidy(cell: str | None) -> str:
    """Join a cell's wrapped lines, separating items that are really a list."""
    out = ""
    for part in (cell or "").split("\n"):
        part = part.strip()
        if not part:
            continue
        starts_item = LABEL.match(part) or BULLET.match(part) or re.match(rf"({MONTHS})[a-z]*\s+\d", part)
        if out and starts_item and not re.search(r"(\bto|[,;:(/-])$", out):
            out += ";"
        out += (" " if out else "") + part
    return out


def find_tables(page, ocr_lines: list[Line]) -> list[dict]:
    # Only thin shapes are real borders. Background shading creates phantom cells.
    borders = [d for d in page.get_drawings()
               if d["type"] == "s" or min(d["rect"].height, d["rect"].width) < 1.5]
    if not borders:
        return []
    lines, tables = read_lines(page), []
    for table in page.find_tables(paths=borders).tables:
        rows = table.extract()
        for r, row in enumerate(table.rows):
            for c, box in enumerate(row.cells):
                if box is None:
                    continue
                inside = [l for l in ocr_lines if (l.bbox.tl + l.bbox.br) / 2 in pymupdf.Rect(box)]
                if inside:
                    inside += [l for l in lines if (l.bbox.tl + l.bbox.br) / 2 in pymupdf.Rect(box)]
                    rows[r][c] = "\n".join(l.text for l in join_same_row(inside))
        if sum(bool(c and c.strip()) for row in rows for c in row) < 3:
            continue  # a decorative box, not a table
        top = pymupdf.Rect(table.rows[0].bbox)
        top_lines = [l for l in lines if (l.bbox.tl + l.bbox.br) / 2 in top]
        tables.append({"bbox": pymupdf.Rect(table.bbox), "rows": rows,
                       "bold_top": bool(top_lines) and all(l.bold for l in top_lines)})
    return tables


def has_header(table: dict) -> bool:
    top = table["rows"][0]
    if any(c is None for c in top[1:]) or sum(bool(c) for c in top) < 2:
        return False
    return table["bold_top"] or not any(DATE_OR_MONEY.search(c or "") for c in top)


def split_repeated(header: list, rows: list) -> list[tuple[list, list]]:
    """Split tables printed side by side: (Paper, Code, Paper, Code) -> two tables."""
    n = len(header)
    for k in range(2, n // 2 + 1):
        if n % k == 0 and all(header[g + 1:g + k] == header[1:k] for g in range(k, n, k)):
            return [(header[g:g + k], [r[g:g + k] for r in rows]) for g in range(0, n, k)]
    return [(header, rows)]


def is_labelled_list(cell: str) -> bool:
    """A long cell such as 'Assam: Guwahati, ...; Bihar: Patna, ...'."""
    return len(cell) > 200 and len(split_items(cell)) >= 3


def split_items(cell: str) -> list[str]:
    return re.split(r";\s+(?=[A-Z][A-Za-z ]{2,25}:)", cell)


def table_to_sentences(rows: list, header: list | None) -> list[str]:
    """Turn every row into a statement that makes sense without its table."""
    width = len(rows[0]) if rows else 0
    used = [c for c in range(width)
            if any((r[c] or "").strip() for r in rows + ([header] if header else []))]
    rows = [[r[c] for c in used] for r in rows]
    header = [tidy(header[c]) for c in used] if header else [""] * len(used)

    sentences = []
    for head, body in split_repeated(header, rows):
        label, previous = "", None
        list_columns = {c for c in range(1, len(head)) if any(is_labelled_list(tidy(r[c])) for r in body)}
        for row in body:
            if not any(tidy(c) for c in row):
                continue
            if len(row) > 1 and all(c is None for c in row[1:]):
                label = tidy(row[0])       # full-width row: a sub-heading
                previous = None
                continue
            if row[0] is None and previous:   # cell merged with the row above
                row = [previous] + list(row[1:])
            previous = row[0]
            if list_columns and row[0]:
                # One statement per item, each repeating the name of its row.
                name = row[0].strip().split("\n")[0]
                for c in sorted(list_columns):
                    for item in filter(None, split_items(tidy(row[c]))):
                        sentences.append(f"{head[0] or 'Row'}: {name} | {head[c]}: {item}")
                row = [None if c in list_columns else v for c, v in enumerate(row)]
            cells = [(h, tidy(c)) for h, c in zip(head, row) if tidy(c)]
            if any(head):
                text = " | ".join(f"{h}: {c}" if h else c for h, c in cells)
            else:
                text = ": ".join(c for _, c in cells)
            sentences.append(f"{label} - {text}" if label else text)
    return sentences


# --------------------------------------------------------------------------
# Headings
# --------------------------------------------------------------------------
def heading_level(line: Line, in_syllabus: bool) -> int:
    """0 means the line is not a heading."""
    text = line.text
    if not line.bold or line.size < 10.9 or len(text) > 110:
        return 0
    if in_syllabus:
        if re.match(r"^[A-Z]{2}\s+[A-Z]", text):
            return 2                                   # "CS Computer Science ..."
        if re.match(r"^([A-Z]{2}\d\b|Part\s*-?\s*[A-Z])", text):
            return 3                                   # "XE1: Fluid Mechanics", "Part A: ..."
        return 0                                       # "Section 1: ..." stays in the text
    numbered = re.match(r"^(\d+(?:\.\d+)*)\.?\s*[A-Z]", text)
    if numbered and line.size >= 11.9:
        return numbered.group(1).count(".") + 1
    if line.size >= 12.9:
        return 1
    if text[0].isupper() and text[-1] not in ".,;:" and len(text) < 75:
        return 4
    return 0


# --------------------------------------------------------------------------
# Whole document
# --------------------------------------------------------------------------
def extract(pdf_bytes: bytes, progress=lambda done, total: None) -> list[Element]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    # Lines repeated on many pages are headers and footers.
    def pattern(text):
        return re.sub(r"\d+", "#", text)
    seen = Counter()
    for page in doc:
        seen.update({pattern(l.text) for l in read_lines(page)})
    repeated = {t for t, n in seen.items() if len(doc) > 5 and n > .4 * len(doc)}

    elements, in_syllabus, open_table = [], False, None
    for number, page in enumerate(doc, start=1):
        progress(number, len(doc))
        remove_struck_text(page)
        ocr_lines = ocr_outlined_text(page)
        lines = [l for l in read_lines(page) if pattern(l.text) not in repeated]
        if sum("....." in l.text for l in lines) > 10:
            continue  # table of contents

        # Boxes in the syllabus are page decoration around ordinary text.
        tables = [] if in_syllabus else find_tables(page, ocr_lines)
        outside = [l for l in lines + ocr_lines
                   if not any((l.bbox.tl + l.bbox.br) / 2 in t["bbox"] for t in tables)]
        flow = [(l.bbox.y0, l) for l in join_same_row(outside)] + \
               [(t["bbox"].y0, t) for t in tables]
        flow.sort(key=lambda item: item[0])

        caption, last = "", None
        for _, item in flow:
            if isinstance(item, dict):
                rows, header = item["rows"], None
                continues = (open_table and open_table["page"] == number - 1
                             and item["bbox"].y0 < 100 and open_table["y1"] > 650
                             and open_table["width"] == len(rows[0]))
                if continues:
                    header, caption = open_table["header"], open_table["caption"]
                elif has_header(item):
                    header, rows = rows[0], rows[1:]
                sentences = table_to_sentences(rows, header)
                if sentences:
                    elements.append(Element("table", number, caption, rows=sentences))
                open_table = {"page": number, "y1": item["bbox"].y1, "width": len(item["rows"][0]),
                              "header": header, "caption": caption}
                last = None
                continue

            level = heading_level(item, in_syllabus)
            if level:
                joins = (last and elements and elements[-1].kind == "heading"
                         and elements[-1].level == level and level < 4
                         and item.bbox.y0 - last.bbox.y1 < 8 and not re.match(r"\d", item.text))
                if joins:   # a heading wrapped over two lines
                    elements[-1].text += " " + item.text
                else:
                    elements.append(Element("heading", number, item.text, level))
                in_syllabus = in_syllabus or item.text.lower().startswith("syllabus content")
                last = item
                continue

            if CAPTION.match(item.text):
                caption = item.text
            new_paragraph = (
                last is None or not elements or elements[-1].kind != "text"
                or BULLET.match(item.text) or CAPTION.match(item.text)
                or item.text.startswith(("Section ", "Core Topics", "Special Topics"))
                or item.bbox.y0 - last.bbox.y1 > .6 * item.bbox.height)
            text = BULLET.sub("- ", item.text)
            if new_paragraph:
                elements.append(Element("text", number, text))
            else:
                elements[-1].text += " " + text
            last = item
    return elements
