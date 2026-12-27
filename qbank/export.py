"""Export a question bank as CSV, JSON, DOCX or PDF."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from .models import Question

FONTS = Path(__file__).with_name("fonts")

COLUMNS = [
    "no", "type", "difficulty", "bloom_level", "question", "option_a", "option_b", "option_c",
    "option_d", "correct_option", "answer", "explanation", "source_line", "source_check",
    "checked_by",
]


def to_json(questions: list[Question]) -> bytes:
    rows = [
        {
            "no": i,
            "type": q.qtype,
            "difficulty": q.difficulty,
            "bloom_level": q.bloom,
            "question": q.question,
            "options": [{"text": o, "correct": o == q.answer} for o in q.options],
            "answer": q.answer,
            "explanation": q.explanation,
            "source_line": q.source_quote,
            "source_check": q.support,
            "checked_by": q.checked_by,
        }
        for i, q in enumerate(questions, 1)
    ]
    return json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")


def to_csv(questions: list[Question]) -> bytes:
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for i, q in enumerate(questions, 1):
        options = (q.options + [""] * 4)[:4]
        row = [i, q.qtype, q.difficulty, q.bloom, q.question, *options, q.correct_letter,
               q.answer, q.explanation, q.source_quote, q.support, q.checked_by]
        writer.writerow([_safe_cell(c) for c in row])
    return out.getvalue().encode("utf-8-sig")  # the BOM makes Excel read UTF-8 correctly


def _safe_cell(value: object) -> object:
    """Stop spreadsheets from running text such as '=HYPERLINK(...)' as a formula."""
    if isinstance(value, str) and value[:1] in "=+-@\t\r" and value:
        if not re.fullmatch(r"[+-]?\d+(\.\d+)?%?", value):
            return "'" + value
    return value


def to_docx(questions: list[Question], title: str = "Question Bank") -> bytes:
    """Questions first, then the answer key on a new page, so it can be used as a paper."""
    from docx import Document

    doc = Document()
    doc.add_heading(_xml_safe(title), level=0)
    for i, q in enumerate(questions, 1):
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = bool(q.options)
        p.add_run(f"{i}. {_xml_safe(q.question)}").bold = True
        p.add_run(f"  [{q.qtype}, {q.difficulty}, {q.bloom}]").italic = True
        for letter, option in zip("ABCD", q.options):
            doc.add_paragraph(f"{letter}. {_xml_safe(option)}")

    doc.add_page_break()
    doc.add_heading("Answer key", level=1)
    for i, q in enumerate(questions, 1):
        p = doc.add_paragraph()
        p.add_run(f"{i}. ").bold = True
        p.add_run(f"{q.correct_letter}. " if q.options else "").bold = True
        p.add_run(_xml_safe(q.answer))
        lines = (("Explanation", q.explanation), ("Source", q.source_quote),
                 ("Source check", f"{q.support} ({q.checked_by})"))
        for label, value in lines:
            if value:
                line = doc.add_paragraph()
                line.add_run(f"{label}: ").italic = True
                line.add_run(_xml_safe(value))
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def to_pdf(questions: list[Question], title: str = "Question Bank") -> bytes:
    """Same layout as the DOCX: questions first, then the answer key on a new page."""
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

    _load_pdf_fonts()
    text = ParagraphStyle("text", fontName="DejaVu", fontSize=10, leading=14, spaceAfter=4)
    question = ParagraphStyle("question", text, spaceBefore=8)
    heading = ParagraphStyle("heading", text, fontName="DejaVu-Bold", fontSize=16, leading=22)

    parts = [Paragraph(_pdf_text(title), heading)]
    for i, q in enumerate(questions, 1):
        tags = f"[{q.qtype}, {q.difficulty}, {q.bloom}]"
        parts.append(Paragraph(f"<b>{i}. {_pdf_text(q.question)}</b> {tags}", question))
        for letter, option in zip("ABCD", q.options):
            parts.append(Paragraph(f"{letter}. {_pdf_text(option)}", text))

    parts += [PageBreak(), Paragraph("Answer key", heading)]
    for i, q in enumerate(questions, 1):
        letter = f"{q.correct_letter}. " if q.options else ""
        parts.append(Paragraph(f"<b>{i}. {letter}</b>{_pdf_text(q.answer)}", question))
        lines = (("Explanation", q.explanation), ("Source", q.source_quote),
                 ("Source check", f"{q.support} ({q.checked_by})"))
        for label, value in lines:
            if value:
                parts.append(Paragraph(f"{label}: {_pdf_text(value)}", text))
    out = io.BytesIO()
    SimpleDocTemplate(out, title=title).build(parts)
    return out.getvalue()


def _load_pdf_fonts() -> None:
    """The fonts built into PDF lack symbols such as '≤' and 'Ω', so use DejaVu instead."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    if "DejaVu" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DejaVu", FONTS / "DejaVuSans.ttf"))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", FONTS / "DejaVuSans-Bold.ttf"))
        pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")


def _pdf_text(text: str) -> str:
    """ReportLab reads tags such as <b>, so '<' in a question must be escaped."""
    return escape(_xml_safe(text)).replace("\n", "<br/>")


def _xml_safe(text: str) -> str:
    return re.sub(r"[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]", "", text)
