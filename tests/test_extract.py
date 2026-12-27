import io

import pytest
from docx import Document
from reportlab.pdfgen import canvas

from qbank.extract import ExtractionError, check_length, clean_text, extract_text


def make_pdf(pages, password=None):
    out = io.BytesIO()
    c = canvas.Canvas(out, encrypt=password)
    for lines in pages:
        for i, line in enumerate(lines):
            c.drawString(72, 780 - 16 * i, line)
        c.showPage()
    c.save()
    return out.getvalue()


def test_pdf_drops_headers_and_page_numbers():
    pages = [["Biology 101", f"Fact {w} is here.", str(i)] for i, w in enumerate(["one", "two", "three"], 1)]
    text = extract_text("a.PDF", make_pdf(pages))
    assert "Fact two is here." in text
    assert "Biology 101" not in text and "3" not in text


def test_docx_reads_paragraphs_and_tables_in_order():
    d = Document()
    d.add_paragraph("Before.")
    t = d.add_table(1, 2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Term", "Meaning"
    d.add_paragraph("After.")
    out = io.BytesIO()
    d.save(out)
    assert extract_text("a.docx", out.getvalue()) == "Before.\n\nTerm | Meaning\n\nAfter."


@pytest.mark.parametrize("data", ["Café – ok".encode("utf-8"), "Café – ok".encode("cp1252"),
                                  "Café – ok".encode("utf-16")])
def test_txt_encodings(data):
    assert extract_text("a.txt", data) == "Café – ok"


@pytest.mark.parametrize("name,data,message", [
    ("a.txt", b"", "empty"),
    ("a.txt", b"  \n ", "No text"),
    ("a.txt", b"\x00\x01\x02", "plain text"),
    ("a.pptx", b"x", "Unsupported"),
    ("a.doc", b"x", "docx"),
    ("noextension", b"x", "Unsupported"),
    ("a.pdf", b"not a pdf", "could not be read"),
    ("a.docx", b"not a docx", "could not be read"),
    ("scan.pdf", make_pdf([[]]), "scan"),
    ("locked.pdf", make_pdf([["Secret"]], "pw"), "password"),
])
def test_bad_files_give_a_readable_error(name, data, message):
    with pytest.raises(ExtractionError, match=message):
        extract_text(name, data)


def test_clean_text_rejoins_wrapped_lines():
    assert clean_text("photosyn-\nthesis  is\na process.\n\n\n\nNext") == "photosynthesis is a process.\n\nNext"


@pytest.mark.parametrize("text", ["", "too short"])
def test_short_text_is_rejected(text):
    with pytest.raises(ExtractionError):
        check_length(text)
