"""Turn an uploaded file or pasted notes into clean plain text."""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt")
MIN_WORDS = 40


class ExtractionError(ValueError):
    """The input cannot be used. The message is written to be shown to the user."""


def extract_text(filename: str, data: bytes) -> str:
    """Read a .pdf, .docx or .txt file. Raises ExtractionError with a readable reason."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        hint = " Save it as .docx and try again." if ext == ".doc" else ""
        raise ExtractionError(
            f"Unsupported format '{ext or filename}'. Please use .pdf, .docx or .txt.{hint}"
        )
    if not data:
        raise ExtractionError(f"'{filename}' is empty.")
    reader = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_txt}[ext]
    text = clean_text(reader(data))
    if not text:
        raise ExtractionError(f"No text was found in '{filename}'.")
    return text


def check_length(text: str) -> None:
    """Reject text that is too short to write questions about."""
    words = len(text.split())
    if words == 0:
        raise ExtractionError("There is no text yet. Paste some notes or upload a file.")
    if words < MIN_WORDS:
        raise ExtractionError(
            f"The text has only {words} words. Please provide at least {MIN_WORDS} "
            "so there is something to ask about."
        )


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        locked = reader.is_encrypted and not reader.decrypt("")
        pages = [] if locked else [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:  # pypdf raises many unrelated types on damaged files
        raise ExtractionError("This PDF could not be read. It may be damaged.") from exc
    if locked:
        raise ExtractionError("This PDF is password protected. Remove the password and try again.")
    if not any(page.strip() for page in pages):
        raise ExtractionError(
            "No text was found in this PDF. It is probably a scan, which needs OCR first."
        )
    return "\n\n".join(_drop_running_lines(pages))


def _drop_running_lines(pages: list[str]) -> list[str]:
    """Remove page numbers, and headers/footers repeated on most pages."""
    split = [[line.strip() for line in page.splitlines() if line.strip()] for page in pages]

    def key(line: str) -> str:
        return re.sub(r"\d+", "#", line.lower())

    repeated: set[str] = set()
    if len(pages) >= 3:
        seen = Counter(k for lines in split for k in {key(x) for x in lines[:1] + lines[-1:]})
        repeated = {k for k, n in seen.items() if n >= 0.6 * len(pages)}

    result = []
    for lines in split:
        last = len(lines) - 1
        kept = [
            line
            for i, line in enumerate(lines)
            if not (
                i in (0, last)
                and (key(line) in repeated or re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", line, re.I))
            )
        ]
        result.append("\n".join(kept))
    return result


def _read_docx(data: bytes) -> str:
    from docx import Document
    from docx.table import Table

    try:
        document = Document(io.BytesIO(data))
        parts: list[str] = []
        for block in document.iter_inner_content():  # paragraphs and tables, in order
            if isinstance(block, Table):
                for row in block.rows:
                    cells = list(dict.fromkeys(c.text.strip() for c in row.cells if c.text.strip()))
                    if cells:
                        parts.append(" | ".join(cells))
            else:
                parts.append(block.text)
    except (zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise ExtractionError("This Word file could not be read. It may be damaged.") from exc
    except Exception as exc:  # lxml and python-docx errors share no base class
        raise ExtractionError("This Word file could not be read.") from exc
    return "\n\n".join(parts)


def _read_txt(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text
    raise ExtractionError("This does not look like a plain text file.")


def clean_text(text: str) -> str:
    """Normalise characters, rejoin wrapped lines and collapse blank space."""
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad", "").replace("\ufeff", "").replace("\u200b", "")
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cs"))
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"(?<=[a-z])-\n\s*(?=[a-z])", "", text)  # photosyn-\nthesis
    text = re.sub(r" *\n *", "\n", text)
    # A line that carries on in lower case is a wrapped sentence, not a new paragraph.
    text = re.sub(r"(?<=[\w,;])\n(?=[a-z(])", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
