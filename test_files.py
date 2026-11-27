import io

import pytest

from resume_shortlister.files import extract_text

TEXT = "Jane Doe\njane@example.com\nSKILLS\nPython, SQL"


def test_txt_from_path_and_bytes(tmp_path):
    path = tmp_path / "cv.txt"
    path.write_text(TEXT)
    assert extract_text(path) == TEXT
    assert extract_text(TEXT.encode(), filename="cv.txt") == TEXT


def test_docx(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    for line in TEXT.splitlines():
        document.add_paragraph(line)
    path = tmp_path / "cv.docx"
    document.save(path)
    extracted = extract_text(path)
    assert "jane@example.com" in extracted and "Python, SQL" in extracted


def test_pdf(tmp_path):
    pytest.importorskip("pypdf")
    canvas = pytest.importorskip("reportlab.pdfgen.canvas")
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    y = 800
    for line in TEXT.splitlines():
        pdf.drawString(72, y, line)
        y -= 20
    pdf.save()
    extracted = extract_text(buffer.getvalue(), filename="cv.pdf")
    assert "jane@example.com" in extracted and "Python" in extracted


def test_legacy_doc_is_rejected():
    with pytest.raises(ValueError):
        extract_text(b"binary", filename="old.doc")
