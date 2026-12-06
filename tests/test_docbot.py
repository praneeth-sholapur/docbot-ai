"""Small tests for DocBot's text chunking and file-type routing.

`server.py` imports several heavy third-party clients at module level, so the
test stubs those modules out before importing it. The tests exercise only the
pure routing/chunking behaviour, never the network clients.
"""

import sys

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# --- Stub the heavy third-party modules before importing server. ---
for _name in [
    "flask",
    "flask_cors",
    "PyPDF2",
    "google",
    "google.genai",
    "google.cloud",
    "google.cloud.vision",
    "pdf2image",
    "docx",
    "dotenv",
    "anthropic",
    "pinecone",
]:
    sys.modules.setdefault(_name, MagicMock())

class _FakeFlask:
    """Minimal stand-in so server.py's @app.route decorators import cleanly."""

    def __init__(self, *args, **kwargs):
        pass

    def route(self, *args, **kwargs):
        def deco(func):
            return func

        return deco


sys.modules["flask"].Flask = _FakeFlask
sys.modules["flask"].request = MagicMock()
sys.modules["flask"].jsonify = lambda *a, **k: None
sys.modules["flask"].send_from_directory = lambda *a, **k: None
sys.modules["flask_cors"].CORS = lambda *a, **k: None
sys.modules["dotenv"].load_dotenv = lambda *a, **k: None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import server  # noqa: E402


# --- chunk_text ---


def test_chunk_text_short_text_is_one_chunk():
    chunks = server.chunk_text("hello world")
    assert chunks == [{"text": "hello world", "chunk_index": 0}]


def test_chunk_text_uses_1000_char_chunks_with_200_overlap():
    text = "x" * 2500
    chunks = server.chunk_text(text)
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2, 3]
    assert [len(c["text"]) for c in chunks] == [1000, 1000, 900, 100]
    assert chunks[1]["text"] == text[800:1800]


def test_chunk_text_empty_and_whitespace_only():
    assert server.chunk_text("") == []
    assert server.chunk_text("   \n  ") == []


# --- extract_text routing ---


def test_extract_text_routes_txt():
    text, pages = server.extract_text("notes.TXT", b"hello docbot")
    assert text == "hello docbot"
    assert pages == 1


def test_extract_text_routes_docx(monkeypatch):
    class FakeDoc:
        paragraphs = [
            SimpleNamespace(text="first paragraph"),
            SimpleNamespace(text=""),
            SimpleNamespace(text="second paragraph"),
        ]

    monkeypatch.setattr(server, "Document", lambda *a, **k: FakeDoc())
    text, pages = server.extract_text("report.docx", b"fake docx bytes")
    assert text == "first paragraph\nsecond paragraph"
    assert pages == 1


def test_extract_text_routes_images_via_ocr(monkeypatch):
    class FakeResponse:
        text_annotations = [SimpleNamespace(description="scanned words")]

    monkeypatch.setattr(
        server, "vision_client", SimpleNamespace(text_detection=lambda image: FakeResponse())
    )
    for name in ("scan.jpg", "photo.jpeg", "shot.png"):
        text, pages = server.extract_text(name, b"fake image bytes")
        assert text == "scanned words"
        assert pages == 1


def test_extract_text_routes_pdf_with_text_layer(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, *a, **k):
            self.pages = [FakePage("a" * 120)]

    monkeypatch.setattr(server, "PyPDF2", SimpleNamespace(PdfReader=FakeReader))
    text, pages = server.extract_text("doc.pdf", b"fake pdf bytes")
    assert "a" * 120 in text
    assert pages == 1


def test_extract_text_pdf_falls_back_to_ocr_when_text_is_short(monkeypatch):
    class FakePage:
        def extract_text(self):
            return "tiny"

    class FakeReader:
        def __init__(self, *a, **k):
            self.pages = [FakePage()]

    class FakeImage:
        def save(self, buf, format=None):
            buf.write(b"fake png")

    class FakeResponse:
        text_annotations = [SimpleNamespace(description="ocr words")]

    monkeypatch.setattr(server, "PyPDF2", SimpleNamespace(PdfReader=FakeReader))
    monkeypatch.setattr(server, "convert_from_bytes", lambda *a, **k: [FakeImage()])
    monkeypatch.setattr(
        server, "vision_client", SimpleNamespace(text_detection=lambda image: FakeResponse())
    )
    text, pages = server.extract_text("scanned.pdf", b"fake pdf bytes")
    assert text == "\n[Page 1]\nocr words"
    assert pages == 1


def test_extract_text_unknown_extension_returns_empty():
    assert server.extract_text("archive.zip", b"fake bytes") == ("", 0)
