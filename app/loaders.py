"""
Load raw text out of PDF / HTML / MD files. Each loader returns plain text;
chunking happens downstream in app/chunking.py.
"""
from pathlib import Path
import markdown as md_lib
from bs4 import BeautifulSoup
from pypdf import PdfReader


def load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def load_md(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    html = md_lib.markdown(raw)
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator="\n")


LOADERS = {
    ".pdf": load_pdf,
    ".html": load_html,
    ".htm": load_html,
    ".md": load_md,
    ".markdown": load_md,
}


def load_document(path: Path) -> str:
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type: {ext} ({path})")
    return LOADERS[ext](path)
