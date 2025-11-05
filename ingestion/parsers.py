import os
from typing import Dict, List
import fitz  # PyMuPDF
from ebooklib import epub
import re
from html import unescape

def _clean_html(html_text: str) -> str:
    # Minimal HTML -> text cleanup without external deps
    text = re.sub(r"<script.*?>.*?</script>", "", html_text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return unescape(text).strip()

def parse_pdf(file_path: str) -> List[Dict]:
    """
    Parse PDF into a list of pages with metadata {text, page, source}.
    """
    doc = fitz.open(file_path)
    pages = []
    for i in range(len(doc)):
        page = doc.load_page(i)
        text = page.get_text()
        pages.append({
            "text": text,
            "metadata": {
                "page": i + 1,
                "source": os.path.abspath(file_path),
                "format": "pdf",
            },
        })
    doc.close()
    return pages

def parse_epub(file_path: str) -> List[Dict]:
    """
    Parse EPUB into a list of documents/items (chapters) with {text, chapter, source}.
    """
    book = epub.read_epub(file_path)
    docs = []
    chapter_index = 0
    for item in book.get_items():
        if item.get_type() == epub.ITEM_DOCUMENT:
            chapter_index += 1
            content = item.get_content().decode("utf-8", errors="ignore")
            text = _clean_html(content)
            if text:
                docs.append({
                    "text": text,
                    "metadata": {
                        "chapter": chapter_index,
                        "href": item.get_name(),
                        "source": os.path.abspath(file_path),
                        "format": "epub",
                    },
                })
    return docs

def parse_book(file_path: str) -> List[Dict]:
    """
    Dispatch parsing based on file extension.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return parse_pdf(file_path)
    elif ext == ".epub":
        return parse_epub(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Only PDF and EPUB are supported.")