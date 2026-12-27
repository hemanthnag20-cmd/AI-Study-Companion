from .chunking import chunk_page


def apply_ocr(texts, render, ocr, max_pages, min_chars=20):
    """Pages with (almost) no text are scanned images: render them and read them with OCR.
    texts: list of page texts. render(i)->png bytes. ocr(png)->text. Returns (texts, pages_ocred)."""
    out, used = list(texts), 0
    for i, t in enumerate(texts):
        if len(t.strip()) < min_chars and ocr is not None and used < max_pages:
            try:
                out[i] = ocr(render(i))
                used += 1
            except Exception as e:
                print(f"[ocr] page {i + 1} failed: {str(e)[:100]}")
    return out, used


def extract_pages(path, ocr=None, max_ocr_pages=40):
    """Returns ([(page_number, text), ...], number_of_pages_read_with_ocr)."""
    import pymupdf  # imported here so the rest of the app can be tested without it
    doc = pymupdf.open(path)
    texts = [page.get_text() for page in doc]
    texts, used = apply_ocr(texts, lambda i: doc[i].get_pixmap(dpi=150).tobytes("png"), ocr, max_ocr_pages)
    return [(i, t) for i, t in enumerate(texts, start=1)], used


def build_chunks(pages):
    """pages: list of (page_number, text) -> list of (page_number, chunk_text)"""
    out = []
    for page_no, text in pages:
        for c in chunk_page(text):
            out.append((page_no, c))
    return out
