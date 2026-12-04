"""Self-checks for PyMuPDF metadata extractor, deterministic router, and ingest orchestrator."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pymupdf

from mapsy.ingest import ingest_document
from mapsy.metadata import decide_route, extract_metadata


def _make_slide_pdf(path: Path) -> None:
    doc = pymupdf.open()
    for i in range(4):
        page = doc.new_page(width=960, height=540)
        page.insert_text((60, 80), f"Slide {i + 1}: Core Topic", fontsize=24)
        page.insert_text((60, 140), "- First bullet point\n- Second bullet point\n- Key takeaway", fontsize=14)
    doc.save(str(path))
    doc.close()


def _make_flat_pdf(path: Path) -> None:
    doc = pymupdf.open()
    body = " ".join(["This is a continuous paragraph of flat prose without any headings or bookmarks."] * 18)
    for _ in range(3):
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), body, fontsize=11)
    doc.save(str(path))
    doc.close()


def _make_scanned_pdf(path: Path) -> None:
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page(width=612, height=792)  # zero text -> simulates image-only scan
    doc.save(str(path))
    doc.close()


def _make_book_pdf(path: Path) -> None:
    doc = pymupdf.open()
    body = " ".join(["Standard textbook chapter content explaining core concepts in detail."] * 22)
    for i in range(45):
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), f"Page {i + 1}. {body}", fontsize=11)
    doc.set_toc([[1, "Chapter 1: Foundations", 1], [1, "Chapter 2: Methods", 15], [1, "Chapter 3: Applications", 30]])
    doc.save(str(path))
    doc.close()


def run_checks() -> None:
    # 1. Synthetic routing checks across all document cases
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        slide_p = tmp_dir / "slides.pdf"
        _make_slide_pdf(slide_p)
        r_slide = decide_route(extract_metadata(slide_p))
        assert r_slide["doc_case"] == "slide_deck" and r_slide["parse_mode"] == "local", r_slide

        flat_p = tmp_dir / "flat.pdf"
        _make_flat_pdf(flat_p)
        r_flat = decide_route(extract_metadata(flat_p))
        assert r_flat["doc_case"] == "flat_doc" and r_flat["parse_mode"] == "local", r_flat

        scan_p = tmp_dir / "scanned.pdf"
        _make_scanned_pdf(scan_p)
        r_scan = decide_route(extract_metadata(scan_p))
        assert r_scan["doc_case"] == "scanned" and r_scan["parse_mode"] == "hybrid" and r_scan["needs_ocr"], r_scan

        book_p = tmp_dir / "book.pdf"
        _make_book_pdf(book_p)
        r_book = decide_route(extract_metadata(book_p))
        assert r_book["doc_case"] == "book" and r_book["parse_mode"] == "local", r_book

    # 2. Real end-to-end ingest check on data/attention.pdf
    attn = Path("data/attention.pdf")
    assert attn.exists(), "Expected data/attention.pdf"
    res = ingest_document(attn)
    meta, route, stats, timings = res["metadata"], res["route"], res["stats"], res["timings_ms"]

    assert route["parse_mode"] == "local"
    assert route["doc_case"] == "structured_doc"
    assert route["topic_strategy"] == "toc_paragraph_slicer"
    assert stats["paragraphs"] > 50 and stats["tiny_fragment_rate"] < 0.25

    print("=== data/attention.pdf Ingest Result ===")
    print(f"Metadata : pages={meta['page_count']}, size={meta['median_width']}x{meta['median_height']}, "
          f"median_words/p={meta['median_words_per_page']}, toc={meta['toc_count']} (L1={meta['toc_l1_count']}), "
          f"body_font={meta['body_font_size']}, creator={meta['creator']!r}")
    print(f"Route    : parse_mode={route['parse_mode']}, doc_case={route['doc_case']}, "
          f"strategy={route['topic_strategy']}, reasons={route['reasons']}")
    print(f"Stats    : {stats}")
    print(f"Timings  : probe={timings['probe']}ms, parse={timings['parse']}ms, total={timings['total']}ms")
    print("ALL INGEST CHECKS PASSED")


if __name__ == "__main__":
    run_checks()
