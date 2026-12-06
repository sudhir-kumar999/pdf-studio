"""Unit tests for backend/services/pdf_ops.py."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import fitz
import openpyxl
from PIL import Image
import pytest

from services.pdf_ops import (
    PdfOperationError,
    PdfValidationError,
    add_annotation,
    add_bates_stamp,
    add_blank_page,
    add_embedded_file,
    add_form_field,
    add_header_footer,
    add_image_watermark,
    add_link,
    add_page_numbers,
    add_text_watermark,
    add_textbox,
    apply_nup_layout,
    compare_pdfs_text,
    count_form_fields,
    crop_pages,
    decrypt_pdf,
    delete_annotation,
    delete_image_by_xref,
    delete_link,
    detect_sensitive_pii,
    delete_pages,
    duplicate_page,
    edit_text_block,
    encrypt_pdf,
    export_pages_as_images,
    export_tables_csv,
    export_tables_xlsx,
    extract_all_images_zip,
    extract_embedded_file,
    extract_tables,
    extract_text_by_format,
    fill_form_fields,
    flatten_forms,
    get_image_preview,
    get_page_labels,
    get_pdf_metadata,
    get_text_blocks,
    get_toc_entries,
    ingest_upload,
    insert_image_on_page,
    insert_pages_from_pdf,
    inspect_pdf,
    list_annotations,
    list_embedded_files,
    list_form_fields,
    list_images,
    list_links,
    list_ocg_layers,
    markup_to_pdf,
    merge_pdfs,
    optimize_pdf,
    redact_pdf,
    reorder_pages,
    replace_image_by_xref,
    rotate_pages,
    scrub_pdf,
    search_and_replace_text,
    set_page_labels,
    set_pdf_metadata,
    set_toc_entries,
    split_pdf_by_range,
    toggle_ocg_layer,
    update_annotation,
    update_link,
    validate_pdf_bytes,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "e2e" / "fixtures"


def _make_text_pdf(texts: list[str]) -> bytes:
    doc = fitz.open()
    for t in texts:
        page = doc.new_page(width=600, height=800)
        page.insert_text((72, 100), t, fontsize=14)
    data = doc.tobytes()
    doc.close()
    return data


def _extract_texts(pdf_bytes: bytes) -> list[str]:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return [page.get_text("text").strip() for page in doc]


def test_validate_pdf_bytes_accepts_real_pdf() -> None:
    pdf = (FIXTURES_DIR / "small.pdf").read_bytes()
    validate_pdf_bytes(pdf)


def test_validate_pdf_bytes_rejects_fake_and_corrupt() -> None:
    fake = (FIXTURES_DIR / "fake.pdf").read_bytes()
    with pytest.raises(PdfValidationError) as exc_info:
        validate_pdf_bytes(fake)
    assert exc_info.value.code == "INVALID_MAGIC_BYTES"

    with pytest.raises(PdfValidationError) as corrupt_exc:
        validate_pdf_bytes(b"%PDF-1.7\nnot-a-real-xref-table")
    assert corrupt_exc.value.code == "CORRUPT_PDF"


def test_ingest_upload_size_limit_and_conversions() -> None:
    max_bytes = 15 * 1024 * 1024
    large_pdf = (FIXTURES_DIR / "large.pdf").read_bytes()
    with pytest.raises(PdfValidationError) as exc:
        ingest_upload(large_pdf, "large.pdf", max_bytes)
    assert exc.value.code == "FILE_TOO_LARGE"

    with pytest.raises(PdfValidationError) as fmt_exc:
        ingest_upload(b"hello", "notes.docx", max_bytes)
    assert fmt_exc.value.code == "UNSUPPORTED_FORMAT"

    png_bytes = (FIXTURES_DIR / "sample.png").read_bytes()
    converted_png, ext_png = ingest_upload(png_bytes, "sample.png", max_bytes)
    assert ext_png == "png"
    validate_pdf_bytes(converted_png)

    cbz_bytes = (FIXTURES_DIR / "sample.cbz").read_bytes()
    converted_cbz, ext_cbz = ingest_upload(cbz_bytes, "sample.cbz", max_bytes)
    assert ext_cbz == "cbz"
    validate_pdf_bytes(converted_cbz)


def test_inspect_pdf_detects_text_and_scanned() -> None:
    small_bytes = (FIXTURES_DIR / "small.pdf").read_bytes()
    count, pages, is_scanned = inspect_pdf(small_bytes)
    assert count == 3
    assert len(pages) == 3
    assert is_scanned is False

    scanned_bytes = (FIXTURES_DIR / "scanned.pdf").read_bytes()
    s_count, _, s_scanned = inspect_pdf(scanned_bytes)
    assert s_count == 1
    assert s_scanned is True


def test_add_blank_page_and_bounds() -> None:
    src = _make_text_pdf(["Page One", "Page Two"])
    appended = add_blank_page(src)
    assert _extract_texts(appended) == ["Page One", "Page Two", ""]

    prepended = add_blank_page(src, index=0)
    assert _extract_texts(prepended) == ["", "Page One", "Page Two"]

    with pytest.raises(PdfOperationError):
        add_blank_page(src, index=99)


def test_delete_pages() -> None:
    src = _make_text_pdf(["A", "B", "C"])
    res = delete_pages(src, [2])
    assert _extract_texts(res) == ["A", "C"]

    with pytest.raises(PdfOperationError):
        delete_pages(src, [1, 2, 3])


def test_duplicate_page() -> None:
    src = _make_text_pdf(["First", "Second"])
    res = duplicate_page(src, page=1)
    assert _extract_texts(res) == ["First", "First", "Second"]


def test_reorder_pages() -> None:
    src = _make_text_pdf(["P1", "P2", "P3"])
    res = reorder_pages(src, [3, 1, 2])
    assert _extract_texts(res) == ["P3", "P1", "P2"]

    with pytest.raises(PdfOperationError):
        reorder_pages(src, [1, 1, 2])


def test_rotate_pages() -> None:
    src = _make_text_pdf(["P1", "P2"])
    rotated = rotate_pages(src, [1], 90)
    _, pages, _ = inspect_pdf(rotated)
    assert pages[0]["rotation"] == 90
    assert pages[1]["rotation"] == 0

    rotated_back = rotate_pages(rotated, [1], -90)
    _, pages2, _ = inspect_pdf(rotated_back)
    assert pages2[0]["rotation"] == 0

    with pytest.raises(PdfOperationError):
        rotate_pages(src, [1], 45)


def test_crop_pages_unrotated_and_rotated() -> None:
    src = _make_text_pdf(["Crop me"])
    cropped = crop_pages(src, [1], {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.5})
    _, pages, _ = inspect_pdf(cropped)
    assert pages[0]["width"] == pytest.approx(300.0, abs=1.0)
    assert pages[0]["height"] == pytest.approx(400.0, abs=1.0)

    # Now rotate 90 degrees (visual becomes 800x600) and crop width=0.5, height=0.5 -> 400x300
    rot = rotate_pages(src, [1], 90)
    cropped_rot = crop_pages(rot, [1], {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5})
    _, rot_pages, _ = inspect_pdf(cropped_rot)
    assert rot_pages[0]["width"] == pytest.approx(400.0, abs=1.0)
    assert rot_pages[0]["height"] == pytest.approx(300.0, abs=1.0)


def test_merge_and_split_and_insert() -> None:
    p1 = _make_text_pdf(["A1", "A2"])
    p2 = _make_text_pdf(["B1", "B2"])

    merged = merge_pdfs([p1, p2])
    assert _extract_texts(merged) == ["A1", "A2", "B1", "B2"]

    split = split_pdf_by_range(merged, "2-3")
    assert _extract_texts(split) == ["A2", "B1"]

    inserted = insert_pages_from_pdf(p1, p2, at_page=1, source_pages=[2])
    assert _extract_texts(inserted) == ["A1", "B2", "A2"]

    with pytest.raises(PdfOperationError):
        split_pdf_by_range(p1, "1-9")


def test_search_and_replace_text() -> None:
    small_bytes = (FIXTURES_DIR / "small.pdf").read_bytes()
    updated, count = search_and_replace_text(small_bytes, "alpha", "theta")
    assert count >= 3
    extracted = extract_text_by_format(updated, "plain")
    assert "theta" in extracted
    assert "alpha" not in extracted.lower()

    with pytest.raises(PdfOperationError):
        search_and_replace_text(small_bytes, "nonexistent-xyz", "abc")


def test_text_blocks_and_edit_text_block() -> None:
    small_bytes = (FIXTURES_DIR / "small.pdf").read_bytes()
    blocks = get_text_blocks(small_bytes, page=1)
    assert len(blocks) >= 1
    first = blocks[0]
    assert first["page"] == 1
    assert 0.0 <= first["bbox"]["x"] <= 1.0

    edited = edit_text_block(
        small_bytes,
        page=1,
        box=first["bbox"],
        new_text="Edited Block Header",
        size=14,
        color="#1d4ed8",
    )
    page1_text = extract_text_by_format(edited, "plain", page=1)
    assert "Edited Block Header" in page1_text


def test_edit_text_and_search_replace_never_overlap() -> None:
    # 1. Vertical block edit pushes lower neighbor down cleanly rather than overlapping
    doc = fitz.open()
    p = doc.new_page(width=595, height=842)
    p.insert_text((72, 100), "Heading Line", fontsize=14, fontname="helv")
    p.insert_text((72, 122), "Following Paragraph Line", fontsize=12, fontname="helv")
    stacked_pdf = doc.tobytes()
    doc.close()

    blocks = get_text_blocks(stacked_pdf, page=1)
    heading_blk = next(b for b in blocks if "Heading Line" in b["text"])

    edited = edit_text_block(
        stacked_pdf,
        page=1,
        box=heading_blk["bbox"],
        new_text="Line One Expanded\nLine Two Expanded\nLine Three Expanded",
        size=14,
    )
    with fitz.open(stream=edited, filetype="pdf") as out_doc:
        page_out = out_doc[0]
        full = page_out.get_text("text")
        assert "Line One Expanded" in full
        assert "Line Three Expanded" in full
        assert "Following Paragraph Line" in full

        line_rects = []
        for b in page_out.get_text("dict").get("blocks", []):
            if b.get("type") == 0:
                for ln in b.get("lines", []):
                    txt = "".join(s.get("text", "") for s in ln.get("spans", [])).strip()
                    if txt:
                        line_rects.append((txt, fitz.Rect(ln["bbox"])))

        three_r = next(r for t, r in line_rects if "Line Three" in t)
        follow_r = next(r for t, r in line_rects if "Following Paragraph" in t)
        assert not (three_r & follow_r).get_area() > 1.0
        assert follow_r.y0 >= three_r.y1 - 1.0

    # 2. Horizontal search & replace adjusts right-hand text on the same line without overlap
    doc2 = fitz.open()
    p2 = doc2.new_page(width=595, height=842)
    p2.insert_text((72, 120), "ShortTag", fontsize=12, fontname="helv")
    p2.insert_text((145, 120), "RightColumnText", fontsize=12, fontname="helv")
    row_pdf = doc2.tobytes()
    doc2.close()

    replaced, count = search_and_replace_text(row_pdf, "ShortTag", "VeryLongExpandedTagName")
    assert count == 1
    with fitz.open(stream=replaced, filetype="pdf") as out2:
        p2_out = out2[0]
        rects = []
        for b in p2_out.get_text("dict").get("blocks", []):
            if b.get("type") == 0:
                for ln in b.get("lines", []):
                    for sp in ln.get("spans", []):
                        if sp.get("text", "").strip():
                            rects.append((sp["text"].strip(), fitz.Rect(sp["bbox"])))
        left_r = next(r for t, r in rects if "VeryLongExpandedTagName" in t)
        right_r = next(r for t, r in rects if "RightColumnText" in t)
        inter = left_r & right_r
        assert inter.is_empty or inter.get_area() < 1.0

    # 3. Table cells stay separated and editing one cell keeps neighboring columns untouched
    tbl_bytes = (FIXTURES_DIR / "table.pdf").read_bytes()
    tbl_blocks = get_text_blocks(tbl_bytes, page=1)
    item_blk = next(b for b in tbl_blocks if b["text"] == "Item")
    qty_blk = next(b for b in tbl_blocks if b["text"] == "Qty")
    assert item_blk["block_id"] != qty_blk["block_id"]

    edited_tbl = edit_text_block(
        tbl_bytes,
        page=1,
        box=item_blk["bbox"],
        new_text="Product Name",
        font="helv",
        size=item_blk["size"],
    )
    with fitz.open(stream=edited_tbl, filetype="pdf") as out3:
        tbl_spans = [
            (sp["text"].strip(), fitz.Rect(sp["bbox"]))
            for b in out3[0].get_text("dict").get("blocks", [])
            if b.get("type") == 0
            for ln in b.get("lines", [])
            for sp in ln.get("spans", [])
            if sp.get("text", "").strip()
        ]
        assert any("Product Name" in t for t, _ in tbl_spans)
        qty_r = next(r for t, r in tbl_spans if t == "Qty")
        nb_r = next(r for t, r in tbl_spans if "Notebook" in t)
        amt_r = next(r for t, r in tbl_spans if "$10.00" in t)
        assert abs(nb_r.y0 - amt_r.y0) < 2.0
        assert qty_r.x0 > 250.0

    # 3b. Two-column form: editing or search-replacing left column keeps right column pinned in place
    doc_form = fitz.open()
    pf = doc_form.new_page(width=612, height=792)
    pf.insert_text((72, 140), "Customer: ALICE SMITH", fontsize=10, fontname="helv")
    pf.insert_text((360, 140), "Invoice/Reg No.: 00190810075306", fontsize=10, fontname="helv")
    form_pdf = doc_form.tobytes()
    doc_form.close()

    form_blocks = get_text_blocks(form_pdf, page=1)
    cust_blk = next(b for b in form_blocks if "ALICE" in b["text"])
    inv_blk = next(b for b in form_blocks if "00190810075306" in b["text"])
    assert cust_blk["block_id"] != inv_blk["block_id"]

    edited_form = edit_text_block(
        form_pdf,
        page=1,
        box=cust_blk["bbox"],
        new_text="Customer: BOBBY SMITH",
        font="helv",
        size=cust_blk["size"],
    )
    with fitz.open(stream=edited_form, filetype="pdf") as out_f1:
        f_spans = [
            (sp["text"].strip(), fitz.Rect(sp["bbox"]))
            for b in out_f1[0].get_text("dict").get("blocks", [])
            if b.get("type") == 0
            for ln in b.get("lines", [])
            for sp in ln.get("spans", [])
            if sp.get("text", "").strip()
        ]
        bobby_r = next(r for t, r in f_spans if "BOBBY" in t)
        inv_r = next(r for t, r in f_spans if "00190810075306" in t)
        assert abs(bobby_r.y0 - inv_r.y0) < 3.0 and inv_r.x0 >= 358.0

    rep_form, rep_cnt = search_and_replace_text(form_pdf, "ALICE", "ELENA")
    assert rep_cnt == 1
    with fitz.open(stream=rep_form, filetype="pdf") as out_f2:
        f2_spans = [
            (sp["text"].strip(), fitz.Rect(sp["bbox"]))
            for b in out_f2[0].get_text("dict").get("blocks", [])
            if b.get("type") == 0
            for ln in b.get("lines", [])
            for sp in ln.get("spans", [])
            if sp.get("text", "").strip()
        ]
        elena_r = next(r for t, r in f2_spans if "ELENA" in t)
        inv_r2 = next(r for t, r in f2_spans if "00190810075306" in t)
        assert abs(elena_r.y0 - inv_r2.y0) < 3.0 and inv_r2.x0 >= 358.0

    # 4. Mixed English + Hindi edit wraps cleanly before a separate right-hand column
    doc4 = fitz.open()
    p4 = doc4.new_page(width=595, height=842)
    p4.insert_text((50, 100), "Left Item", fontsize=12, fontname="helv")
    p4.insert_text((320, 102), "Right Column", fontsize=12, fontname="helv")
    p4.insert_text((50, 118), "Below Item", fontsize=12, fontname="helv")
    mix_pdf = doc4.tobytes()
    doc4.close()
    edited_mix = edit_text_block(
        mix_pdf,
        page=1,
        box={"x": 50 / 595, "y": 86 / 842, "width": 80 / 595, "height": 20 / 842},
        new_text="Left नाम बहुत लंबा mixed text हिंदी और English के साथ",
        size=12,
    )
    with fitz.open(stream=edited_mix, filetype="pdf") as out4:
        mix_spans = [
            (sp["text"].strip(), fitz.Rect(sp["bbox"]))
            for b in out4[0].get_text("dict").get("blocks", [])
            if b.get("type") == 0
            for ln in b.get("lines", [])
            for sp in ln.get("spans", [])
            if sp.get("text", "").strip()
        ]
        right_col_r = next(r for t, r in mix_spans if "Right Column" in t)
        below_col_r = next(r for t, r in mix_spans if "Below Item" in t)
        for txt_s, sp_r in mix_spans:
            if txt_s in ("Right Column", "Below Item"):
                continue
            assert (sp_r & right_col_r).is_empty or (sp_r & right_col_r).get_area() < 1.0
            assert (sp_r & below_col_r).is_empty or (sp_r & below_col_r).get_area() < 1.0

    # 5. Adding words at the end of a line keeps them on that same line when horizontal margin is free
    doc5 = fitz.open()
    p5 = doc5.new_page(width=612, height=792)
    p5.insert_text((90, 140), "This Service Agreement is made between Northwind Traders Ltd.,", fontsize=10, fontname="helv")
    p5.insert_text(
        (90, 180),
        "1. Scope of Services. Provider shall deliver analytics and reporting services",
        fontsize=10,
        fontname="helv",
    )
    p5.insert_text((90, 194), "as described in Schedule A, beginning on the Effective Date.", fontsize=10, fontname="helv")
    p5.insert_text((90, 212), "2. Term. This Agreement runs for twelve (12) months.", fontsize=10, fontname="helv")
    agr_pdf = doc5.tobytes()
    doc5.close()

    agr_blocks = get_text_blocks(agr_pdf, page=1)
    scope_blk = next(b for b in agr_blocks if "Scope of Services" in b["text"])
    edited_agr = edit_text_block(
        agr_pdf,
        page=1,
        box=scope_blk["bbox"],
        new_text=(
            "1. Scope of Services. Provider shall deliver analytics and reporting services\n"
            "as described in Schedule A, beginning on the Effective Date and Time."
        ),
        font="helv",
        size=scope_blk["size"],
        color=scope_blk["color"],
    )
    with fitz.open(stream=edited_agr, filetype="pdf") as out5:
        lines5 = [
            "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
            for b in out5[0].get_text("dict").get("blocks", [])
            if b.get("type") == 0
            for ln in b.get("lines", [])
        ]
        assert any("beginning on the Effective Date and Time." in ln for ln in lines5)
        assert any("2. Term." in ln for ln in lines5)

    # 6. Moving an edited text block to a new target_box clears the original spot and renders cleanly at target
    moved_agr = edit_text_block(
        agr_pdf,
        page=1,
        box=scope_blk["bbox"],
        target_box={"x": 0.15, "y": 0.55, "width": 0.70, "height": 0.10},
        new_text="Moved Scope Clause",
        font="helv",
        size=12,
    )
    with fitz.open(stream=moved_agr, filetype="pdf") as out6:
        moved_spans = [
            (sp["text"].strip(), fitz.Rect(sp["bbox"]))
            for b in out6[0].get_text("dict").get("blocks", [])
            if b.get("type") == 0
            for ln in b.get("lines", [])
            for sp in ln.get("spans", [])
            if sp.get("text", "").strip()
        ]
        assert not any("Scope of Services" in t for t, _ in moved_spans)
        moved_r = next(r for t, r in moved_spans if "Moved Scope Clause" in t)
        assert moved_r.y0 > out6[0].rect.height * 0.50


def test_add_textbox_latin_hindi_and_mixed() -> None:
    src = _make_text_pdf(["Base page"])
    # Pure Hindi (triggers Noto Sans Devanagari fallback automatically)
    with_hindi = add_textbox(
        src,
        page=1,
        box={"x": 0.1, "y": 0.3, "width": 0.7, "height": 0.15},
        text="नमस्ते दुनिया",
        font="noto-sans",
        size=16,
        color="#111827",
        align="center",
    )
    txt = extract_text_by_format(with_hindi, "plain", page=1)
    assert "नमस्ते दुनिया" in txt

    # Mixed English + Hindi
    with_mixed = add_textbox(
        src,
        page=1,
        box={"x": 0.1, "y": 0.5, "width": 0.8, "height": 0.15},
        text="Invoice नमस्ते 2026",
        font="noto-sans",
        size=14,
        color="#dc2626",
        align="left",
    )
    mixed_txt = extract_text_by_format(with_mixed, "plain", page=1)
    assert "Invoice" in mixed_txt
    assert "नमस्ते" in mixed_txt


def test_extract_text_formats() -> None:
    small_bytes = (FIXTURES_DIR / "small.pdf").read_bytes()
    assert "Introduction" in extract_text_by_format(small_bytes, "plain", page=1)
    blocks = extract_text_by_format(small_bytes, "blocks", page=1)
    assert isinstance(blocks, list) and len(blocks) >= 1
    words = extract_text_by_format(small_bytes, "words", page=1)
    assert isinstance(words, list) and any(w["word"] == "Introduction" for w in words)
    html = extract_text_by_format(small_bytes, "html", page=1)
    assert "<div" in html or "<p" in html
    as_json = extract_text_by_format(small_bytes, "json", page=1)
    assert "pages" in as_json and len(as_json["pages"]) == 1


def test_find_tables_and_csv_xlsx_export() -> None:
    table_bytes = (FIXTURES_DIR / "table.pdf").read_bytes()
    tables = extract_tables(table_bytes)
    assert len(tables) >= 1
    assert tables[0]["rows"][0] == ["Item", "Qty", "Unit Price", "Total"]

    csv_bytes = export_tables_csv(table_bytes)
    csv_text = csv_bytes.decode("utf-8")
    assert "Notebook,2,$5.00,$10.00" in csv_text

    xlsx_bytes = export_tables_xlsx(table_bytes)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    ws = wb.active
    assert ws.cell(row=1, column=1).value == "Item"
    assert ws.cell(row=2, column=1).value == "Notebook"


def test_image_insert_replace_delete_and_extract_zip() -> None:
    src = _make_text_pdf(["Image host"])
    png_bytes = (FIXTURES_DIR / "sample.png").read_bytes()

    inserted = insert_image_on_page(
        src,
        page=1,
        image_bytes=png_bytes,
        box={"x": 0.2, "y": 0.2, "width": 0.4, "height": 0.3},
    )
    imgs = list_images(inserted, page=1)
    assert len(imgs) == 1
    xref = imgs[0]["xref"]

    preview_bytes, preview_ext = get_image_preview(inserted, xref)
    assert len(preview_bytes) > 0 and preview_ext in ("png", "jpg", "jpeg")

    # Replace image with a solid green PNG
    green = Image.new("RGB", (60, 60), "#16a34a")
    g_buf = io.BytesIO()
    green.save(g_buf, format="PNG")
    replaced = replace_image_by_xref(inserted, page=1, xref=xref, image_bytes=g_buf.getvalue())
    imgs_after = list_images(replaced, page=1)
    assert len(imgs_after) == 1
    assert imgs_after[0]["width"] == 60

    # Extract all images ZIP
    zip_bytes, count = extract_all_images_zip(replaced)
    assert count == 1
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert len(zf.namelist()) == 1

    # Delete image
    deleted = delete_image_by_xref(replaced, page=1, xref=imgs_after[0]["xref"])
    assert list_images(deleted, page=1) == []


def test_export_pages_as_images_dpi_and_grayscale() -> None:
    small_bytes = (FIXTURES_DIR / "small.pdf").read_bytes()
    # Single page PNG grayscale
    single_bytes, media, fname = export_pages_as_images(
        small_bytes, fmt="png", dpi=100, grayscale=True, pages=[1]
    )
    assert media == "image/png"
    assert fname == "page-1.png"
    with Image.open(io.BytesIO(single_bytes)) as im:
        assert im.mode == "L"

    # Multi-page JPG ZIP
    zip_bytes, media2, fname2 = export_pages_as_images(
        small_bytes, fmt="jpg", dpi=72, grayscale=False, pages=None
    )
    assert media2 == "application/zip"
    assert fname2 == "pages-jpg.zip"
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert sorted(zf.namelist()) == ["page-1.jpg", "page-2.jpg", "page-3.jpg"]


def test_all_16_annotation_types_list_edit_delete() -> None:
    doc_bytes = (FIXTURES_DIR / "small.pdf").read_bytes()
    annot_types = [
        ("highlight", {"search_text": "alpha"}),
        ("underline", {"search_text": "beta"}),
        ("squiggly", {"box": {"x": 0.1, "y": 0.3, "width": 0.3, "height": 0.04}}),
        ("strikeout", {"box": {"x": 0.1, "y": 0.36, "width": 0.3, "height": 0.04}}),
        ("sticky_note", {"content": "Check this"}),
        ("freetext", {"content": "Inline comment"}),
        ("stamp", {"stamp_name": "Approved"}),
        ("caret", {"content": "Insert here"}),
        ("line", {}),
        ("arrow", {}),
        ("rectangle", {"fill_color": "#fef08a"}),
        ("circle", {}),
        ("polygon", {}),
        ("polyline", {}),
        ("ink", {"strokes": [[[0.2, 0.5], [0.3, 0.55], [0.4, 0.5]]]}),
        ("file_attachment", {"attachment_bytes": b"hello attachment", "attachment_name": "note.txt"}),
    ]
    current = doc_bytes
    for kind, extra in annot_types:
        current = add_annotation(
            current,
            page=1,
            annot_type=kind,
            color="#2563eb",
            opacity=0.75,
            **extra,
        )

    listed = list_annotations(current, page=1)
    assert len(listed) == 16
    target_xref = listed[4]["xref"]

    edited = update_annotation(current, page=1, xref=target_xref, content="Updated note", opacity=0.5)
    after_edit = [a for a in list_annotations(edited, page=1) if a["xref"] == target_xref][0]
    assert after_edit["content"] == "Updated note"
    assert after_edit["opacity"] == pytest.approx(0.5, abs=0.05)

    deleted = delete_annotation(edited, page=1, xref=target_xref)
    assert len(list_annotations(deleted, page=1)) == 15


def test_text_and_image_watermarks() -> None:
    src = _make_text_pdf(["Page A", "Page B"])
    wm_text = add_text_watermark(src, "CONFIDENTIAL नमस्ते", opacity=0.3, angle=30.0)
    assert "CONFIDENTIAL" in extract_text_by_format(wm_text, "plain", page=1)

    png_bytes = (FIXTURES_DIR / "sample.png").read_bytes()
    wm_img = add_image_watermark(src, png_bytes, opacity=0.2, scale=0.4)
    assert len(list_images(wm_img, page=1)) == 1
    assert len(list_images(wm_img, page=2)) == 1


def test_pages_extras_numbers_headers_bates_labels_nup() -> None:
    src = (FIXTURES_DIR / "small.pdf").read_bytes()
    numbered = add_page_numbers(src, position="bottom-center", fmt="P{n}/{total}", start_number=1)
    assert "P2/3" in extract_text_by_format(numbered, "plain", page=2)

    hf = add_header_footer(numbered, header_center="Monthly Report", footer_right="Sec {page}")
    p1_txt = extract_text_by_format(hf, "plain", page=1)
    assert "Monthly Report" in p1_txt and "Sec 1" in p1_txt

    bates = add_bates_stamp(hf, prefix="INV-", start_number=5, digits=4)
    assert "INV-0005" in extract_text_by_format(bates, "plain", page=1)
    assert "INV-0007" in extract_text_by_format(bates, "plain", page=3)

    labeled = set_page_labels(bates, [{"start_page": 1, "style": "R", "prefix": "Intro-", "first_num": 1}])
    labels = get_page_labels(labeled)
    assert labels[0]["style"] == "R" and labels[0]["prefix"] == "Intro-"

    nup = apply_nup_layout(labeled, cols=2, rows=1, landscape=True)
    pcount, pages, _ = inspect_pdf(nup)
    assert pcount == 2  # 3 source pages -> 2 sheets (2-up)
    assert pages[0]["width"] > pages[0]["height"]


def test_forms_detect_fill_create_and_flatten() -> None:
    form_bytes = (FIXTURES_DIR / "form.pdf").read_bytes()
    assert count_form_fields(form_bytes) == 6
    fields = list_form_fields(form_bytes)
    types_present = {f["field_type"] for f in fields}
    assert {"text", "checkbox", "radio", "combobox", "listbox"}.issubset(types_present)

    filled = fill_form_fields(
        form_bytes,
        {
            "full_name": "Asha Rao",
            "agree_terms": True,
            "subscribe_option": True,
            "role": "Reviewer",
            "topics": "Engineering",
        },
    )
    after_fill = {f["field_name"]: f["value"] for f in list_form_fields(filled)}
    assert after_fill["full_name"] == "Asha Rao"
    assert after_fill["agree_terms"] is True
    assert after_fill["role"] == "Reviewer"

    with_new = add_form_field(
        filled,
        page=1,
        field_name="department",
        field_type="combobox",
        box={"x": 0.15, "y": 0.6, "width": 0.35, "height": 0.05},
        options=["Sales", "Ops"],
        default_value="Ops",
    )
    assert count_form_fields(with_new) == 7

    flattened = flatten_forms(with_new)
    assert count_form_fields(flattened) == 0


def test_links_and_toc_crud() -> None:
    src = (FIXTURES_DIR / "small.pdf").read_bytes()
    with_uri = add_link(
        src,
        page=1,
        box={"x": 0.1, "y": 0.1, "width": 0.3, "height": 0.06},
        kind="uri",
        uri="https://pdfstudio.example.org",
    )
    with_goto = add_link(
        with_uri,
        page=1,
        box={"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.06},
        kind="goto",
        target_page=3,
    )
    links = list_links(with_goto, page=1)
    assert len(links) == 2
    assert links[0]["uri"] == "https://pdfstudio.example.org"
    assert links[1]["target_page"] == 3

    updated = update_link(with_goto, page=1, index=0, kind="uri", uri="https://updated.example.org")
    assert list_links(updated, page=1)[0]["uri"] == "https://updated.example.org"

    deleted = delete_link(updated, page=1, index=0)
    assert len(list_links(deleted, page=1)) == 1

    with_toc = set_toc_entries(
        deleted,
        [
            {"level": 1, "title": "Introduction", "page": 1},
            {"level": 2, "title": "Invoice Summary", "page": 2},
            {"level": 1, "title": "Notes", "page": 3},
        ],
    )
    toc = get_toc_entries(with_toc)
    assert len(toc) == 3 and toc[1]["title"] == "Invoice Summary" and toc[1]["page"] == 2


def test_security_encrypt_decrypt_redact_scrub_and_metadata() -> None:
    src = (FIXTURES_DIR / "small.pdf").read_bytes()
    encrypted = encrypt_pdf(src, user_pw="secret123", owner_pw="owner456", allow_print=False)
    with fitz.open(stream=encrypted, filetype="pdf") as doc:
        assert doc.is_encrypted

    with pytest.raises(PdfOperationError) as bad_pw:
        decrypt_pdf(encrypted, "wrong")
    assert bad_pw.value.code == "WRONG_PASSWORD"

    decrypted = decrypt_pdf(encrypted, "secret123")
    with fitz.open(stream=decrypted, filetype="pdf") as doc2:
        assert not doc2.is_encrypted

    redacted, rcount = redact_pdf(decrypted, search_text="alpha")
    assert rcount >= 3
    assert "alpha" not in extract_text_by_format(redacted, "plain").lower()

    meta_updated = set_pdf_metadata(
        redacted,
        {"title": "Test Title", "author": "PDF Studio"},
        xmp="<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'></rdf:RDF></x:xmpmeta>",
    )
    meta_info = get_pdf_metadata(meta_updated)
    assert meta_info["metadata"]["title"] == "Test Title"
    assert meta_info["metadata"]["author"] == "PDF Studio"

    scrubbed = scrub_pdf(meta_updated)
    after_scrub = get_pdf_metadata(scrubbed)
    assert after_scrub["metadata"]["title"] == ""


def test_optimize_and_more_embedded_ocg_markup_compare() -> None:
    src = (FIXTURES_DIR / "small.pdf").read_bytes()
    with_emb = add_embedded_file(src, "notes.txt", b"embedded sample data")
    emb_list = list_embedded_files(with_emb)
    assert len(emb_list) == 1 and emb_list[0]["name"] == "notes.txt"
    assert extract_embedded_file(with_emb, "notes.txt") == b"embedded sample data"

    opt_bytes, stats = optimize_pdf(
        with_emb, subset_fonts=True, clean_contents=True, remove_embedded_files=True, use_ez_save=True
    )
    assert stats["size_before"] == len(with_emb)
    assert stats["size_after"] == len(opt_bytes)
    assert list_embedded_files(opt_bytes) == []

    # OCG Layer creation & toggle
    doc = fitz.open()
    page = doc.new_page()
    ocg_xref = doc.add_ocg("Overlay Layer", on=True)
    page.insert_text((72, 100), "Layer Content", oc=ocg_xref)
    ocg_pdf = doc.tobytes()
    doc.close()

    layers = list_ocg_layers(ocg_pdf)
    assert len(layers) == 1 and layers[0]["on"] is True
    toggled = toggle_ocg_layer(ocg_pdf, layers[0]["number"], False)
    assert list_ocg_layers(toggled)[0]["on"] is False

    # HTML / Markdown -> PDF
    md_pdf = markup_to_pdf("# Report\n\nHello **World** नमस्ते", mode="markdown")
    assert "Report" in extract_text_by_format(md_pdf, "plain")

    # Compare two PDFs
    p_a = _make_text_pdf(["Line one", "Page two"])
    p_b = _make_text_pdf(["Line modified", "Page two"])
    diff = compare_pdfs_text(p_a, p_b)
    assert diff["changed_pages"] == 1
    assert any("+Line modified" in ln for ln in diff["diffs"][0]["diff_lines"])


def test_ocr_fallback_blocks_on_non_text_pdf_and_multi_edit() -> None:
    from services.ocr import find_tesseract_binary

    if not find_tesseract_binary():
        pytest.skip("Tesseract OCR binary not available")

    # Render two separated lines on page 1 into a raster-only PDF (0 embedded text/fonts)
    with fitz.open() as src_doc:
        sp = src_doc.new_page()
        sp.insert_text((72, 100), "HEADER TITLE", fontsize=18)
        sp.insert_text((72, 240), "ROLL 12345", fontsize=18)
        pix = sp.get_pixmap(dpi=200, colorspace=fitz.csRGB, alpha=False)
        with fitz.open() as img_doc:
            page = img_doc.new_page(width=sp.rect.width, height=sp.rect.height)
            page.insert_image(page.rect, stream=pix.tobytes("png"))
            raster_pdf = img_doc.tobytes()

    assert get_text_blocks(raster_pdf, page=1, include_ocr_fallback=False) == []

    ocr_blocks = get_text_blocks(raster_pdf, page=1, include_ocr_fallback=True)
    assert len(ocr_blocks) >= 2
    assert any("HEADER" in b["text"].upper() for b in ocr_blocks)
    assert any("12345" in b["text"] for b in ocr_blocks)

    header_blk = next(b for b in ocr_blocks if "HEADER" in b["text"].upper())
    edited = edit_text_block(
        raster_pdf,
        page=1,
        box=header_blk["bbox"],
        new_text="UPDATED TITLE",
        font="noto-sans",
        size=header_blk["size"],
        color="#111827",
    )
    after_blocks = get_text_blocks(edited, page=1, include_ocr_fallback=True)
    assert any("UPDATED TITLE" in b["text"] for b in after_blocks)
    assert any("12345" in b["text"] for b in after_blocks)


def test_edit_text_block_preserves_glyphless_ocr_lines_below() -> None:
    from services.ocr import find_tesseract_binary, find_tessdata_dir

    if not find_tesseract_binary():
        pytest.skip("Tesseract OCR binary not available")

    with fitz.open() as src_doc:
        sp = src_doc.new_page()
        sp.insert_text((72, 100), "TOP LINE", fontsize=18)
        sp.insert_text((72, 220), "SECOND LINE", fontsize=18)
        pix = sp.get_pixmap(dpi=200, colorspace=fitz.csRGB, alpha=False)
        ocr_pdf = bytes(pix.pdfocr_tobytes(compress=True, language="eng", tessdata=find_tessdata_dir()))

    blocks = get_text_blocks(ocr_pdf, page=1)
    assert len(blocks) >= 2
    top_blk = blocks[0]
    edited = edit_text_block(
        ocr_pdf,
        page=1,
        box=top_blk["bbox"],
        new_text="LINE A\nLINE B\nLINE C",
        font="noto-sans",
        size=14,
        color="#111827",
    )
    # Second OCR line must remain intact (not shifted/redacted out)
    after_plain = extract_text_by_format(edited, "plain", page=1).upper()
    assert "SECOND" in after_plain


def test_detect_sensitive_pii_and_true_redaction() -> None:
    with fitz.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 100), "Aadhaar: 1234 5678 9012", fontsize=12)
        page.insert_text((72, 130), "PAN: ABCDE1234F", fontsize=12)
        page.insert_text((72, 160), "Email: alice.smith@example.com", fontsize=12)
        page.insert_text((72, 190), "Phone: 9876543210", fontsize=12)
        page.insert_text((72, 220), "Public Note: Keep this line", fontsize=12)
        pdf_bytes = doc.tobytes()

    items = detect_sensitive_pii(pdf_bytes)
    cats = {it["category"] for it in items}
    assert {"aadhaar", "pan", "email", "phone"}.issubset(cats)

    redacted_bytes, count = redact_pdf(pdf_bytes, auto_pii=True)
    assert count >= 4
    plain = extract_text_by_format(redacted_bytes, "plain")
    assert "1234 5678 9012" not in plain
    assert "ABCDE1234F" not in plain
    assert "alice.smith@example.com" not in plain
    assert "9876543210" not in plain
    assert "Keep this line" in plain
