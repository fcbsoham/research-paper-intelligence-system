import pytest

from rpis.chunking import PaperChunker
from rpis.pdf_processor import EncryptedPDFError, InvalidPDFError, PDFProcessor, compute_doc_hash, doc_id_from_hash
from rpis.registry import DocumentRegistry
from tests.conftest import LOREM, make_pdf


def test_metadata_and_pages(sample_pdf):
    paper = PDFProcessor().process_bytes(sample_pdf, "a.pdf")
    m = paper.metadata
    assert m.title == "Attention Is Useful"
    assert m.authors == ["Ada Lovelace", "Alan Turing", "Grace Hopper"]
    assert m.num_pages == 4 and m.num_empty_pages == 1
    assert m.doc_id == doc_id_from_hash(compute_doc_hash(sample_pdf))
    assert [p.page_number for p in paper.pages] == [1, 2, 3, 4]
    assert paper.pages[2].is_empty and any("no extractable text" in w for w in paper.warnings)


def test_header_and_page_numbers_stripped(sample_pdf):
    paper = PDFProcessor().process_bytes(sample_pdf, "a.pdf")
    assert all("Journal of Tests" not in p.text for p in paper.pages)


def test_title_falls_back_to_layout_heuristic():
    data = make_pdf([LOREM * 2], title_text="A Study of Dense Retrieval")
    assert PDFProcessor().process_bytes(data, "x.pdf").metadata.title == "A Study of Dense Retrieval"


def test_title_falls_back_to_filename_when_nothing_available():
    data = make_pdf([None])
    assert PDFProcessor().process_bytes(data, "my_paper.pdf").metadata.title == "my_paper"


@pytest.mark.parametrize("data", [b"", b"hello world", b"%PDF-1.7 garbage that is not a pdf"])
def test_invalid_pdf_rejected(data):
    with pytest.raises(InvalidPDFError):
        PDFProcessor().process_bytes(data, "bad.pdf")


def test_encrypted_pdf_rejected():
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(EncryptedPDFError):
        PDFProcessor().process_bytes(data, "enc.pdf")


def test_all_blank_pdf_warns_about_scanned():
    paper = PDFProcessor().process_bytes(make_pdf([None, None]), "scan.pdf")
    assert paper.metadata.num_empty_pages == 2 and any("scanned" in w for w in paper.warnings)
    assert PaperChunker().chunk(paper) == []


def test_chunk_metadata_and_page_mapping(sample_pdf):
    paper = PDFProcessor().process_bytes(sample_pdf, "a.pdf")
    chunks = PaperChunker(chunk_size=400, chunk_overlap=60).chunk(paper)
    assert len(chunks) > 3
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(set(ids)) == len(ids)
    for c in chunks:
        md = c.metadata
        assert md["doc_id"] == paper.metadata.doc_id and md["title"] == "Attention Is Useful"
        assert (
            md["page_start"] <= md["page_end"] and md["page_start"] != 3 and md["page_end"] != 3
        )  # blank page never cited
        assert len(c.page_content) <= 400
    assert chunks[0].metadata["page_start"] == 1 and chunks[-1].metadata["page_end"] == 4


def test_chunk_page_numbers_match_source_text():
    pages: list[str | None] = [
        f"Section {w}. " + (f"{w} findings are described here in detail. ") * 12
        for w in ("alpha", "beta", "gamma", "delta")
    ]
    paper = PDFProcessor().process_bytes(make_pdf(pages), "p.pdf")
    by_page = {p.page_number: p.text for p in paper.pages}
    chunks = PaperChunker(chunk_size=250, chunk_overlap=40).chunk(paper)
    assert len(chunks) > 4
    for c in chunks:
        md, text = c.metadata, c.page_content
        assert text[:30] in by_page[md["page_start"]]
        assert text[-30:] in by_page[md["page_end"]]


def test_chunker_validates_overlap():
    with pytest.raises(ValueError):
        PaperChunker(chunk_size=100, chunk_overlap=100)


def test_registry_duplicate_detection_and_persistence(sample_pdf, tmp_path):
    paper = PDFProcessor().process_bytes(sample_pdf, "a.pdf")
    path = tmp_path / "reg.json"
    reg = DocumentRegistry(path)
    assert reg.add(paper.metadata) is True and reg.add(paper.metadata) is False
    reloaded = DocumentRegistry(path)
    reloaded_paper = reloaded.get(paper.metadata.doc_id)
    assert reloaded.contains(paper.metadata.doc_id)
    assert reloaded_paper is not None
    assert reloaded_paper.title == "Attention Is Useful"
    assert reloaded.remove(paper.metadata.doc_id) and not DocumentRegistry(path).list()


def test_same_content_different_filename_is_duplicate(sample_pdf):
    a = PDFProcessor().process_bytes(sample_pdf, "a.pdf").metadata.doc_id
    b = PDFProcessor().process_bytes(sample_pdf, "copy_of_a.pdf").metadata.doc_id
    assert a == b


def test_process_file_missing(tmp_path):
    with pytest.raises(InvalidPDFError):
        PDFProcessor().process_file(tmp_path / "nope.pdf")
