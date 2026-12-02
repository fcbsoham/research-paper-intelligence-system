import pymupdf
import pytest

LOREM = (
    "Retrieval augmented generation combines a dense retriever with a language model. "
    "The retriever selects passages that are relevant to the question, and the generator "
    "conditions its answer on those passages. "
)


def make_pdf(
    pages: list[str | None],
    title: str | None = None,
    author: str | None = None,
    title_text: str | None = None,
    header: str | None = None,
) -> bytes:
    """Build a PDF. ``None`` page = blank page. Optional running header and page-number footer."""
    doc = pymupdf.open()
    for i, body in enumerate(pages):
        page = doc.new_page()
        if header:
            page.insert_text((72, 40), header, fontsize=9)
        page.insert_text((300, 800), str(i + 1), fontsize=9)
        if i == 0 and title_text:
            page.insert_text((72, 100), title_text, fontsize=22)
        if body:
            page.insert_textbox(pymupdf.Rect(72, 140, 520, 760), body, fontsize=11)
    meta = {}
    if title is not None:
        meta["title"] = title
    if author is not None:
        meta["author"] = author
    doc.set_metadata(meta)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def sample_pdf() -> bytes:
    pages = [LOREM * 4, LOREM * 3 + "Second page ends here.", None, LOREM * 4]
    return make_pdf(
        pages,
        title="Attention Is Useful",
        author="Ada Lovelace, Alan Turing and Grace Hopper",
        header="Journal of Tests 2026",
    )
