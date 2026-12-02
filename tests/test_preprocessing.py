from rpis.preprocessing import clean_text, preprocess_pages, remove_repeated_headers_footers


def test_clean_text_dehyphenates_and_joins_lines():
    raw = "The retrieval-augmen-\ntation method uses\ndense vectors.\n\nNew para\u00a0here."
    out = clean_text(raw)
    assert "retrieval-augmentation method uses dense vectors." in out
    assert out.count("\n\n") == 1 and out.endswith("New para here.")


def test_clean_text_dehyphenation_joins_word():
    assert clean_text("evalu-\nation matters") == "evaluation matters"


def test_clean_text_ligatures_and_control_chars():
    assert clean_text("e\ufb03cient \x00 re\u00adtrieval") == "efficient retrieval"


def test_clean_text_empty():
    assert clean_text("") == "" and clean_text("  \n \n") == ""


def test_repeated_headers_and_page_numbers_removed():
    bodies = [
        "Transformers scale well.",
        "Dropout reduces overfitting.",
        "Retrieval needs good chunks.",
        "Evaluation requires labelled data.",
        "FAISS supports exact search.",
    ]
    pages = [f"Journal 2026\n\n{b}\n\n{i}" for i, b in enumerate(bodies, 1)]
    out = remove_repeated_headers_footers(pages)
    assert [p.strip() for p in out] == bodies


def test_short_documents_unchanged():
    pages = ["Header\n\nbody one", "Header\n\nbody two"]
    assert remove_repeated_headers_footers(pages) == pages


def test_preprocess_keeps_unique_edge_paragraphs():
    openings = ["Alpha method", "Beta results", "Gamma analysis", "Delta limits", "Epsilon outlook"]
    pages = [f"{o} first.\n\nMiddle {o}.\n\n{o} last." for o in openings]
    assert preprocess_pages(pages)[2].startswith("Gamma analysis first.")
