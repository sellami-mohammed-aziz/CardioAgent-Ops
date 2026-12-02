import json
import re

import pytest

from app import preview_chunks
from app.chunking import (
    ChunkingError,
    ChunkingReviewRequired,
    ChunkingTokenizerError,
    MedicalDocumentChunker,
    compose_embedding_text,
    load_local_tokenizer,
    normalize_text,
)


class WordTokenizer:
    name_or_path = "test-word-tokenizer"
    init_kwargs = {"_commit_hash": "test-tokenizer-revision"}
    encoder_max_tokens = 256

    def encode(self, text, add_special_tokens=True, truncation=False):
        assert truncation is False
        tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return ["<s>"] + tokens + ["</s>"] if add_special_tokens else tokens


class CharacterTokenizer(WordTokenizer):
    def encode(self, text, add_special_tokens=True, truncation=False):
        assert truncation is False
        tokens = list(text)
        return ["<s>"] + tokens + ["</s>"] if add_special_tokens else tokens


def make_chunker(**kwargs):
    return MedicalDocumentChunker(tokenizer=WordTokenizer(), **kwargs)


def make_document(content, **overrides):
    return {
        "id": "test-document",
        "title": "Guideline test",
        "source": "Unverified local source",
        "category": "Test category",
        "keywords": ["heart", "test"],
        "content": content,
        **overrides,
    }


def test_short_document_remains_one_chunk():
    chunker = make_chunker()
    document = make_document("Un souffle est décrit dans cette phrase.")

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0]["content"] == document["content"]
    assert chunks[0]["chunk_index"] == 0
    assert chunks[0]["token_count"] == chunker.count_tokens(
        compose_embedding_text(chunks[0])
    )


def test_long_document_is_split_at_sentence_boundaries_with_bounded_overlap():
    chunker = MedicalDocumentChunker(
        tokenizer=load_local_tokenizer(),
        target_tokens=180,
    )
    sentences = [
        f"Recommandation {index} concerne les patients et conserve tout son contexte clinique."
        for index in range(24)
    ]
    document = make_document(" ".join(sentences))

    chunks = chunker.chunk_document(document)

    assert len(chunks) > 1
    assert all(chunk["token_count"] <= 256 for chunk in chunks)
    for sentence in sentences:
        assert any(sentence in chunk["content"] for chunk in chunks)
    assert all(chunk["chunk_index"] == index for index, chunk in enumerate(chunks))
    overlap_found = False
    for previous, current in zip(chunks, chunks[1:]):
        current_sentences = chunker._split_sentences(current["content"])
        if current_sentences and current_sentences[0] in previous["content"]:
            overlap_found = True
            assert chunker.count_tokens(current_sentences[0]) <= 25
    assert overlap_found


def test_multiple_paragraphs_keep_paragraph_boundaries():
    chunker = make_chunker()
    document = make_document("Premier paragraphe.\n\nSecond paragraphe.")

    chunks = chunker.chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0]["content"] == "Premier paragraphe.\n\nSecond paragraphe."


def test_separated_condition_and_recommendation_require_manual_review():
    sentence = "Uniquement chez les patients présentant X."
    recommendation = "Administrer le traitement Y."
    content = f"{sentence} {recommendation}"

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker(target_tokens=18, overlap_tokens=0).chunk_document(
            make_document(content)
        )

    assert error.value.status == "review_required"
    assert error.value.review_items[0]["passage"] == content
    assert "explicit syntactic link" in error.value.review_items[0]["reason"]


def test_condition_and_recommendation_in_one_sentence_stay_together():
    content = (
        "Uniquement chez les patients présentant X, administrer le traitement Y."
    )

    chunks = make_chunker(target_tokens=20, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [content]


@pytest.mark.parametrize(
    "condition",
    [
        "Uniquement chez les patients présentant X.",
        "Seulement chez les patients présentant X.",
        "En présence de X.",
        "En l'absence de X.",
        "À condition que X.",
        "Lorsque X.",
        "Si X.",
        "En cas de X.",
        "Chez les patients présentant X.",
        "Pour les patients X.",
    ],
)
def test_standalone_conditions_are_not_assumed_to_apply_to_the_next_sentence(
    condition,
):
    recommendation = "Administrer le traitement Y."
    content = f"{condition} {recommendation}"

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker(target_tokens=12, overlap_tokens=0).chunk_document(
            make_document(content)
        )

    assert error.value.review_items[0]["passage"] == content


def test_successive_conditions_are_preserved_in_order_for_review():
    content = (
        "Uniquement chez les patients présentant X. "
        "En présence de Y. Administrer le traitement Z."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    assert error.value.review_items[0]["passage"] == content


def test_condition_only_statement_is_not_assumed_to_scope_an_unrelated_action():
    content = (
        "Chez les patients présentant X, un diagnostic est confirmé. "
        "Administrer le traitement Y."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    assert error.value.review_items[0]["passage"] == content


def test_condition_and_recommendation_across_paragraph_boundary_require_review():
    content = (
        "Uniquement chez les patients présentant X.\n\n"
        "Administrer le traitement Y."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker(target_tokens=8, overlap_tokens=0).chunk_document(
            make_document(content)
        )

    assert error.value.review_items[0]["passage"] == content


def test_review_passage_preserves_exact_source_whitespace_and_coordinates():
    content = (
        "  Uniquement  chez\tles patients présentant X.   \r\n\r\n"
        "Administrer  le traitement Y."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = error.value.review_items[0]
    assert item["passage"] == content
    assert item["location"]["source_start"] == 0
    assert item["location"]["source_end"] == len(content)
    assert item["location"]["line_start"] == 1
    assert item["location"]["line_end"] == 3
    assert item["location"]["mapping_status"] == "exact_source_span"
    assert item["normalized_passage"] != content


def test_unmappable_repeated_review_excerpt_contains_exact_full_source():
    pair = (
        "Uniquement chez les patients présentant X. "
        "Administrer le traitement Y."
    )
    content = f"{pair} {pair}"

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = error.value.review_items[0]
    assert item["passage"] == content
    assert item["location"]["source_start"] == 0
    assert item["location"]["source_end"] == len(content)
    assert item["location"]["mapping_status"] == "whole_document_fallback"
    assert "complete original source is attached" in item["reason"]


@pytest.mark.parametrize(
    "content",
    [
        (
            "Le traitement est recommandé. Toutefois, il ne doit pas être "
            "administré chez les patients X."
        ),
        (
            "Le traitement est recommandé. Ne pas administrer si le patient "
            "présente X."
        ),
        (
            "Le traitement est recommandé. Contre-indiqué en cas de X."
        ),
        (
            "Le traitement est recommandé. Toutefois, le traitement ne doit pas "
            "être administré chez les patients X."
        ),
        (
            "Le traitement peut être envisagé. Il n'est cependant pas "
            "recommandé lorsque les patients présentent X."
        ),
        (
            "Cette recommandation s'applique aux patients X. "
            "Elle ne concerne pas les patients Y."
        ),
    ],
)
def test_following_negation_or_exception_stays_with_recommendation(content):
    chunks = make_chunker(target_tokens=12, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [content]


def test_sauf_si_exception_stays_with_previous_recommendation():
    content = "Administrer le traitement Y. Sauf si le patient présente X."

    chunks = make_chunker(target_tokens=10, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [content]


def test_multiple_exceptions_stay_with_their_explicit_recommendation():
    content = (
        "Administrer le traitement Y. Sauf si X est présent. "
        "Sauf si le patient présente Z."
    )

    chunks = make_chunker(target_tokens=20, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [content]


def test_negation_with_multiple_possible_antecedents_requires_review():
    content = (
        "Le traitement A est recommandé. Le médicament B est indiqué. "
        "Il ne doit pas être administré."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    assert error.value.review_items[0]["passage"] == content
    assert "more than one" in error.value.review_items[0]["reason"]


@pytest.mark.parametrize(
    "content",
    [
        "Ne pas administrer si X.",
        "Contre-indiqué en cas de X.",
    ],
)
def test_embedded_condition_and_negation_remain_in_their_sentence(content):
    chunks = make_chunker(target_tokens=8, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [content]


def test_unrelated_toutefois_sentence_is_not_assumed_to_be_an_exception():
    content = (
        "Le traitement est recommandé. Toutefois, la température ambiante "
        "varie selon les saisons."
    )

    chunks = make_chunker(target_tokens=12, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "Le traitement est recommandé.",
        "Toutefois, la température ambiante varie selon les saisons.",
    ]


def test_list_items_keep_their_heading_and_line_boundaries():
    content = "Conduite:\n1. Administrer X si Y.\n2. Ne pas administrer si Z."

    chunks = make_chunker(target_tokens=15, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "Conduite:\n1. Administrer X si Y.",
        "Conduite:\n2. Ne pas administrer si Z.",
    ]


def test_bullet_items_keep_their_heading_and_line_boundaries():
    content = "Conduite:\n- Administrer X.\n- Éviter en cas de Z."

    chunks = make_chunker(target_tokens=15, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "Conduite:\n- Administrer X.",
        "Conduite:\n- Éviter en cas de Z.",
    ]


def test_markdown_table_rows_keep_the_header_and_separator():
    content = (
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y |\n"
        "| Z | Éviter Y |"
    )

    chunks = make_chunker(target_tokens=12, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "| Situation | Conduite |\n| --- | --- |\n| X | Administrer Y |",
        "| Situation | Conduite |\n| --- | --- |\n| Z | Éviter Y |",
    ]


def test_table_that_fits_stays_a_single_well_formed_table():
    content = (
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y |\n"
        "| Z | Éviter Y |"
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [content]


def test_tabular_rows_keep_their_header():
    content = "Situation\tConduite\nX\tAdministrer Y\nZ\tÉviter Y"

    chunks = make_chunker(target_tokens=12, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "Situation\tConduite\nX\tAdministrer Y",
        "Situation\tConduite\nZ\tÉviter Y",
    ]


def test_repeated_tabular_header_requires_boundary_review():
    content = (
        "Situation\tConduite\n"
        "X\tAdministrer Y\n"
        "Situation\tConduite\n"
        "Z\tÉviter Y"
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = error.value.review_items[0]
    assert item["passage"] == content
    assert "repeated tabular header" in item["reason"]
    assert item["location"]["mapping_status"] == "exact_source_span"


def test_tabular_tables_with_different_headers_separated_by_blank_line_stay_distinct():
    first = "Situation\tConduite\nX\tAdministrer Y"
    second = "Population\tAction\nZ\tÉviter Y"
    content = f"{first}\n\n{second}"

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "Situation\tConduite\nX\tAdministrer Y\n\n"
        "Population\tAction\nZ\tÉviter Y"
    ]


def test_tabular_tables_with_different_headers_separated_by_heading_stay_distinct():
    content = (
        "Situation\tConduite\nX\tAdministrer Y\n"
        "## Population B\n"
        "Population\tAction\nZ\tÉviter Y"
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "Situation\tConduite\nX\tAdministrer Y\n"
        "## Population B\nPopulation\tAction\nZ\tÉviter Y"
    ]


def test_tabular_boundary_marked_by_plain_title_requires_review():
    content = (
        "Situation\tConduite\nX\tAdministrer Y\n"
        "Tableau population B\n"
        "Population\tAction\nZ\tÉviter Y"
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    assert "title separating tables" in error.value.review_items[0]["reason"]


def test_single_tab_delimited_header_requires_review():
    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(
            make_document("Situation\tConduite")
        )

    assert "no unambiguous header and data row" in error.value.review_items[0]["reason"]


def test_table_notes_are_kept_with_every_row():
    content = (
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y |\n"
        "| Z | Éviter Y |\n"
        "Note: vérifier les contre-indications."
    )

    chunks = make_chunker(target_tokens=30, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        (
            "| Situation | Conduite |\n| --- | --- |\n| X | Administrer Y |\n"
            "Note: vérifier les contre-indications."
        ),
        (
            "| Situation | Conduite |\n| --- | --- |\n| Z | Éviter Y |\n"
            "Note: vérifier les contre-indications."
        ),
    ]


def test_footnote_definition_separated_by_blank_line_stays_with_its_table_row():
    content = (
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur[^1] |\n\n"
        "[^1]: Explication de la valeur."
    )

    chunks = make_chunker().chunk_document(make_document(content))

    assert [chunk["content"] for chunk in chunks] == [
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur[^1] |\n"
        "[^1]: Explication de la valeur."
    ]


def test_multiple_footnotes_remain_with_the_rows_that_reference_them():
    content = (
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur A[^1] |\n"
        "| B | Valeur B[^2] |\n\n"
        "[^1]: Explication A.\n"
        "[^2]: Explication B."
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur A[^1] |\n"
        "[^1]: Explication A.\n"
        "| B | Valeur B[^2] |\n"
        "[^2]: Explication B."
    ]


def test_shared_footnote_is_not_duplicated_when_multiple_rows_reference_it():
    content = (
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur A[^1] |\n"
        "| B | Valeur B[^1] |\n\n"
        "[^1]: Note commune."
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur A[^1] |\n"
        "[^1]: Note commune.\n"
        "| B | Valeur B[^1] |"
    ]


def test_multiple_tables_keep_only_their_referenced_footnotes():
    content = (
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y[^1] |\n"
        "| Groupe | Action |\n"
        "| --- | --- |\n"
        "| Z | Éviter Y[^2] |\n\n"
        "[^1]: Note du premier tableau.\n"
        "[^2]: Note du second tableau."
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y[^1] |\n"
        "[^1]: Note du premier tableau.\n"
        "| Groupe | Action |\n"
        "| --- | --- |\n"
        "| Z | Éviter Y[^2] |\n"
        "[^2]: Note du second tableau."
    ]


def test_prefix_reference_is_not_assigned_to_the_following_table():
    content = (
        "Introduction[^1]\n\n"
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur |\n\n"
        "[^1]: Note de l'introduction."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = next(
        review_item
        for review_item in error.value.review_items
        if "not uniquely associated" in review_item["reason"]
    )
    assert item["passage"] == "Introduction[^1]"
    assert item["location"]["line_start"] == 1


def test_close_footnote_identifiers_remain_distinct_with_multiple_row_references():
    content = (
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur[^1][^10][^11] |\n\n"
        "[^1]: Note un.\n"
        "[^10]: Note dix.\n"
        "[^11]: Note onze."
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur[^1][^10][^11] |\n"
        "[^1]: Note un.\n"
        "[^10]: Note dix.\n"
        "[^11]: Note onze."
    ]


def test_multiple_markdown_tables_in_one_paragraph_remain_separate():
    content = (
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y |\n"
        "| Groupe | Action |\n"
        "| --- | --- |\n"
        "| Z | Éviter Y |"
    )

    chunks = make_chunker(target_tokens=200, overlap_tokens=0).chunk_document(
        make_document(content)
    )

    assert [chunk["content"] for chunk in chunks] == [
        "| Situation | Conduite |\n"
        "| --- | --- |\n"
        "| X | Administrer Y |\n"
        "| Groupe | Action |\n"
        "| --- | --- |\n"
        "| Z | Éviter Y |"
    ]


@pytest.mark.parametrize(
    ("content", "expected_reason", "expected_passage"),
    [
        (
            "| Critère | Description |\n| --- | --- |\n| A | Valeur[^1] |",
            "no definition",
            "| A | Valeur[^1] |",
        ),
        (
            "| Critère | Description |\n| --- | --- |\n| A | Valeur |\n\n"
            "[^1]: Note sans référence.",
            "has no reference",
            "[^1]: Note sans référence.",
        ),
        (
            "| Critère | Description |\n| --- | --- |\n| A | Valeur[^1] |\n\n"
            "[^1]: Première note.\n[^1]: Deuxième note.",
            "duplicate definitions",
            "[^1]: Deuxième note.",
        ),
    ],
)
def test_footnote_integrity_issues_require_review(
    content,
    expected_reason,
    expected_passage,
):
    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    assert any(
        expected_reason in item["reason"]
        and expected_passage in item["passage"]
        for item in error.value.review_items
    )


def test_referenced_footnote_outside_a_table_requires_review():
    content = "Le traitement est recommandé[^1].\n\n[^1]: Note clinique."

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    assert error.value.review_items[0]["passage"] == (
        "Le traitement est recommandé[^1]."
    )
    assert "not uniquely associated" in error.value.review_items[0]["reason"]


def test_oversized_footnote_is_not_split_or_dropped():
    note = " ".join(["Détail"] * 300)
    content = (
        "| Critère | Description |\n"
        "| --- | --- |\n"
        "| A | Valeur[^1] |\n\n"
        f"[^1]: {note}"
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = error.value.review_items[0]
    assert item["passage"].endswith(f"[^1]: {note}")
    assert "not split or truncated" in item["reason"]


def test_markdown_heading_is_repeated_as_context_after_blank_line():
    content = "## Population cible\n\nLes patients X reçoivent le traitement Y."

    chunks = make_chunker().chunk_document(make_document(content))

    assert [chunk["content"] for chunk in chunks] == [
        "## Population cible\nLes patients X reçoivent le traitement Y."
    ]


def test_markdown_heading_keeps_scope_when_body_starts_on_next_line():
    content = "## Population cible\nLes patients X reçoivent le traitement Y."

    chunks = make_chunker().chunk_document(make_document(content))

    assert [chunk["content"] for chunk in chunks] == [
        "## Population cible\nLes patients X reçoivent le traitement Y."
    ]


def test_heading_hierarchy_is_preserved_in_chunk_context():
    content = "# Recommandations\n## Population cible\nLes patients X reçoivent Y."

    chunks = make_chunker().chunk_document(make_document(content))

    assert [chunk["content"] for chunk in chunks] == [
        "# Recommandations\n## Population cible\nLes patients X reçoivent Y."
    ]


@pytest.mark.parametrize(
    "content",
    [
        "## Section vide\n\n## Section suivante\nContenu valide.",
        "## Section vide\n",
    ],
)
def test_heading_without_body_requires_review_instead_of_being_dropped(content):
    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = error.value.review_items[0]
    source_start = item["location"]["source_start"]
    source_end = item["location"]["source_end"]
    assert content[source_start:source_end] == item["passage"]
    assert "## Section vide" in item["passage"]
    assert "heading" in item["reason"].lower()


def test_contextual_introduction_before_recommendation_requires_review():
    content = (
        "Dans cette population, les patients présentent un risque particulier. "
        "Administrer le traitement Y."
    )

    with pytest.raises(ChunkingReviewRequired) as error:
        make_chunker().chunk_document(make_document(content))

    item = error.value.review_items[0]
    assert item["passage"] == content
    assert "contextual introduction" in item["reason"]


def test_ambiguous_table_fails_instead_of_losing_its_structure():
    content = "| Situation | Conduite |\n| X | Administrer Y |"

    with pytest.raises(ChunkingReviewRequired, match="(?i)table structure"):
        make_chunker().chunk_document(make_document(content))


def test_negation_and_exception_are_preserved():
    sentence = (
        "Ne pas appliquer cette recommandation chez l'enfant, sauf si "
        "l'exception est explicitement documentée."
    )

    chunk = make_chunker().chunk_document(make_document(sentence))[0]

    assert chunk["content"] == sentence
    assert "Ne pas" in chunk["content"]
    assert "sauf si" in chunk["content"]


def test_accents_are_preserved_and_normalized_to_nfc():
    decomposed = "L’e\u0301chographie cardiaque est indiquée."

    chunk = make_chunker().chunk_document(make_document(decomposed))[0]

    assert chunk["content"] == "L’échographie cardiaque est indiquée."
    assert normalize_text("Cafe\u0301\r\ncardiaque") == "Café\ncardiaque"


def test_missing_section_and_pages_remain_null():
    chunk = make_chunker().chunk_document(
        make_document(
            "Contenu sans repère.",
            id="doc-2021-id-only",
        )
    )[0]

    assert chunk["section"] is None
    assert chunk["subsection"] is None
    assert chunk["page_start"] is None
    assert chunk["page_end"] is None
    assert chunk["publication_year"] is None
    assert chunk["publication_year_verification_status"] is None


def test_empty_content_fails_explicitly():
    with pytest.raises(ChunkingError, match="empty content") as error:
        make_chunker().chunk_document(make_document(" \r\n "))
    assert error.value.status == "technical_error"


def test_missing_content_fails_explicitly():
    document = make_document("will be removed")
    del document["content"]

    with pytest.raises(ChunkingError, match="content"):
        make_chunker().chunk_document(document)


def test_missing_title_remains_null_and_is_not_embedded_as_text():
    chunk = make_chunker().chunk_document(
        make_document("Contenu valide.", title=None)
    )[0]

    assert chunk["document_title"] is None
    assert "None" not in compose_embedding_text(chunk)
    assert compose_embedding_text(chunk) == "Contenu valide. heart test"


def test_unverified_source_cannot_be_promoted_from_json_alone():
    document = make_document(
        "Contenu.",
        source_verification_status="verified",
        provenance={"source_file": "local.pdf"},
    )

    with pytest.raises(ValueError, match="controlled documentary verification"):
        make_chunker().chunk_document(document)


def test_indivisible_oversized_sentence_fails_without_truncation():
    sentence = " ".join(["cardiaque"] * 300) + "."

    with pytest.raises(ChunkingReviewRequired, match="not split or truncated"):
        make_chunker().chunk_document(make_document(sentence))


def test_oversized_condition_and_recommendation_fail_as_one_semantic_unit():
    content = (
        "Uniquement chez les patients présentant X, administrer le traitement "
        + "pour les patients présentant une situation clinique complexe " * 40
        + "."
    )

    with pytest.raises(ChunkingReviewRequired, match="semantic unit exceeds"):
        make_chunker(target_tokens=200).chunk_document(make_document(content))


def test_tokenizer_identity_changes_chunk_ids_without_manual_override():
    document = make_document("Contenu stable.")
    word_chunk = MedicalDocumentChunker(tokenizer=WordTokenizer()).chunk_document(
        document
    )[0]
    character_chunk = MedicalDocumentChunker(
        tokenizer=CharacterTokenizer()
    ).chunk_document(document)[0]

    assert word_chunk["tokenizer_identity"] != character_chunk["tokenizer_identity"]
    assert word_chunk["chunk_id"] != character_chunk["chunk_id"]


def test_chunking_configuration_changes_chunk_ids():
    document = make_document("Contenu stable.")
    first = make_chunker(target_tokens=100).chunk_document(document)[0]
    second = make_chunker(target_tokens=101).chunk_document(document)[0]

    assert first["chunk_id"] != second["chunk_id"]


def test_chunker_version_change_invalidates_chunk_ids(monkeypatch):
    document = make_document("Contenu stable.")
    first = make_chunker().chunk_document(document)[0]
    monkeypatch.setattr("app.chunking.CHUNKER_VERSION", "medical-sentence-chunker-test")
    second = make_chunker().chunk_document(document)[0]

    assert first["chunk_id"] != second["chunk_id"]
    assert first["chunking_configuration_hash"] != second["chunking_configuration_hash"]


def test_encoder_configuration_changes_chunk_ids():
    document = make_document("Contenu stable.")
    first_tokenizer = WordTokenizer()
    second_tokenizer = WordTokenizer()
    second_tokenizer.encoder_max_tokens = 128
    first = MedicalDocumentChunker(
        tokenizer=first_tokenizer,
        target_tokens=100,
    ).chunk_document(document)[0]
    second = MedicalDocumentChunker(
        tokenizer=second_tokenizer,
        target_tokens=100,
    ).chunk_document(document)[0]

    assert first["chunk_id"] != second["chunk_id"]


def test_batch_checks_duplicate_document_ids_and_global_chunk_id_uniqueness():
    chunker = make_chunker()
    documents = [
        make_document("Premier.", id="first"),
        make_document("Deuxième.", id="second"),
    ]

    result = chunker.chunk_documents(documents)

    assert result.status == "valid"
    assert result.complete is True
    assert result.fully_valid is True
    assert [
        chunk["document_id"]
        for document_result in result.documents
        for chunk in document_result.chunks
    ] == ["first", "second"]
    duplicate_result = chunker.chunk_documents(
        [make_document("A.", id="duplicate"), make_document("B.", id="duplicate")]
    )
    assert duplicate_result.status == "technical_error"
    assert [document.status for document in duplicate_result.documents] == [
        "valid",
        "technical_error",
    ]
    assert "Duplicate document ID" in str(duplicate_result.documents[1].error)


def test_batch_rejects_a_global_chunk_id_collision(monkeypatch):
    chunker = make_chunker()
    monkeypatch.setattr(
        chunker,
        "_chunk_id",
        lambda *args: f"collision-{len(args)}",
    )

    result = chunker.chunk_documents(
        [make_document("Premier.", id="first"), make_document("Deuxième.", id="second")]
    )

    assert result.status == "technical_error"
    assert result.fully_valid is False
    assert [document.status for document in result.documents] == [
        "valid",
        "technical_error",
    ]
    assert "Duplicate chunk ID" in str(result.documents[1].error)


def test_batch_processes_review_before_later_technical_error():
    review_document = make_document(
        "Uniquement chez les patients présentant X. Administrer le traitement Y.",
        id="review",
    )
    technical_document = make_document(None, id="technical")

    result = make_chunker().chunk_documents([review_document, technical_document])

    assert result.status == "mixed"
    assert result.complete is True
    assert result.fully_valid is False
    assert [document.status for document in result.documents] == [
        "review_required",
        "technical_error",
    ]
    assert result.documents[0].chunks == ()
    assert result.documents[0].review_items[0]["status"] == "review_required"
    assert isinstance(result.documents[1].error, ChunkingError)
    assert "content must be a string" in str(result.documents[1].error)


def test_batch_processes_review_after_earlier_technical_error():
    technical_document = make_document(None, id="technical")
    review_document = make_document(
        "Uniquement chez les patients présentant X. Administrer le traitement Y.",
        id="review",
    )

    result = make_chunker().chunk_documents([technical_document, review_document])

    assert result.status == "mixed"
    assert [document.status for document in result.documents] == [
        "technical_error",
        "review_required",
    ]
    assert result.documents[0].chunks == ()
    assert result.documents[1].chunks == ()
    assert result.documents[1].review_items[0]["status"] == "review_required"


def test_batch_reports_valid_review_and_technical_documents_without_partial_success():
    result = make_chunker().chunk_documents(
        [
            make_document("Premier contenu valide.", id="valid-1"),
            make_document(
                "Uniquement chez les patients présentant X. "
                "Administrer le traitement Y.",
                id="review",
            ),
            make_document(None, id="technical"),
            make_document("Second contenu valide.", id="valid-2"),
        ]
    )

    assert result.status == "mixed"
    assert result.complete is True
    assert result.fully_valid is False
    assert [document.status for document in result.documents] == [
        "valid",
        "review_required",
        "technical_error",
        "valid",
    ]
    assert [len(document.chunks) for document in result.documents] == [1, 0, 0, 1]


def test_empty_batch_is_a_technical_error():
    with pytest.raises(ChunkingError, match="non-empty"):
        make_chunker().chunk_documents([])


def test_preview_exposes_review_and_technical_batch_statuses(tmp_path, monkeypatch):
    chunker = make_chunker()
    monkeypatch.setattr(
        preview_chunks,
        "MedicalDocumentChunker",
        lambda: chunker,
    )
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        json.dumps(
            [
                make_document(
                    "Uniquement chez les patients présentant X. "
                    "Administrer le traitement Y.",
                    id="review",
                ),
                make_document(None, id="technical"),
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    preview = preview_chunks.build_preview(str(corpus_path))

    assert preview["status"] == "mixed"
    assert preview["complete"] is True
    assert preview["fully_valid"] is False
    assert [document["status"] for document in preview["documents"]] == [
        "review_required",
        "technical_error",
    ]
    assert preview["documents"][0]["chunks"] == []
    assert preview["documents"][1]["error"]["type"] == "ChunkingError"


def test_tokenizer_runtime_error_remains_a_technical_error_with_its_cause():
    chunker = make_chunker()

    def fail_encoding(text, add_special_tokens=True, truncation=False):
        assert text == "texte"
        assert add_special_tokens is True
        assert truncation is False
        raise RuntimeError("local tokenizer failure")

    chunker.tokenizer.encode = fail_encoding

    with pytest.raises(
        ChunkingTokenizerError,
        match="local tokenizer failure",
    ) as error:
        chunker.count_tokens("texte")

    assert isinstance(error.value.__cause__, RuntimeError)


def test_ids_and_hashes_are_stable_for_same_document_and_configuration():
    chunker = make_chunker(target_tokens=180)
    document = make_document("Première phrase clinique. Deuxième phrase clinique.")

    first = chunker.chunk_document(document)
    second = chunker.chunk_document(document)

    assert [chunk["chunk_id"] for chunk in first] == [
        chunk["chunk_id"] for chunk in second
    ]
    assert [chunk["document_hash"] for chunk in first] == [
        chunk["document_hash"] for chunk in second
    ]
    assert [chunk["chunk_hash"] for chunk in first] == [
        chunk["chunk_hash"] for chunk in second
    ]


def test_content_change_changes_hashes_and_chunk_ids():
    chunker = make_chunker()
    original = chunker.chunk_document(make_document("B1 est audible."))[0]
    changed = chunker.chunk_document(make_document("B2 est audible."))[0]

    assert original["document_hash"] != changed["document_hash"]
    assert original["chunk_hash"] != changed["chunk_hash"]
    assert original["chunk_id"] != changed["chunk_id"]


def test_source_provenance_is_retained_and_unverified_by_default():
    provenance = {"source_file": None, "source_locator": None}
    document = make_document(
        "Recommandation à vérifier.",
        provenance=provenance,
    )

    chunk = make_chunker().chunk_document(document)[0]

    assert chunk["source"] == "Unverified local source"
    assert chunk["source_verification_status"] == "unverified"
    assert chunk["provenance"] == provenance


def test_year_requires_explicit_verification_status():
    document = make_document("Contenu.", publication_year=2023)

    with pytest.raises(ValueError, match="explicit publication_year_verification_status"):
        make_chunker().chunk_document(document)


def test_year_declared_in_title_is_preserved_as_unverified():
    document = make_document(
        "Contenu.",
        title="Directives ESC 2023 - Sujet",
    )

    chunk = make_chunker().chunk_document(document)[0]

    assert chunk["publication_year"] == 2023
    assert chunk["publication_year_verification_status"] == "unverified"


def test_tokenizer_loads_from_local_cache_and_counts_full_embedding_input():
    tokenizer = load_local_tokenizer()
    chunker = MedicalDocumentChunker(tokenizer=tokenizer)
    chunk = chunker.chunk_document(
        make_document("Le souffle est décrit avec précision.")
    )[0]
    embedding_text = compose_embedding_text(chunk)
    expected_count = len(
        tokenizer.encode(
            embedding_text,
            add_special_tokens=True,
            truncation=False,
        )
    )

    assert chunk["token_count"] == expected_count
    assert chunk["token_count"] <= 256
    assert chunker.encoder_max_tokens == 256
    assert chunk["encoder_max_tokens"] == 256
    assert len(chunk["tokenizer_identity"]) == 64
    assert set(chunker.encoder_configuration["files"]) == {
        "config.json",
        "sentence_bert_config.json",
    }
