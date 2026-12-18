"""Fonctions pures du moteur de recherche hybride (sans modèle ni ChromaDB)."""
import pytest

from config import BOOST_NUMBER_MATCH, BOOST_PRIOR_DOCUMENT, BOOST_TITLE_MATCH, RRF_K
from retriever import (
    apply_prior_document_boost,
    build_context,
    compute_boost,
    extract_cross_references,
    fetch_chunks_by_reference,
    extract_numbers,
    format_sources,
    normalize,
    number_variants,
    reciprocal_rank_fusion,
    tokenize,
)
from tests.conftest import make_chunk, make_ranked


def test_normalize_supprime_accents_et_majuscules():
    assert normalize("Délai ÉCHÉANCE") == "delai echeance"


def test_tokenize_retire_les_mots_vides():
    tokens = tokenize("Le délai de rapatriement des devises")
    assert "le" not in tokens and "de" not in tokens and "des" not in tokens
    assert {"delai", "rapatriement", "devises"} <= set(tokens)


def test_extract_numbers_garde_les_numeros_composes():
    assert extract_numbers("Circulaire n° 94-14 du 13 avril") == {"94-14", "13"}


def test_number_variants():
    assert number_variants("94-14") == {"94-14", "9414", "94", "14"}
    assert number_variants("2001") == {"2001"}


def test_compute_boost_numero_de_texte_et_titre():
    chunk = make_chunk(document_number="94-14", article_title="Rapatriement des recettes")
    boost = compute_boost(tokenize("circulaire 94-14 rapatriement"), {"94-14"}, chunk)
    assert boost == pytest.approx(BOOST_NUMBER_MATCH + BOOST_TITLE_MATCH)


def test_compute_boost_nul_sans_correspondance():
    chunk = make_chunk(document_number="76-18", article_title="Comptes spéciaux")
    assert compute_boost(tokenize("allocation touristique"), set(), chunk) == 0.0


def test_rrf_favorise_les_documents_presents_dans_les_deux_moteurs():
    a, b, c = make_chunk("a"), make_chunk("b"), make_chunk("c")
    sem = [{"chunk_id": "a", "chunk": a}, {"chunk_id": "b", "chunk": b}]
    bm25 = [{"chunk_id": "c", "chunk": c}, {"chunk_id": "b", "chunk": b}]
    fused = reciprocal_rank_fusion(sem, bm25, n_final=3)
    assert fused[0]["chunk_id"] == "b"
    assert fused[0]["rrf_score"] == pytest.approx(round(2 / (RRF_K + 2), 6))
    assert {r["chunk_id"] for r in fused} == {"a", "b", "c"}


def test_rrf_tronque_a_n_final():
    chunks = [{"chunk_id": str(i), "chunk": make_chunk(str(i))} for i in range(10)]
    assert len(reciprocal_rank_fusion(chunks, [], n_final=4)) == 4


def test_boost_document_precedent_reordonne():
    meme_doc = make_ranked(make_chunk("x", document_number="94-14"), score=0.50)
    autre = make_ranked(make_chunk("y", document_number="76-18"), score=0.55)
    ranked = apply_prior_document_boost([autre, meme_doc], {("circulaire", "94-14")})
    assert ranked[0]["chunk_id"] == "x"
    assert ranked[0]["rerank_score"] == pytest.approx(0.50 + BOOST_PRIOR_DOCUMENT)
    assert ranked[0]["prior_boost_applied"] is True


def test_boost_document_precedent_sans_reference_ne_change_rien():
    ranked = [make_ranked(make_chunk("x"))]
    assert apply_prior_document_boost(ranked, None) is ranked


def test_build_context_numerote_les_sources():
    ranked = [make_ranked(make_chunk("a", text="Texte A")), make_ranked(make_chunk("b", text="Texte B"))]
    ctx = build_context(ranked)
    assert "[Source 1] circulaire — 94-14 — Article 16\nTexte A" in ctx
    assert "[Source 2]" in ctx


def test_format_sources():
    src = format_sources([make_ranked(make_chunk("a", text="x" * 500), score=0.8)])
    assert src == [{
        "rank": 1, "chunk_id": "a", "rrf_score": 0.03, "rerank_score": 0.8,
        "type": "circulaire", "number": "94-14", "article": "Article 16",
        "breadcrumb": "", "extrait": "x" * 300,
    }]


def test_renvois_detectes_dans_les_ranked_chunks():
    """Régression : les ranked_chunks ({'chunk': SimpleChunk}) n'étaient jamais analysés."""
    ranked = [make_ranked(make_chunk(text="Conformément à l'article 12 de la loi n°76-18"))]
    assert extract_cross_references(ranked) == [{"article": "12", "type": "loi", "number": "76-18"}]


def test_renvoi_vers_un_decret_normalise_sans_accent():
    ranked = [make_ranked(make_chunk(text="prévues par l'Article 25\ndu décret n° 77-608"))]
    assert extract_cross_references(ranked) == [{"article": "25", "type": "decret", "number": "77-608"}]


def test_renvoi_interne_au_meme_texte():
    ranked = [make_ranked(make_chunk(text="conformément à l'article 3 ci-dessus", document_number="2007-04"))]
    assert extract_cross_references(ranked) == [{"article": "3", "type": "circulaire", "number": "2007-04"}]


def test_mention_d_un_texte_sans_article_ignoree():
    ranked = [make_ranked(make_chunk(text="Les dispositions de la loi n°76-18 restent applicables."))]
    assert extract_cross_references(ranked) == []


class FausseCollection:
    """Doublure de collection ChromaDB : get(where=...) sur des métadonnées réelles."""
    def __init__(self, entrees):
        self.entrees, self.filtres = entrees, []

    def get(self, where, include):
        self.filtres.append(where)
        conds = where["$and"] if "$and" in where else [where]
        ok = [e for e in self.entrees if all(e[1].get(k) == v for c in conds for k, v in c.items())]
        return {"ids": [e[0] for e in ok], "documents": [e[2] for e in ok], "metadatas": [e[1] for e in ok]}


def _meta(numero, article, type_="loi"):
    return {"chunk_id": f"{numero}-{article}", "document_number": numero, "document_type": type_,
            "article_title": article}


def test_fetch_trouve_l_article_cite_par_les_vraies_metadonnees():
    col = FausseCollection([
        ("76-18-Article 1", _meta("76-18", "Article 1"), "Art. 1"),
        ("76-18-Article 12", _meta("76-18", "Article 12"), "Texte de l'article 12"),
        ("76-18-Article 120", _meta("76-18", "Article 120"), "Pas celui-ci"),
    ])
    ajout = fetch_chunks_by_reference([{"article": "12", "type": "loi", "number": "76-18"}], set(), col)
    assert [a["chunk"].text for a in ajout] == ["Texte de l'article 12"]
    assert ajout[0]["cross_referenced"] and ajout[0]["rerank_score"] == 0.0
    assert col.filtres == [{"$and": [{"document_number": "76-18"}, {"document_type": "loi"}]}]


def test_fetch_ignore_les_passages_deja_presents_et_plafonne():
    col = FausseCollection([(f"76-18-Article {n}", _meta("76-18", f"Article {n}"), f"art {n}") for n in (1, 2, 3)])
    refs = [{"article": str(n), "type": "loi", "number": "76-18"} for n in (1, 2, 3)]
    ajout = fetch_chunks_by_reference(refs, {"76-18-Article 1"}, col, max_chunks=1)
    assert [a["chunk_id"] for a in ajout] == ["76-18-Article 2"]


def test_extract_cross_references_sur_texte_brut():
    refs = extract_cross_references([{"text": "Conformément à l'article 12 de la loi n°76-18"}])
    assert {"article": "12", "type": "loi", "number": "76-18"} in refs
