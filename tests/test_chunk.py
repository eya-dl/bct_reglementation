"""Découpage du corpus en chunks."""
import pytest

from chunk import DOCUMENT_PATTERNS, chunk_all_documents, extract_document_number, strip_md
from config import MD_FOLDER

# Nombre de chunks dont le texte d'origine n'est pas identifié (mesuré le 2026-12-17).
# Ce seuil ne doit qu'être abaissé : une hausse signale une régression du découpage.
MAX_CHUNKS_INCONNUS = 82


@pytest.mark.parametrize("titre, numero", [
    ("CIRCULAIRE N° 94-14 DU 13 AVRIL 1994", "94-14"),
    ("LOI N° 76-18 DU 21 JANVIER 1976", "76-18"),
    ("DECRET N°77-608 du 27 juillet 1977", "77-608"),
    ("AVIS DE CHANGE", ""),
])
def test_extract_document_number(titre, numero):
    assert extract_document_number(titre) == numero


def test_strip_md():
    assert strip_md("## **Titre important**") == "Titre important"


@pytest.fixture(scope="module")
def enfants():
    _, children = chunk_all_documents(MD_FOLDER)
    return children


@pytest.mark.corpus
def test_corpus_produit_des_chunks(enfants):
    assert len(enfants) > 1000


@pytest.mark.corpus
def test_identifiants_uniques(enfants):
    ids = [c.chunk_id for c in enfants]
    assert len(ids) == len(set(ids))


@pytest.mark.corpus
def test_types_de_documents_connus(enfants):
    assert {c.document_type for c in enfants} <= set(DOCUMENT_PATTERNS) | {"inconnu"}


@pytest.mark.corpus
def test_pas_de_hausse_des_chunks_inconnus(enfants):
    inconnus = sum(c.document_type == "inconnu" for c in enfants)
    assert inconnus <= MAX_CHUNKS_INCONNUS
