"""
Configuration commune des tests.

Aucun test n'appelle de LLM ni ne charge de modèle : les appels OpenRouter sont
bloqués, et les tests du graphe remplacent LLM et recherche par des doublures.
"""
import os

import pytest

# config.py exige au moins une clé OpenRouter : une clé factice suffit pour les tests.
os.environ.setdefault("OPENROUTER_API_KEY", "sk-test-factice")

import tools  # noqa: E402  (doit être importé après la variable d'environnement)
from retriever import SimpleChunk  # noqa: E402

CHAT_REEL = tools._chat   # la vraie fonction, pour les tests qui simulent le client OpenAI


@pytest.fixture(autouse=True)
def bloque_appels_llm(monkeypatch):
    """Garantit qu'aucun test n'envoie de requête réseau au LLM."""
    def _interdit(*args, **kwargs):
        raise AssertionError("Appel LLM réel interdit dans les tests : utiliser une doublure")
    monkeypatch.setattr(tools, "_chat", _interdit)


@pytest.fixture(autouse=True)
def memoire_temporaire(monkeypatch, tmp_path):
    """Chaque test a sa propre base mémoire (jamais data/bct_memory.db)."""
    import memory
    store = memory.MemoryStore(tmp_path / "memoire_test.db")
    monkeypatch.setattr(memory, "_store", store)
    return store


def make_chunk(chunk_id="c1", text="texte", document_type="circulaire",
               document_number="94-14", article_title="Article 16", breadcrumb=""):
    """Fabrique un chunk au format retourné par ChromaDB/retriever."""
    return SimpleChunk(text, {
        "chunk_id": chunk_id,
        "document_type": document_type,
        "document_number": document_number,
        "article_title": article_title,
        "breadcrumb": breadcrumb,
    })


def make_ranked(chunk, score=0.9, rrf=0.03):
    """Fabrique une entrée de ranked_chunks telle que produite par run_retrieval()."""
    return {"chunk_id": chunk.chunk_id, "chunk": chunk, "rerank_score": score, "rrf_score": rrf}
