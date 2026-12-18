
import os
import re
import pickle
import unicodedata
from collections import defaultdict
from config import CROSS_REF_PATTERNS, RETRIEVER_DEVICE, RETRIEVER_HALF


from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb


from config import (
    BGE_PREFIX, PICKLE_PATH, CHROMA_PATH, COLLECTION, MD_FOLDER,
    RRF_K, N_CANDIDATES, N_RERANK, N_RESULTS,
    BOOST_NUMBER_MATCH, BOOST_TITLE_MATCH, BOOST_NUMBER_IN_TEXT,
    EMBED_MODEL, RERANKER_MODEL, RERANKER_MAX_LEN, STOPWORDS_FR,BOOST_PRIOR_DOCUMENT,
)


from chunk import chunk_all_documents
import logging

logger = logging.getLogger(__name__)

NUM_PATTERN = re.compile(r"\d{1,4}[-/]\d{1,4}|\d+")


def normalize(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))



def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", normalize(text))
    return [t for t in tokens if t not in STOPWORDS_FR]




def extract_numbers(text: str) -> set[str]:
    return set(NUM_PATTERN.findall(text.lower()))




def number_variants(num: str) -> set[str]:
    variants = {num}
    if "-" in num or "/" in num:
        sep = "-" if "-" in num else "/"
        parts = num.split(sep)
        variants.add("".join(parts))
        variants.update(parts)
    return variants



class SimpleChunk:
    def __init__(self, text: str, meta: dict):
        self.text            = text
        self.chunk_id        = meta.get("chunk_id", "")
        self.document_type   = meta.get("document_type", "")
        self.document_number = meta.get("document_number", "")
        self.document_title  = meta.get("document_title", "")
        self.breadcrumb      = meta.get("breadcrumb", "")
        self.article_title   = meta.get("article_title", "")
        self.level           = meta.get("level", "")
        self.chunk_type      = meta.get("chunk_type", "")
        self.parent_id       = meta.get("parent_id", "")




def _meta_to_chunk(text: str, meta: dict) -> SimpleChunk:
    return SimpleChunk(text, meta)



def build_bm25_text(chunk) -> str:
    parts = [
        chunk.document_type   or "",
        chunk.document_number or "",
        chunk.article_title   or "",
        chunk.breadcrumb      or "",
        chunk.text            or "",
    ]
    extra = []
    if chunk.document_number:
        for num in extract_numbers(chunk.document_number):
            extra.extend(number_variants(num))
    return " ".join(parts) + (" " + " ".join(extra) if extra else "")




def compute_boost(q_tokens: list, q_nums: set, chunk) -> float:
    boost = 0.0
    if q_nums and chunk.document_number:
        c_variants = set()
        for n in extract_numbers(chunk.document_number):
            c_variants.update(number_variants(n))
        q_variants = set()
        for n in q_nums:
            q_variants.update(number_variants(n))
        if q_variants & c_variants:
            boost += BOOST_NUMBER_MATCH
        elif q_nums & extract_numbers(chunk.text or ""):
            boost += BOOST_NUMBER_IN_TEXT
    if chunk.article_title:
        if set(tokenize(chunk.article_title)) & set(q_tokens):
            boost += BOOST_TITLE_MATCH
    return boost



def load_or_build_bm25(children: list):
    """Charge le BM25 depuis le cache pickle ou le reconstruit."""
    from rank_bm25 import BM25Okapi
    if os.path.exists(PICKLE_PATH):
        logger.info("  Chargement BM25 depuis cache...")
        with open(PICKLE_PATH, "rb") as f:
            data = pickle.load(f)
        return data["bm25"], data["children"]
    logger.info("  Construction BM25...")
    corpus    = [build_bm25_text(c) for c in children]
    tokenized = [tokenize(t) for t in corpus]
    bm25      = BM25Okapi(tokenized, k1=1.5, b=0.5)
    with open(PICKLE_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "children": children}, f)
    logger.info(f"  BM25 construit sur {len(children)} chunks")
    return bm25, children




def _model_kwargs() -> dict:
    """Demi-précision sur GPU : mémoire divisée par deux, laisse la place au LLM local."""
    import torch
    on_gpu = RETRIEVER_DEVICE != "cpu" and torch.cuda.is_available()
    if RETRIEVER_HALF and on_gpu:
        return {"torch_dtype": torch.float16}
    return {}


def load_resources() -> tuple:
   
    logger.info("  Chargement BGE-M3...")
    embed_model = SentenceTransformer(EMBED_MODEL, device=RETRIEVER_DEVICE, model_kwargs=_model_kwargs())


    logger.info("  Chargement CrossEncoder (reranker)...")
    reranker = CrossEncoder(RERANKER_MODEL, max_length=RERANKER_MAX_LEN, device=RETRIEVER_DEVICE,
                            model_kwargs=_model_kwargs())


    logger.info("  Connexion ChromaDB...")
    client     = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(COLLECTION)
    logger.info(f"  Collection : {collection.count()} chunks")


    logger.info("  Chargement chunks...")
    _, children = chunk_all_documents(MD_FOLDER)
    bm25, children = load_or_build_bm25(children)


    return embed_model, reranker, collection, bm25, children




#  RECHERCHE SÉMANTIQUE


def semantic_search(
    query:      str,
    model,
    collection,
    n:          int = N_CANDIDATES,
) -> list[dict]:
    """Recherche par embeddings BGE-M3 dans ChromaDB."""
    emb = model.encode(BGE_PREFIX + query, normalize_embeddings=True)
    res = collection.query(
        query_embeddings=[emb.tolist()],
        n_results=n,
        include=["documents", "metadatas", "distances"]
    )
    results = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append({
            "chunk_id": meta.get("chunk_id", ""),
            "score":    round(1 - dist, 4),
            "chunk":    _meta_to_chunk(doc, meta),
        })
    return results




#  RECHERCHE BM25


def bm25_search(
    query:    str,
    bm25,
    children: list,
    n:        int = N_CANDIDATES,
) -> list[dict]:
    """Recherche lexicale BM25 avec boosts sur numéros et titres d'articles."""
    q_tokens = tokenize(query)
    q_nums   = extract_numbers(query)
    scores   = bm25.get_scores(q_tokens)


    results = []
    for idx, chunk in enumerate(children):
        raw   = float(scores[idx])
        boost = compute_boost(q_tokens, q_nums, chunk)
        results.append({
            "chunk_id": chunk.chunk_id,
            "score":    round(raw + boost, 4),
            "raw":      round(raw, 4),
            "boost":    round(boost, 4),
            "chunk":    chunk,
        })


    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:n]






#  FUSION RRF


def rrf_score(rank: int, k: int = RRF_K) -> float:
    return 1.0 / (k + rank)




def reciprocal_rank_fusion(
    sem_results:  list[dict],
    bm25_results: list[dict],
    n_final:      int = N_RERANK,
    extra_lists:  tuple = (),
) -> list[dict]:
    """Fusion RRF des classements BM25 et sémantique (et de classements supplémentaires)."""
    rrf_scores: dict[str, float]  = defaultdict(float)
    chunks_map: dict[str, object] = {}

    for results in extra_lists:
        for rank, r in enumerate(results, start=1):
            rrf_scores[r["chunk_id"]] += rrf_score(rank)
            chunks_map.setdefault(r["chunk_id"], r["chunk"])


    for rank, r in enumerate(bm25_results, start=1):
        cid = r["chunk_id"]
        rrf_scores[cid] += rrf_score(rank)
        chunks_map[cid]  = r["chunk"]


    for rank, r in enumerate(sem_results, start=1):
        cid = r["chunk_id"]
        rrf_scores[cid] += rrf_score(rank)
        if cid not in chunks_map:
            chunks_map[cid] = r["chunk"]


    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)


    return [
        {
            "chunk_id":  cid,
            "rrf_score": round(rrf_scores[cid], 6),
            "chunk":     chunks_map[cid],
        }
        for cid in sorted_ids[:n_final]
    ]




def rerank(
    query:      str,
    candidates: list[dict],
    reranker:   CrossEncoder,
    top_n:      int = N_RESULTS,
) -> list[dict]:
    """
    Re-score les candidats RRF avec le cross-encoder BGE.
    Retourne les top_n chunks triés par rerank_score décroissant.
    """
    if not candidates:
        return []
    pairs  = [(query, r["chunk"].text) for r in candidates]
    scores = reranker.predict(pairs)
    for r, s in zip(candidates, scores):
        r["rerank_score"] = round(float(s), 4)
    ranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_n]





def build_context(ranked: list[dict]) -> str:
    """Formate les chunks retenus en contexte lisible pour le LLM générateur."""
    parts = []
    for i, r in enumerate(ranked, 1):
        c   = r["chunk"]
        ref = " — ".join(filter(None, [
            c.document_type,
            c.document_number,
            c.article_title or c.breadcrumb,
        ]))
        parts.append(f"[Source {i}] {ref}\n{c.text.strip()}")
    return "\n\n" + ("\n\n---\n\n").join(parts) + "\n"





def apply_prior_document_boost(
    ranked:          list[dict],
    prior_doc_refs:  set[tuple[str, str]] | None,
    boost:           float = BOOST_PRIOR_DOCUMENT,
) -> list[dict]:
   
    if not prior_doc_refs:
        return ranked


    for r in ranked:
        c = r["chunk"]
        key = (c.document_type, c.document_number)
        if key in prior_doc_refs:
            r["rerank_score"] = round(r["rerank_score"] + boost, 4)
            r["prior_boost_applied"] = True



    return sorted(ranked, key=lambda x: x["rerank_score"], reverse=True)



def run_retrieval(
    query:           str,
    model,
    reranker,
    collection,
    bm25,
    children:        list,
    prior_doc_refs:  set[tuple[str, str]] | None = None,
    extra_queries:   list[str] | None = None,
    rerank_query:    str | None = None,
) -> tuple[list[dict], str]:
    """
    Recherche hybride. `extra_queries` : formulations supplémentaires (ex. la question
    d'origine en plus de sa réécriture) dont les résultats entrent dans la fusion RRF.
    `rerank_query` : formulation utilisée par le reranker (défaut : `query`).
    """
    sem_results  = semantic_search(query, model, collection, n=N_CANDIDATES)
    bm25_results = bm25_search(query, bm25, children, n=N_CANDIDATES)
    extra_lists  = []
    for q in extra_queries or []:
        if q and q.strip() != query.strip():
            extra_lists += [semantic_search(q, model, collection, n=N_CANDIDATES),
                            bm25_search(q, bm25, children, n=N_CANDIDATES)]
    fused        = reciprocal_rank_fusion(sem_results, bm25_results, n_final=N_RERANK,
                                          extra_lists=tuple(extra_lists))
    ranked       = rerank(rerank_query or query, fused, reranker, top_n=N_RERANK)  # top_n élargi avant boost
    ranked       = apply_prior_document_boost(ranked, prior_doc_refs)
    ranked       = ranked[:N_RESULTS]  # troncature finale après boost
    context      = build_context(ranked)
    return ranked, context


def format_sources(ranked: list[dict]) -> list[dict]:
   
    return [
        {
            "rank":         i + 1,
            "chunk_id":     r["chunk_id"],
            "rrf_score":    r.get("rrf_score", 0),
            "rerank_score": r["rerank_score"],
            "type":         r["chunk"].document_type,
            "number":       r["chunk"].document_number,
            "article":      r["chunk"].article_title,
            "breadcrumb":   r["chunk"].breadcrumb,
            "extrait":      r["chunk"].text[:300],
        }
        for i, r in enumerate(ranked)
    ]




def _normalize_doc_type(raw: str | None) -> str | None:
    """« Décret » → « decret » : les métadonnées du corpus sont sans accent."""
    if not raw:
        return None
    text = unicodedata.normalize("NFKD", raw)
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def _chunk_of(entry):
    """Accepte une entrée de ranked_chunks ({"chunk": SimpleChunk}), un SimpleChunk ou un dict brut."""
    if isinstance(entry, dict) and "chunk" in entry:
        return entry["chunk"]
    return entry


def extract_cross_references(chunks: list) -> list[dict]:
    """
    Détecte les renvois explicites vers un article d'un autre texte (« article 5 de la
    loi n°76-18 ») ou du même texte (« conformément à l'article 12 »).
    Retourne [{"article": "5", "type": "loi", "number": "76-18"}, ...] sans doublon.
    Les mentions d'un texte sans article (« la loi n°76-18 ») sont ignorées : trop
    vagues pour désigner un passage précis.
    """
    references, seen = [], set()
    for entry in chunks:
        chunk = _chunk_of(entry)
        if isinstance(chunk, dict):
            text, own_type, own_number = chunk.get("text", "") or chunk.get("document", ""), None, None
        else:
            text = getattr(chunk, "text", "") or ""
            own_type = getattr(chunk, "document_type", None)
            own_number = getattr(chunk, "document_number", None)

        explicit_spans = []   # « article 12 de la loi … » : pas un renvoi interne
        for pattern in CROSS_REF_PATTERNS:
            for match in pattern.finditer(text):
                groups = match.groups()
                if len(groups) == 3:        # article + texte cité
                    explicit_spans.append(match.span())
                    ref = {"article": groups[0], "type": _normalize_doc_type(groups[1]), "number": groups[2]}
                elif len(groups) == 1 and own_number:   # renvoi interne au même texte
                    if any(start <= match.start(1) < end for start, end in explicit_spans):
                        continue
                    ref = {"article": groups[0], "type": own_type, "number": own_number}
                else:
                    continue
                key = (ref["type"], ref["number"], ref["article"])
                if key not in seen:
                    seen.add(key)
                    references.append(ref)
    return references


def fetch_chunks_by_reference(references: list[dict], existing_ids: set, collection,
                              max_chunks: int = 2) -> list[dict]:
    """
    Va chercher dans ChromaDB les articles cités qui ne sont pas déjà dans le contexte.
    Filtre sur les vraies métadonnées (document_number, document_type), puis sur le
    numéro d'article dans article_title (« Article 5 », « Article 5 (nouveau) »…).
    Retourne des entrées au format de ranked_chunks, marquées cross_referenced=True.
    """
    added: list[dict] = []
    for ref in references:
        if len(added) >= max_chunks:
            break
        if not ref.get("number") or not ref.get("article"):
            continue
        where = {"document_number": ref["number"]}
        if ref.get("type"):
            where = {"$and": [where, {"document_type": ref["type"]}]}
        try:
            res = collection.get(where=where, include=["documents", "metadatas"])
        except Exception as e:
            logger.info(f"   ⚠️ Erreur lookup cross-référence {ref} : {e}")
            continue
        article_re = re.compile(rf"^\s*article\s+{re.escape(ref['article'])}\b", re.IGNORECASE)
        for doc, meta, chunk_id in zip(res.get("documents") or [], res.get("metadatas") or [], res.get("ids") or []):
            if chunk_id in existing_ids or not article_re.match(meta.get("article_title") or ""):
                continue
            added.append({"chunk_id": chunk_id, "chunk": _meta_to_chunk(doc, meta),
                          "rerank_score": 0.0, "rrf_score": 0.0, "cross_referenced": True})
            existing_ids.add(chunk_id)
            break   # un passage par article cité suffit
    return added
