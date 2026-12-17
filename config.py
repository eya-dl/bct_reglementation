"""
config.py — Constantes et paramètres globaux du pipeline agentique BCT
=======================================================================
Seul fichier à modifier pour changer les paramètres du système.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import re
import logging

load_dotenv()

# ── Journalisation ────────────────────────────────────────────────────────────
# Niveau réglable par la variable d'environnement LOG_LEVEL (DEBUG, INFO, WARNING…)
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(message)s",
)
logger = logging.getLogger("config")
# Bibliothèques trop bavardes au niveau INFO (chargement des modèles, chaque requête HTTP)
for _lib in ("sentence_transformers", "httpx", "httpcore", "chromadb", "openai"):
    logging.getLogger(_lib).setLevel(logging.WARNING)

# ── Chemins ───────────────────────────────────────────────────────────────────
PICKLE_PATH  = "bm25_store.pkl"
CHROMA_PATH  = "./chroma_db"
COLLECTION   = "reglementation_bct"
MD_FOLDER    = Path("pdf_chunks")

# ── Retrieval ─────────────────────────────────────────────────────────────────
BGE_PREFIX   = "Represent this sentence for searching relevant passages: "
RRF_K        = 60
N_CANDIDATES = 20   # candidats par moteur avant fusion RRF
N_RERANK     = 15   # chunks envoyés au cross-encoder après RRF
N_RESULTS    = 5    # résultats finaux retenus

# ── Boosts BM25 ───────────────────────────────────────────────────────────────
BOOST_NUMBER_MATCH   = 6.0
BOOST_TITLE_MATCH    = 2.5
BOOST_NUMBER_IN_TEXT = 3.0

# ── Modèles ───────────────────────────────────────────────────────────────────
EMBED_MODEL    = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKER_MAX_LEN = 512

# ── LLM : OpenRouter (multi-clés, multi-modèles) ─────────────────────────────
LLM_PROVIDER = "openrouter"

def _load_keys(prefix: str, max_n: int = 20) -> list[str]:
    """Charge PREFIX, PREFIX_1 .. PREFIX_n ; supprime vides, guillemets et doublons."""
    raw = [os.getenv(prefix)] + [os.getenv(f"{prefix}_{i}") for i in range(1, max_n + 1)]
    seen, out = set(), []
    for k in raw:
        k = (k or "").strip().strip('"').strip("'")
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out

# Accepte OPENROUTER_API_KEY (ancienne clé unique) ET OPENROUTER_API_KEY_1 .. _20
OPENROUTER_API_KEYS = _load_keys("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEYS:
    raise RuntimeError("Aucune clé OpenRouter trouvée (OPENROUTER_API_KEY ou OPENROUTER_API_KEY_1, _2, ...).")

# Modèle principal + modèles de secours (séparés par des virgules).
# Pour du gratuit, les noms finissent par ":free" — vérifiez-les avec check_openrouter.py
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip()
_fallbacks = [m.strip() for m in os.getenv("OPENROUTER_FALLBACK_MODELS", "").split(",") if m.strip()]
OPENROUTER_MODELS = [OPENROUTER_MODEL] + [m for m in _fallbacks if m != OPENROUTER_MODEL]

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Les modèles "reasoning" (gpt-oss, deepseek-r1...) consomment des tokens pour réfléchir :
# un max_tokens trop bas donne des réponses vides.
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_TIMEOUT    = float(os.getenv("LLM_TIMEOUT", "60"))

logger.info(f" {len(OPENROUTER_API_KEYS)} clé(s) OpenRouter chargée(s).")
logger.info(f" Modèles (ordre d'essai) : {', '.join(OPENROUTER_MODELS)}")

# ── Pipeline agentique ────────────────────────────────────────────────────────
MAX_RETRIES  = 2    # max tentatives retrieval si hallucination détectée
MAX_REPLANS  = 2    # max replanifications si réponse non pertinente
CONTEXT_LIMIT = 4000  # chars max du contexte envoyé aux graders

# ── Stopwords français ────────────────────────────────────────────────────────
STOPWORDS_FR = {
    "le","la","les","de","du","des","un","une","et","ou","en","dans",
    "pour","par","sur","avec","sans","ce","cette","ces","cet","qui","que",
    "au","aux","d","l","n","ne","pas","plus","moins","etre","est","sont",
    "a","dont","comme","donc","il","elle","ils","elles","leur","leurs",
    "tout","toute","tous","toutes","afin","ainsi","lors","doit","doivent",
    "peut","peuvent","soit","sa","son","ses","se","s","y","on","ni","etant",
    "ete","fait","faite","selon","entre","vers","chez","depuis","avant",
    "apres","sous","celui","celle","ceux","celles"
}

# ── Réponses statiques ────────────────────────────────────────────────────────
HORS_SCOPE_REPONSE = (
    "Cet assistant est dédié à la réglementation des changes de la Banque Centrale "
    "de Tunisie. Il peut répondre aux questions relatives aux transferts, comptes en "
    "devises, investissements étrangers, change manuel, importation/exportation de "
    "moyens de paiement, etc. Votre question semble en dehors de ce périmètre."
)

NOTION_GENERALE_DISCLAIMER = (
    "\n\n*Remarque : cette explication est une notion générale et ne provient pas "
    "d'un texte réglementaire BCT spécifique. Pour toute démarche officielle, "
    "consultez les textes réglementaires applicables.*"
)

SALUTATION_REPONSE = (
    "Bonjour. Je suis l'assistant réglementaire de la Banque Centrale de Tunisie. "
    "Je suis à votre disposition pour répondre à vos questions sur la réglementation "
    "des changes : transferts, comptes en devises, investissements, change manuel, "
    "bureaux de change, emprunts extérieurs, etc. Comment puis-je vous aider ?"
)

# ── Prompt système LLM générateur ─────────────────────────────────────────────
SYSTEM_PROMPT = """Tu es un assistant expert en réglementation des changes de la Banque Centrale de Tunisie (BCT).
Lorsqu'une définition réglementaire est présente dans le contexte :

- reproduis la définition le plus fidèlement possible ;
- n'introduis pas de nouveaux concepts juridiques ;
- ne remplace pas les termes réglementaires par des synonymes ;
- distingue clairement le texte réglementaire de l'explication.

Règles obligatoires :
N'écris jamais "Source", "Source 1", "texte fourni", "extrait", "document fourni"
ou toute mention visible des sources dans la réponse finale.
N'écris jamais "je ne trouve pas" ou toute formulation qui montre un échec de recherche.
Réponds uniquement à partir du contexte, ne combine pas les règles de catégories différentes.



Rédige comme une note réglementaire :
- pas de langage conversationnel,
- pas d'excuses,
- pas de phrases du type "selon les sources fournies".

La réponse doit être autonome et directement présentable à un client final.
Sois précis, structuré, professionnel et concis. Réponds en français."""

# Limite de sécurité pour éviter une décomposition excessive (ex: question mal formée)
MAX_SUBQUESTIONS = 5
BOOST_PRIOR_DOCUMENT = 0.15  # boost du rerank_score pour les chunks du même document que la sous-question précédente


CROSS_REF_PATTERNS = [
    # "article 12 de la loi n°76-18" / "article 12 de la circulaire n°2020-01"
    re.compile(r"article\s+(\d+)\s+(?:de\s+la\s+|du\s+)(loi|décret|circulaire)\s*(?:n°|no|numéro)?\s*([\d\-/]+)", re.IGNORECASE),
    # "loi n°76-18" / "circulaire n°2020-01" (référence sans article précis)
    re.compile(r"(loi|décret|circulaire)\s*n°\s*([\d\-/]+)", re.IGNORECASE),
    # "conformément à l'article 12" (référence interne au même texte)
    re.compile(r"(?:conformément à|voir|selon)\s+l['’]article\s+(\d+)", re.IGNORECASE),
]