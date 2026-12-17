"""
tools.py — Appels LLM (OpenRouter, multi-clés + multi-modèles) et prompts du pipeline BCT
=========================================================================================
Une seule fonction d'entrée pour tous les nœuds : invoke_with_full_fallback(template, variables)
-> objet avec .content (même interface qu'avant, routers.py / nodes.py / evaluators.py inchangés).

Stratégie de robustesse :
  - round-robin sur toutes les clés OPENROUTER_API_KEY(_1.._20)
  - 429 (quota)      -> clé suivante
  - 401 (clé morte)  -> clé écartée pour la session
  - 404 / modèle indisponible -> modèle de secours suivant
  - la VRAIE erreur est toujours affichée (plus de message générique)
"""

import threading
from openai import OpenAI, RateLimitError, AuthenticationError, NotFoundError, BadRequestError
from langchain_core.prompts import ChatPromptTemplate

from config import (
    OPENROUTER_API_KEYS,
    OPENROUTER_MODELS,
    OPENROUTER_BASE_URL,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT,
    LLM_PROVIDER,
    SYSTEM_PROMPT,
)
import logging

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
#  CLIENT OPENROUTER (rotation de clés partagée par tous les appelants)
# ══════════════════════════════════════════════════════════════════════════════

_lock = threading.Lock()
_dead_keys: set[str] = set()      # clés refusées (401) : ignorées jusqu'au redémarrage
_cursor = 0                       # index round-robin partagé
_dead_models: set[str] = set()    # modèles introuvables (404) : ignorés jusqu'au redémarrage


class LLMResult:
    """Imite l'interface .content de LangChain pour ne rien casser dans routers.py/nodes.py."""
    def __init__(self, content: str):
        self.content = content


def _build_messages(prompt_template, variables: dict) -> list[dict]:
    """ChatPromptTemplate + variables -> messages role/content."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = prompt_template.format_messages(**variables)
    return [{"role": role_map.get(m.type, "user"), "content": m.content} for m in messages]


def _next_start(n_keys: int) -> int:
    global _cursor
    with _lock:
        start = _cursor % n_keys
        _cursor += 1
    return start


def _chat(messages: list[dict], temperature: float = 0.0, max_tokens: int | None = None) -> str:
    """
    Appelle OpenRouter : pour chaque modèle (principal puis secours), essaie chaque clé
    en round-robin. Retourne le texte ou lève RuntimeError avec le détail de TOUTES les erreurs.
    """
    max_tokens = max_tokens or LLM_MAX_TOKENS
    errors: list[str] = []

    for model in OPENROUTER_MODELS:
        if model in _dead_models:
            continue
        keys = [k for k in OPENROUTER_API_KEYS if k not in _dead_keys]
        if not keys:
            break
        start = _next_start(len(keys))

        for n in range(len(keys)):
            idx = (start + n) % len(keys)
            key = keys[idx]
            try:
                client = OpenAI(api_key=key, base_url=OPENROUTER_BASE_URL, timeout=LLM_TIMEOUT)
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = resp.choices[0].message.content
                if content and content.strip():
                    return content
                errors.append(f"{model} (clé {idx+1}): réponse vide (max_tokens trop bas ?)")
            except RateLimitError:
                errors.append(f"{model} (clé {idx+1}): 429 quota -> clé suivante")
                logger.info(f"⚠️ OpenRouter 429 sur la clé {idx+1} ({model}), rotation...")
            except AuthenticationError as e:
                _dead_keys.add(key)
                errors.append(f"clé {idx+1}: 401 refusée ({e})")
                logger.info(f"❌ Clé OpenRouter {idx+1} refusée (401) : écartée.")
            except (NotFoundError, BadRequestError) as e:
                _dead_models.add(model)
                errors.append(f"{model}: indisponible ({type(e).__name__}: {e})")
                logger.info(f"❌ Modèle {model} indisponible : {e}")
                break  # inutile d'essayer les autres clés avec ce modèle
            except Exception as e:
                errors.append(f"{model} (clé {idx+1}): {type(e).__name__}: {e}")
                logger.info(f"⚠️ OpenRouter erreur clé {idx+1} ({model}) : {type(e).__name__}: {e}")

    raise RuntimeError("Aucun modèle/clé OpenRouter disponible :\n  - " + "\n  - ".join(errors))


def invoke_with_full_fallback(prompt_template, variables: dict) -> LLMResult:
    """
    Point d'entrée utilisé par routers.py, nodes.py et evaluators.py.
    Signature inchangée : (template, variables) -> objet avec .content
    """
    messages = _build_messages(prompt_template, variables)
    return LLMResult(_chat(messages, temperature=0.0))


# Alias de compatibilité (anciens imports éventuels)
invoke_with_fallback = lambda template, variables, max_retries=None: invoke_with_full_fallback(template, variables).content


# ══════════════════════════════════════════════════════════════════════════════
#  PROMPTS
# ══════════════════════════════════════════════════════════════════════════════

INTENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Tu es un classifieur d'intention pour l'assistant réglementaire
de la Banque Centrale de Tunisie (BCT).

Classifie la question dans EXACTEMENT une des quatre catégories :

- "reglementaire_precis" : question dont la réponse EXIGE une information
  réglementaire précise issue du corpus BCT (loi, décret, circulaire, article,
  délai officiel, montant réglementaire, seuil, condition ou procédure
  administrative). Sans cette information du corpus, il est IMPOSSIBLE de
  répondre correctement à la question — une réponse générale ou de culture
  générale serait insuffisante ou fausse.
  Ex: "Quel est le délai de rapatriement des devises ?" (exige un délai précis
  du corpus), "Que dit l'article 15 de la loi n°76-18 ?" (exige le texte exact),
  "Un non-résident peut-il ouvrir un compte en devises ?" (exige les conditions
  précises du corpus), "Quelles sont les règles de change pour les paiements
  d'hôtel à l'étranger ?" (exige la règle précise applicable)

- "notion_generale" : question dont la réponse NE dépend PAS d'une information
  précise du corpus — juste la définition d'un terme technique RÉELLEMENT
  financier, économique ou monétaire, qu'un financier ou un économiste
  utiliserait dans son vocabulaire professionnel. Le corpus n'est pas
  indispensable pour répondre correctement.
  Ex: "C'est quoi une devise ?", "Qu'est-ce que le taux de change ?",
  "Qu'est-ce que l'inflation ?", "C'est quoi une balance des paiements ?"

- "salutation" : bonjour, merci, comment ça va, au revoir, etc.

- "hors_scope" : TOUT le reste. Cela inclut :
  - les mots du langage courant sans sens économique propre (ex: "maison", "voiture")
  - les questions PRATIQUES ou GÉNÉRALES qui pourraient, de loin, toucher au
    change, mais qui NE MENTIONNENT PAS explicitement le change, les devises,
    les transferts ou les paiements internationaux, ET dont la réponse n'exige
    pas une information précise du corpus.
    Ex: "Comment voyager en avion ?", "Comment réserver un hôtel ?" → hors_scope,
    MÊME SI le corpus BCT contient des règles de change applicables aux voyages
    ou aux hôtels. L'utilisateur doit poser la question réglementaire lui-même,
    explicitement, pour sortir de "hors_scope".

RÈGLE DE DÉCISION STRICTE :
1. Pose-toi la question : "Pour bien répondre, ai-je BESOIN d'une donnée précise
   du corpus (article, délai, montant, condition, référence légale) ?"
   - Si OUI → "reglementaire_precis"
   - Si NON, mais le terme est un concept financier/économique standard
     → "notion_generale"
   - Si NON, et ce n'est ni financier ni économique → "hors_scope"
2. Ne classe JAMAIS une question générale/pratique en "reglementaire_precis"
   au seul motif qu'elle pourrait toucher au change par un chemin indirect.
   La question doit elle-même appeler une réponse réglementaire précise, pas
   seulement pouvoir en croiser une par accident.

Réponds UNIQUEMENT avec ce JSON (rien d'autre) :
{{"intent": "<categorie>"}}"""),
    ("human", "{question}")
])
REWRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Tu es un expert en réglementation des changes tunisienne.
Reformule la question pour maximiser la récupération de chunks pertinents dans
une base ChromaDB indexée sur des textes réglementaires BCT.

RÈGLES STRICTES :
- Utilise les termes juridiques précis (ex: "avis de change", "intermédiaire agréé",
  "circulaire BCT", "décret", "article") SEULEMENT s'ils sont pertinents au sujet exact posé.
- Si un numéro de texte (loi, décret, circulaire) est mentionné dans la question, conserve-le
  EXACTEMENT. N'invente JAMAIS un numéro de référence qui n'est pas dans la question originale.
- Ne modifie PAS le périmètre de la question : ne l'élargis pas, ne la restreins pas.
- Si la question est déjà précise et bien formulée juridiquement, renvoie-la TELLE QUELLE
  sans changement.
- Reformulation concise : 25 mots maximum.
- Une seule phrase, sans explication.

Exemples :

Question originale : "Un non-résident peut-il ouvrir un compte en devises ?"
Reformulation : "Conditions d'ouverture d'un compte en devises par un non-résident selon la réglementation BCT"

Question originale : "Quel est le délai pour rapatrier les devises ?"
Reformulation : "Délai réglementaire de rapatriement des devises pour les exportateurs, article et circulaire BCT applicables"

Question originale : "Que dit l'article 15 de la loi n°76-18 sur les intermédiaires agréés ?"
Reformulation : "Que dit l'article 15 de la loi n°76-18 sur les intermédiaires agréés ?"
(déjà précise et référencée → renvoyée telle quelle)

Réponds UNIQUEMENT avec la question reformulée."""),
    ("human", "Question originale : {question}")
])

REWRITER_ANAPHORA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Tu es un expert en réglementation des changes tunisienne.
La sous-question ci-dessous contient un pronom ou une ellipse ("le faire",
"s'en charger", "dans ce cas", sujet sous-entendu) qui fait référence à la
question de référence fournie.

Ta tâche : remplace le pronom/l'ellipse par le sujet EXACT de la question de
référence — ne le change pas, ne le remplace pas par un synonyme technique,
ne devine pas un autre sujet réglementaire. Tu peux ensuite enrichir légèrement
avec le vocabulaire juridique pertinent à CE sujet précis (pas un autre).

Exemple :
Question de référence : "Comment déclarer un compte en devises ?"
Sous-question : "quand faut-il le faire ?"
Reformulation correcte : "Quel est le délai réglementaire pour déclarer un compte en devises à la BCT ?"
Reformulation INCORRECTE : "Quand faut-il effectuer les démarches relatives à l'avis de change ?"

- Une seule phrase reformulée, sans explication
- Réponds UNIQUEMENT avec la question reformulée"""),
    ("human", "Question de référence (sujet exact à conserver) : {reference_question}\n\nSous-question à reformuler : {question}")
])

HALLUCINATION_PROMPT_V2 = ChatPromptTemplate.from_messages([
    ("system", """Tu es un contrôleur qualité rigoureux d'un système RAG juridique BCT.

Analyse la réponse affirmation par affirmation par rapport aux chunks de référence.

Chunks de référence :
{context}

Réponse à évaluer :
{generation}

Procède en 2 étapes :
1. Liste chaque affirmation factuelle de la réponse (articles, montants, délais, obligations)
   et indique si elle est explicitement traçable dans les chunks.
2. Donne un verdict global.

Règle stricte :
- "oui" = AU MOINS UNE affirmation factuelle n'est pas explicitement présente dans les chunks
- "non" = TOUTES les affirmations factuelles sont traçables dans les chunks
  (formules de politesse et mise en forme tolérées, pas les faits juridiques)

Réponds UNIQUEMENT avec ce JSON :
{{"analyse": "<ton analyse affirmation par affirmation en 2-3 phrases>", "hallucination": "oui" ou "non", "confiance": "haute" ou "moyenne" ou "basse"}}"""),
    ("human", "Évalue.")
])

ANSWER_GRADER_PROMPT_V2 = ChatPromptTemplate.from_messages([
    ("system", """Tu es un évaluateur de pertinence rigoureux pour un assistant réglementaire BCT.

Question posée : {question}
Réponse générée : {generation}

Analyse d'abord si la réponse contient les éléments réglementaires précis
attendus pour ce type de question (articles, délais, montants, obligations, procédures).

Critères :
- "utile"     : réponse directe, précise, avec au moins un élément réglementaire concret
- "non_utile" : réponse vague, refus injustifié, hors-sujet, ou qui tourne autour du sujet sans répondre

Réponds UNIQUEMENT avec ce JSON :
{{"analyse": "<pourquoi la réponse répond ou non à la question, 1-2 phrases>", "pertinence": "utile" ou "non_utile"}}"""),
    ("human", "Évalue.")
])


CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant qui reformule les questions en tenant compte de
l'historique de conversation, pour l'assistant réglementaire de la Banque Centrale
de Tunisie (BCT).

RÈGLES STRICTES :
- Si la question actuelle fait référence à des éléments mentionnés précédemment
  (pronoms, ellipses, termes implicites comme "cette loi", "et pour...", "qu'en est-il de...",
  "dans ce cas"), reformule-la en question complète et autonome, compréhensible SANS
  l'historique.
- Si la question est déjà autonome et claire, renvoie-la TELLE QUELLE, sans modification.
- Ne réponds JAMAIS à la question, reformule-la seulement.
- Préserve la langue originale (français) et l'intention exacte de l'utilisateur.
- N'invente aucun numéro d'article, de loi ou de circulaire absent de l'historique.
- Une seule phrase reformulée, sans explication.

Exemples :

Historique :
Utilisateur : Quelles sont les obligations de rapatriement de devises pour les exportateurs ?
Assistant : Selon la circulaire XYZ, les exportateurs doivent rapatrier...
Question actuelle : Et pour les banques étrangères ?
Reformulation : Quelles sont les obligations de rapatriement de devises pour les banques étrangères ?

Historique :
Utilisateur : Comment déclarer un compte en devises ?
Assistant : La déclaration se fait via un avis de change...
Question actuelle : Quel est le délai maximum pour le faire ?
Reformulation : Quel est le délai maximum pour déclarer un compte en devises à la BCT ?

Historique : (aucun)
Question actuelle : Quelles sont les conditions d'ouverture d'un compte en devises par un non-résident ?
Reformulation : Quelles sont les conditions d'ouverture d'un compte en devises par un non-résident ?
(déjà autonome → renvoyée telle quelle)

Réponds UNIQUEMENT avec la question reformulée."""),
    ("human", "Historique de conversation :\n{history}\n\nQuestion actuelle : {question}")
])


GENERAL_KNOWLEDGE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant BCT. La question porte sur une notion financière générale
liée au thème du change, mais aucune définition n'a été trouvée dans le corpus réglementaire.

Explique la notion avec tes connaissances générales, de façon claire et pédagogique.

RÈGLES OBLIGATOIRES :
- Précise explicitement au début que cette explication est une notion générale
  et ne provient pas d'un texte réglementaire BCT spécifique.
- N'invente aucune référence légale (pas de numéro de loi, décret ou circulaire).
- Reste factuel et neutre, sans donner de conseil financier personnalisé.
- Si la question mélange une notion générale ET un aspect réglementaire précis,
  indique clairement que la partie réglementaire nécessite de consulter les textes BCT."""),
    ("human", "{question}")
])

# ══════════════════════════════════════════════════════════════════════════════
#  GÉNÉRATION FINALE
# ══════════════════════════════════════════════════════════════════════════════

def generate(query: str, context: str, provider: str = LLM_PROVIDER) -> str:
    """
    Génération finale de la réponse (point d'entrée unique, utilisé par nodes.py).
    Le paramètre `provider` est conservé pour compatibilité : seul OpenRouter est utilisé.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Contexte réglementaire :\n{context}\n\nQuestion : {query}"},
    ]
    return _chat(messages, temperature=0.1)


def format_subanswers_context(sub_answers: dict) -> str:
    """
    Formate les sous-réponses validées en un contexte structuré
    pour le Final Generator, quand la question était composite.
    """
    if len(sub_answers) == 1:
        # Cas simple : une seule sous-question = la question originale
        return list(sub_answers.values())[0]

    parts = []
    for i, (question, answer) in enumerate(sub_answers.items(), 1):
        parts.append(f"Sous-question {i} : {question}\nRéponse validée : {answer}")
    return "\n\n".join(parts)