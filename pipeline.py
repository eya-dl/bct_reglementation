
import hashlib
import os

import memory
import telemetry
from config import CACHE_ENABLED, LLM_MODELS, MAX_QUESTION_CHARS, PICKLE_PATH, PROMPT_VERSION
from retriever import load_resources
from nodes import inject_resources, set_cache_namespace
from graph import build_bct_graph
from state import initial_state
import logging

logger = logging.getLogger(__name__)



logger.info("⏳ Chargement des ressources RAG...")
_model, _reranker, _collection, _bm25, _children = load_resources()
inject_resources(_model, _reranker, _collection, _bm25, _children)
logger.info("✅ Ressources chargées.")

logger.info("⏳ Construction du graphe LangGraph...")
_graph = build_bct_graph()
logger.info("✅ Graphe compilé.")


def _cache_namespace() -> str:
    """Empreinte corpus + modèle de rédaction + prompts : un changement invalide le cache."""
    try:
        st = os.stat(PICKLE_PATH)
        corpus = f"{st.st_size}-{int(st.st_mtime)}"
    except OSError:
        corpus = "corpus-inconnu"
    return hashlib.sha256(f"{corpus}|{LLM_MODELS[0]}|{PROMPT_VERSION}".encode()).hexdigest()[:16]


set_cache_namespace(_cache_namespace())
CACHEABLE_INTENTS = ("reglementaire_precis", "notion_generale")



def ask_bct(question: str, conversation_history: list = None, user_profile: dict | None = None) -> dict:
    """
    Point d'entrée principal du pipeline agentique BCT.

    Args:
        question              : question de l'utilisateur en français
        conversation_history  : historique [{"role": "user"/"assistant", "content": "..."}]
        user_profile          : {"profil": ..., "niveau": ...} (personnalisation, voir memory.py)

    Returns:
        {
          "final_answer":  str,
          "sources":       list[dict],
          "intent":        str,
          "retry_count":   int,
          "replan_count":  int,
          "cache_hit":     bool,   # réponse réutilisée sans appel LLM de rédaction
          "answer_validated": bool, # toutes les sous-réponses ont passé les deux contrôleurs
          "metrics":       dict,   # voir telemetry.RunMetrics.summary()
        }
    """
    question = (question or "").strip()
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Question trop longue ({len(question)} caractères, maximum {MAX_QUESTION_CHARS}).")

    with telemetry.run() as mesures:
        state = _graph.invoke(initial_state(question, conversation_history or [], user_profile))

    # Seules les réponses validées par les contrôleurs sont mises en cache
    if (CACHE_ENABLED and state.get("cache_key") and not state.get("cache_hit")
            and state.get("answer_validated") and state.get("intent") in CACHEABLE_INTENTS
            and state.get("final_answer")):
        try:
            memory.get_store().cache_put(state["cache_key"], question, state["final_answer"],
                                         state.get("sources") or [], state["intent"])
        except Exception as e:
            logger.warning(f"Cache : écriture impossible ({e})")

    return {
        "final_answer": state.get("final_answer", ""),
        "sources":      state.get("sources", []),
        "intent":       state.get("intent", ""),
        "retry_count":  state.get("retry_count", 0),
        "replan_count": state.get("replan_count", 0),
        "cache_hit":    bool(state.get("cache_hit")),
        "answer_validated": bool(state.get("answer_validated")),
        "metrics":     mesures.summary(),   # appels LLM, tokens, temps par étape
    }


# ══════════════════════════════════════════════════════════════════════════════
#  MODE INTERACTIF (test en ligne de commande)
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("━" * 80)
    print("  PIPELINE AGENTIQUE BCT — LangGraph + Hybrid RAG")
    print("  Tape 'quit' pour quitter")
    print("━" * 80)

    while True:
        try:
            question = input("\n❓ Question : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAu revoir.")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        result = ask_bct(question)

        print("\n" + "═" * 80)
        print("💬 RÉPONSE FINALE")
        print("─" * 80)
        print(result["final_answer"])
        print("═" * 80)

        if result["sources"]:
            print("\n📚 Sources retenues :")
            for s in result["sources"]:
                print(
                    f"  [{s['rank']}] rerank={s['rerank_score']:.4f} | "
                    f"{s['type']} {s['number']} — {s['article'] or s['breadcrumb'][:55]}"
                )

        print(
            f"\n  ℹ️  intent={result['intent']} | "
            f"retries={result['retry_count']} | replans={result['replan_count']}"
        )


if __name__ == "__main__":
    main()