"""Routage conditionnel du graphe et contrôleurs (graders), LLM simulé."""
import json

import pytest

import evaluators
import routers
from config import MAX_REPLANS, MAX_RETRIES
from tools import LLMResult


def llm_repond(monkeypatch, module, *contenus):
    """Fait répondre invoke_with_full_fallback avec les contenus donnés, dans l'ordre."""
    reponses = iter(contenus)
    monkeypatch.setattr(module, "invoke_with_full_fallback", lambda *a, **k: LLMResult(next(reponses)))


# ── route_intent ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("intent, suivant", [
    ("reglementaire_precis", "query_rewriter"),
    ("notion_generale", "query_rewriter"),
    ("salutation", "salutation"),
    ("hors_scope", "hors_scope"),
    (None, "hors_scope"),
])
def test_route_intent(intent, suivant):
    assert routers.route_intent({"intent": intent}) == suivant


# ── route_hallucination ───────────────────────────────────────────────────────

def test_pas_d_hallucination_va_au_controle_de_pertinence():
    assert routers.route_hallucination({"hallucination_score": "non"}) == "answer_grader"


def test_hallucination_relance_la_recherche_tant_qu_il_reste_des_essais():
    state = {"hallucination_score": "oui", "retry_count": MAX_RETRIES - 1}
    assert routers.route_hallucination(state) == "hybrid_retriever"


def test_hallucination_essais_epuises_question_precise_sort():
    state = {"hallucination_score": "oui", "retry_count": MAX_RETRIES, "intent": "reglementaire_precis"}
    assert routers.route_hallucination(state) == "final_output"


def test_hallucination_essais_epuises_notion_generale_bascule():
    state = {"hallucination_score": "oui", "retry_count": MAX_RETRIES, "intent": "notion_generale"}
    assert routers.route_hallucination(state) == "general_knowledge_generator"


# ── route_answer ──────────────────────────────────────────────────────────────

def test_reponse_utile_est_stockee():
    assert routers.route_answer({"answer_score": "utile"}) == "store_sub_answer"


def test_reponse_non_utile_replanifie():
    assert routers.route_answer({"answer_score": "non_utile", "replan_count": 0}) == "query_rewriter"


def test_reponse_non_utile_replans_epuises():
    base = {"answer_score": "non_utile", "replan_count": MAX_REPLANS}
    assert routers.route_answer({**base, "intent": "reglementaire_precis"}) == "final_output"
    assert routers.route_answer({**base, "intent": "notion_generale"}) == "general_knowledge_generator"


def test_boucle_des_sous_questions():
    state = {"sub_questions": ["q1", "q2"], "current_sub_index": 1}
    assert routers.route_after_store_sub_answer(state) == "select_current_subquestion"
    state["current_sub_index"] = 2
    assert routers.route_after_store_sub_answer(state) == "final_output"


# ── IntentRouter ──────────────────────────────────────────────────────────────

def test_intent_router_lit_le_json(monkeypatch):
    llm_repond(monkeypatch, routers, json.dumps({"intent": "salutation"}))
    assert routers.intent_router.classify("Bonjour") == "salutation"


@pytest.mark.parametrize("contenu", ["pas du json", json.dumps({"intent": "inventé"})])
def test_intent_router_reponse_invalide_donne_hors_scope(monkeypatch, contenu):
    llm_repond(monkeypatch, routers, contenu)
    assert routers.intent_router.classify("?") == "hors_scope"


# ── Graders ───────────────────────────────────────────────────────────────────

def test_hallucination_grader_verdict_valide(monkeypatch):
    llm_repond(monkeypatch, evaluators, json.dumps({"hallucination": "non"}))
    assert evaluators.hallucination_grader.grade("contexte", "réponse") == "non"


def test_hallucination_grader_reessaie_puis_reussit(monkeypatch):
    llm_repond(monkeypatch, evaluators, "", json.dumps({"hallucination": "non"}))
    assert evaluators.hallucination_grader.grade("contexte", "réponse") == "non"


def test_hallucination_grader_echec_suppose_une_hallucination(monkeypatch):
    llm_repond(monkeypatch, evaluators, "", "toujours pas du json")
    assert evaluators.hallucination_grader.grade("contexte", "réponse") == "oui"


def test_answer_grader_verdict_valide(monkeypatch):
    llm_repond(monkeypatch, evaluators, json.dumps({"pertinence": "utile"}))
    assert evaluators.answer_grader.grade("question", "réponse") == "utile"


def test_answer_grader_echec_suppose_non_utile(monkeypatch):
    llm_repond(monkeypatch, evaluators, json.dumps({"pertinence": "peut-être"}), "")
    assert evaluators.answer_grader.grade("question", "réponse") == "non_utile"
