"""
Le graphe LangGraph complet, avec LLM et recherche remplacés par des doublures.
Vérifie le câblage, les boucles et l'état transmis de bout en bout.
"""
import pytest

import nodes
from config import HORS_SCOPE_REPONSE, MAX_RETRIES, NOTION_GENERALE_DISCLAIMER, SALUTATION_REPONSE
from graph import build_bct_graph
from state import BCTState, initial_state
from tests.conftest import make_chunk, make_ranked
from tools import LLMResult


class Faux:
    """Doublures configurables pour un scénario, avec journal des appels."""

    def __init__(self, monkeypatch, intent="reglementaire_precis", hallucination="non", pertinence="utile"):
        self.appels = []
        self.hallucination = hallucination
        self.pertinence = pertinence
        monkeypatch.setattr(nodes.intent_router, "classify", lambda q: self._log("intent", q) or intent)
        monkeypatch.setattr(nodes, "invoke_with_full_fallback", self.llm)
        monkeypatch.setattr(nodes, "generate", lambda query, context, provider=None: f"Réponse à : {query}")
        monkeypatch.setattr(nodes, "run_retrieval", self.recherche)
        monkeypatch.setattr(nodes.hallucination_grader, "grade", lambda **k: self._log("halluc") or self.hallucination)
        monkeypatch.setattr(nodes.answer_grader, "grade", lambda **k: self._log("pertinence") or self.pertinence)

    def _log(self, nom, *args):
        self.appels.append(nom)

    def llm(self, template, variables):
        self._log("llm")
        if "history" in variables:                       # contextualisation
            return LLMResult("Quel est le montant de l'allocation touristique pour un mineur ?")
        return LLMResult(variables.get("question", ""))  # réécriture / connaissance générale

    def recherche(self, query, *args, prior_doc_refs=None):
        self._log("recherche")
        n = self.appels.count("recherche")
        ranked = [make_ranked(make_chunk(f"c{n}", text=f"Passage {n}", document_number=f"94-{n}"))]
        return ranked, f"[Source 1] passage {n}"


@pytest.fixture
def graphe():
    return build_bct_graph()


def run(graphe, question, historique=None):
    return graphe.invoke(initial_state(question, historique or []))


def test_initial_state_declare_tous_les_champs():
    """Régression : un champ absent de BCTState est supprimé silencieusement par LangGraph."""
    assert set(initial_state("q", [])) == set(BCTState.__annotations__)


def test_salutation_sans_recherche(graphe, monkeypatch):
    faux = Faux(monkeypatch, intent="salutation")
    out = run(graphe, "Bonjour !")
    assert out["final_answer"] == SALUTATION_REPONSE
    assert "recherche" not in faux.appels


def test_hors_scope(graphe, monkeypatch):
    Faux(monkeypatch, intent="hors_scope")
    out = run(graphe, "Quelle est la recette du couscous ?")
    assert out["final_answer"] == HORS_SCOPE_REPONSE
    assert out["sources"] == []


def test_question_simple_renvoie_reponse_et_sources(graphe, monkeypatch):
    """Régression du bug 'sources jamais affichées' (collected_sources perdu)."""
    Faux(monkeypatch)
    out = run(graphe, "Quel est le délai de rapatriement des recettes d'exportation ?")
    assert out["final_answer"].startswith("Réponse à :")
    assert len(out["sources"]) == 1
    assert out["sources"][0]["number"] == "94-1"


def test_question_composite_traite_chaque_sous_question(graphe, monkeypatch):
    faux = Faux(monkeypatch)
    out = run(graphe, "Quel est le montant de l'allocation touristique et quelles sont les conditions pour l'obtenir ?")
    assert faux.appels.count("recherche") == 2
    assert len(out["sub_answers"]) == 2
    assert [s["number"] for s in out["sources"]] == ["94-1", "94-2"]
    assert "Sous-question 1" in out["final_answer"] and "Sous-question 2" in out["final_answer"]


def test_hallucination_persistante_limite_les_essais(graphe, monkeypatch):
    faux = Faux(monkeypatch, hallucination="oui")
    out = run(graphe, "Quel est le délai de rapatriement des recettes d'exportation ?")
    assert faux.appels.count("recherche") == MAX_RETRIES
    assert out["final_answer"]               # sortie forcée, mais une réponse est rendue
    assert len(out["sources"]) == 1


def test_notion_generale_bascule_sur_les_connaissances_generales(graphe, monkeypatch):
    Faux(monkeypatch, intent="notion_generale", hallucination="oui")
    out = run(graphe, "Qu'est-ce qu'un taux de change ?")
    assert out["final_answer"].endswith(NOTION_GENERALE_DISCLAIMER)


def test_question_de_suivi_est_contextualisee(graphe, monkeypatch):
    Faux(monkeypatch)
    historique = [
        {"role": "user", "content": "Quel est le montant de l'allocation touristique ?"},
        {"role": "assistant", "content": "6000 dinars par an."},
    ]
    out = run(graphe, "Et pour un mineur ?", historique)
    assert "mineur" in out["final_answer"] and "allocation touristique" in out["final_answer"]
