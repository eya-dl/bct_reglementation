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
        monkeypatch.setattr(nodes, "generate", lambda query, context, **k: f"Réponse à : {query}")
        monkeypatch.setattr(nodes, "run_retrieval", self.recherche)
        monkeypatch.setattr(nodes.hallucination_grader, "grade_with_analysis",
                            lambda **k: self._log("halluc") or (self.hallucination, "diagnostic du contrôleur"))
        monkeypatch.setattr(nodes.answer_grader, "grade", lambda **k: self._log("pertinence") or self.pertinence)

    def _log(self, nom, *args):
        self.appels.append(nom)

    def llm(self, template, variables, **options):
        self._log("llm")
        if "history" in variables:                       # contextualisation
            return LLMResult("Quel est le montant de l'allocation touristique pour un mineur ?")
        return LLMResult(variables.get("question", ""))  # réécriture / connaissance générale

    def recherche(self, query, *args, prior_doc_refs=None, **options):
        self.options_recherche = options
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
    redactions = []
    monkeypatch.setattr(nodes, "generate", lambda query, context, **k: redactions.append(k) or "réponse")
    out = run(graphe, "Quel est le délai de rapatriement des recettes d'exportation ?")
    # Une seule recherche : relancer la même recherche redonnait les mêmes passages
    assert faux.appels.count("recherche") == 1
    assert faux.appels.count("halluc") == MAX_RETRIES
    # Puis une rédaction corrigée, guidée par le diagnostic du contrôleur
    assert "feedback" not in redactions[0]
    assert redactions[1]["feedback"] == "diagnostic du contrôleur"
    assert out["final_answer"]               # sortie forcée, mais une réponse est rendue
    assert out["answer_validated"] is False
    assert len(out["sources"]) == 1


def test_consigne_de_correction_dans_le_prompt(monkeypatch):
    import tools
    recu = []
    monkeypatch.setattr(tools, "_chat", lambda messages, **k: recu.append(messages) or "ok")
    tools.generate("question", "contexte", feedback="le montant de 5 000 D est absent")
    assert "le montant de 5 000 D est absent" in recu[0][1]["content"]
    tools.generate("question", "contexte")
    assert "rejetée" not in recu[1][1]["content"]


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


def test_telemetrie_mesure_les_etapes(graphe, monkeypatch):
    """Les mesures doivent traverser LangGraph (contextvars) : une entrée par nœud exécuté."""
    import telemetry
    Faux(monkeypatch)
    with telemetry.run() as mesures:
        run(graphe, "Quel est le délai de rapatriement des recettes d'exportation ?")
        telemetry.record_llm("modele-test", 100, 20, 0.5)
    resume = mesures.summary()
    assert resume["passages_par_etape"]["hybrid_retriever"] == 1
    assert resume["passages_par_etape"]["final_output"] == 1
    assert resume["appels_llm"] == 1 and resume["tokens_entree"] == 100
    assert mesures.total_seconds > 0


def test_telemetrie_compte_les_echecs_des_graders(monkeypatch):
    import evaluators
    import telemetry
    monkeypatch.setattr(evaluators, "invoke_with_full_fallback", lambda *a, **k: LLMResult("pas du json"))
    with telemetry.run() as mesures:
        evaluators.hallucination_grader.grade("contexte", "réponse")
    assert mesures.summary()["evenements"] == {
        "hallucination_json_invalide": 2, "hallucination_failsafe": 1,
    }


def test_controleurs_en_parallele_un_seul_appel_de_pertinence(graphe, monkeypatch):
    """PARALLEL_GRADERS : la pertinence est évaluée une fois, pendant le contrôle d'hallucination."""
    monkeypatch.setattr(nodes, "PARALLEL_GRADERS", True)
    faux = Faux(monkeypatch)
    out = run(graphe, "Quel est le délai de rapatriement ?")
    assert out["final_answer"]
    assert faux.appels.count("halluc") == 1
    assert faux.appels.count("pertinence") == 1


def test_controleurs_en_sequence(graphe, monkeypatch):
    monkeypatch.setattr(nodes, "PARALLEL_GRADERS", False)
    faux = Faux(monkeypatch)
    run(graphe, "Quel est le délai de rapatriement ?")
    assert faux.appels.count("pertinence") == 1
    assert faux.appels.index("halluc") < faux.appels.index("pertinence")


@pytest.mark.parametrize("parallele", [True, False])
def test_replan_compte_identique_en_parallele_ou_non(graphe, monkeypatch, parallele):
    """Le pré-calcul de la pertinence ne doit pas changer le nombre de replans."""
    monkeypatch.setattr(nodes, "PARALLEL_GRADERS", parallele)
    faux = Faux(monkeypatch, pertinence="non_utile")
    run(graphe, "Quel est le délai de rapatriement ?")
    from config import MAX_REPLANS
    assert faux.appels.count("recherche") == MAX_REPLANS + 1


# ── Mémoire : cache des réponses et personnalisation ─────────────────────────

def test_reponse_en_cache_court_circuite_le_graphe(graphe, monkeypatch, memoire_temporaire):
    import memory
    faux = Faux(monkeypatch)
    profil = {"profil": "entreprise", "niveau": "concis"}
    cle = memory.cache_key("Quel est le délai de rapatriement ?", profil, nodes._cache_namespace)
    memoire_temporaire.cache_put(cle, "q", "10 jours (cache).", [{"number": "94-14"}], "reglementaire_precis")

    out = graphe.invoke(initial_state("quel est le DELAI de rapatriement", [], profil))
    assert out["cache_hit"] and out["final_answer"] == "10 jours (cache)."
    assert out["sources"] == [{"number": "94-14"}] and out["intent"] == "reglementaire_precis"
    assert faux.appels == []                         # ni intention, ni recherche, ni LLM

    autre_profil = graphe.invoke(initial_state("quel est le DELAI de rapatriement", [], {"profil": "banque"}))
    assert not autre_profil["cache_hit"]


def test_reponse_validee_marquee(graphe, monkeypatch):
    Faux(monkeypatch)
    assert run(graphe, "Quel est le délai de rapatriement ?")["answer_validated"] is True


def test_sortie_forcee_jamais_validee(graphe, monkeypatch):
    """Une réponse non validée (retries épuisés) ne doit pas être mise en cache."""
    Faux(monkeypatch, hallucination="oui")
    assert run(graphe, "Quel est le délai de rapatriement ?")["answer_validated"] is False


def test_profil_transmis_au_redacteur(graphe, monkeypatch):
    Faux(monkeypatch)
    recu = {}
    monkeypatch.setattr(nodes, "generate", lambda query, context, **k: recu.update(k) or "réponse")
    graphe.invoke(initial_state("Quel est le délai ?", [], {"profil": "banque", "niveau": "detaille"}))
    assert recu["profile"] == {"profil": "banque", "niveau": "detaille"}


def test_consignes_de_profil():
    from tools import profile_instructions
    assert profile_instructions({}) == ""
    assert profile_instructions({"profil": "non_precise", "niveau": "standard"}) == ""
    texte = profile_instructions({"profil": "banque", "niveau": "concis"})
    assert "intermédiaire agréé" in texte and "courte" in texte and "ne change jamais les règles" in texte


def test_article_cite_ajoute_au_contexte_du_redacteur(graphe, monkeypatch):
    """Un renvoi explicite fait entrer l'article cité dans le contexte envoyé au LLM."""
    faux = Faux(monkeypatch)
    renvoi = make_ranked(make_chunk("c1", text="Sanctions prévues à l'article 35 de la loi n°76-18."))
    monkeypatch.setattr(nodes, "run_retrieval", lambda *a, **k: (faux._log("recherche") or [renvoi], "ctx"))
    cite = make_ranked(make_chunk("loi-35", text="Emprisonnement d'un mois à cinq ans.",
                                  document_type="loi", document_number="76-18", article_title="Article 35"))
    monkeypatch.setattr(nodes, "fetch_chunks_by_reference", lambda refs, ids, col, max_chunks: [cite])
    contextes = []
    monkeypatch.setattr(nodes, "generate", lambda query, context, **k: contextes.append(context) or "réponse")

    out = run(graphe, "Quelles sanctions ?")
    assert "Emprisonnement d'un mois à cinq ans." in contextes[0]
    assert [s["chunk_id"] for s in out["sources"]] == ["c1", "loi-35"]


@pytest.mark.parametrize("double", [True, False])
def test_recherche_avec_la_question_d_origine_en_plus(graphe, monkeypatch, double):
    monkeypatch.setattr(nodes, "DUAL_QUERY_RETRIEVAL", double)
    faux = Faux(monkeypatch)
    monkeypatch.setattr(faux, "llm", lambda template, variables, **o: LLMResult("requête réécrite"))
    monkeypatch.setattr(nodes, "invoke_with_full_fallback", faux.llm)
    run(graphe, "Quel est le délai ?")
    attendu = {"extra_queries": ["Quel est le délai ?"], "rerank_query": "Quel est le délai ?"} if double else {}
    assert faux.options_recherche == attendu


def test_fusion_rrf_avec_classements_supplementaires():
    from retriever import reciprocal_rank_fusion
    a, b, c = (make_chunk(x) for x in "abc")
    r = lambda *chunks: [{"chunk_id": ch.chunk_id, "chunk": ch} for ch in chunks]
    fused = reciprocal_rank_fusion(r(a), r(a), extra_lists=(r(c, b),))   # a: 2 listes, c puis b: 1
    assert [f["chunk_id"] for f in fused] == ["a", "c", "b"]


def test_premier_passage_sans_reecriture_llm(graphe, monkeypatch):
    monkeypatch.setattr(nodes, "REWRITE_FIRST_PASS", False)
    faux = Faux(monkeypatch)
    out = run(graphe, "Quel est le délai de rapatriement ?")
    assert out["final_answer"] and "llm" not in faux.appels      # aucun appel de réécriture


def test_replan_reecrit_la_requete(graphe, monkeypatch):
    monkeypatch.setattr(nodes, "REWRITE_FIRST_PASS", False)
    faux = Faux(monkeypatch, pertinence="non_utile")
    run(graphe, "Quel est le délai de rapatriement ?")
    from config import MAX_REPLANS
    assert faux.appels.count("llm") == MAX_REPLANS               # une réécriture par replan
