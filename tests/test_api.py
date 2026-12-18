"""
API REST (api.py) : authentification, isolement des utilisateurs, question/réponse.
Le pipeline est remplacé par une doublure : aucun modèle chargé, aucun appel LLM.
"""
import time

import pytest
from fastapi.testclient import TestClient

import api


class FauxPipeline:
    def __init__(self):
        self.appels = []
        self.erreur = None

    def __call__(self, question, conversation_history=None, user_profile=None):
        self.appels.append({"question": question, "historique": conversation_history, "profil": user_profile})
        if self.erreur:
            raise self.erreur
        return {
            "final_answer": f"Réponse à : {question}",
            "sources": [{"rank": 1, "rerank_score": 0.9, "type": "circulaire", "number": "94-14",
                         "article": "Article 10 bis", "breadcrumb": "", "extrait": "Texte de l'article"}],
            "intent": "reglementaire_precis",
            "answer_validated": True,
            "cache_hit": False,
        }


@pytest.fixture
def pipeline():
    return FauxPipeline()


@pytest.fixture
def client(pipeline, memoire_temporaire):
    api.app.dependency_overrides[api.get_asker] = lambda: pipeline
    api.app.dependency_overrides[api.store] = lambda: memoire_temporaire
    yield TestClient(api.app)          # sans « with » : pas de préchargement du pipeline
    api.app.dependency_overrides.clear()


def inscrire(client, username="alice", password="motdepasse-solide"):
    r = client.post("/api/auth/register", json={"username": username, "password": password})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


# ── Service ───────────────────────────────────────────────────────────────────

def test_health_public(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_options_liste_profils_et_niveaux(client):
    data = client.get("/api/options").json()
    assert "particulier" in data["profils"] and "concis" in data["niveaux"]


# ── Authentification ─────────────────────────────────────────────────────────

def test_inscription_puis_connexion(client):
    inscrire(client)
    r = client.post("/api/auth/login", json={"username": "alice", "password": "motdepasse-solide"})
    assert r.status_code == 200 and r.json()["username"] == "alice"


def test_connexion_refusee_message_generique(client):
    inscrire(client)
    r = client.post("/api/auth/login", json={"username": "alice", "password": "mauvais-mdp"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Identifiant ou mot de passe incorrect."


def test_inscription_invalide(client):
    r = client.post("/api/auth/register", json={"username": "a", "password": "court"})
    assert r.status_code == 400


@pytest.mark.parametrize("entete", [None, "Bearer n-importe-quoi", "Bearer abc.def"])
def test_routes_protegees_sans_jeton_valide(client, entete):
    headers = {"Authorization": entete} if entete else {}
    assert client.get("/api/me", headers=headers).status_code == 401
    assert client.post("/api/ask", json={"question": "x"}, headers=headers).status_code == 401


def test_jeton_falsifie_refuse(client):
    jeton = inscrire(client)["Authorization"].split()[1]
    corps, signature = jeton.split(".")
    falsifie = api._b64(api._unb64(corps).replace(b'"usr":"alice"', b'"usr":"admin"')) + "." + signature
    assert client.get("/api/me", headers={"Authorization": f"Bearer {falsifie}"}).status_code == 401


def test_jeton_expire_refuse():
    jeton = api.create_token({"id": 1, "username": "alice"}, now=time.time() - 10 * 24 * 3600)
    assert api.read_token(jeton) is None


# ── Profil ───────────────────────────────────────────────────────────────────

def test_profil_par_defaut_puis_modifie(client):
    h = inscrire(client)
    assert client.get("/api/me", headers=h).json()["profile"] == {"profil": "non_precise", "niveau": "standard"}
    r = client.put("/api/me/profile", json={"profil": "banque", "niveau": "concis"}, headers=h)
    assert r.status_code == 200
    assert client.get("/api/me", headers=h).json()["profile"]["profil"] == "banque"


def test_profil_inconnu_refuse(client):
    h = inscrire(client)
    assert client.put("/api/me/profile", json={"profil": "pirate", "niveau": "concis"}, headers=h).status_code == 422


# ── Questions et conversations ───────────────────────────────────────────────

def test_question_cree_une_conversation_et_renvoie_les_sources(client, pipeline):
    h = inscrire(client)
    r = client.post("/api/ask", json={"question": "Montant de l'allocation touristique ?"}, headers=h)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["answer"] == "Réponse à : Montant de l'allocation touristique ?"
    assert data["validated"] is True and data["intent"] == "reglementaire_precis"
    assert data["sources"] == [{"type": "circulaire", "number": "94-14", "article": "Article 10 bis",
                                "extrait": "Texte de l'article"}]   # sans scores internes
    conversations = client.get("/api/conversations", headers=h).json()
    assert [c["id"] for c in conversations] == [data["conversation_id"]]
    messages = client.get(f"/api/conversations/{data['conversation_id']}", headers=h).json()
    assert [m["role"] for m in messages] == ["user", "assistant"]


def test_question_de_suivi_transmet_l_historique_et_le_profil(client, pipeline):
    h = inscrire(client)
    client.put("/api/me/profile", json={"profil": "particulier", "niveau": "detaille"}, headers=h)
    cid = client.post("/api/ask", json={"question": "Allocation touristique ?"}, headers=h).json()["conversation_id"]
    client.post("/api/ask", json={"question": "Et pour un enfant ?", "conversation_id": cid}, headers=h)
    dernier = pipeline.appels[-1]
    assert [m["role"] for m in dernier["historique"]] == ["user", "assistant"]
    assert dernier["profil"] == {"profil": "particulier", "niveau": "detaille"}


def test_un_utilisateur_ne_voit_pas_les_conversations_d_un_autre(client):
    h_alice = inscrire(client, "alice")
    h_bob = inscrire(client, "bob")
    cid = client.post("/api/ask", json={"question": "Question d'Alice"}, headers=h_alice).json()["conversation_id"]
    assert client.get(f"/api/conversations/{cid}", headers=h_bob).status_code == 404
    assert client.post("/api/ask", json={"question": "x", "conversation_id": cid}, headers=h_bob).status_code == 404
    assert client.get("/api/conversations", headers=h_bob).json() == []


def test_suppression_du_compte_efface_tout_et_invalide_le_jeton(client, memoire_temporaire):
    h = inscrire(client)
    client.post("/api/ask", json={"question": "Q"}, headers=h)
    assert client.delete("/api/me", headers=h).status_code == 204
    assert client.get("/api/me", headers=h).status_code == 401          # jeton encore signé, compte disparu
    assert client.post("/api/auth/login", json={"username": "alice", "password": "motdepasse-solide"}).status_code == 401


def test_suppression_d_une_conversation(client):
    h = inscrire(client)
    cid = client.post("/api/ask", json={"question": "Q"}, headers=h).json()["conversation_id"]
    assert client.delete(f"/api/conversations/{cid}", headers=h).status_code == 204
    assert client.get("/api/conversations", headers=h).json() == []


@pytest.mark.parametrize("question", ["", "x" * (api.MAX_QUESTION_CHARS + 1)])
def test_question_vide_ou_trop_longue_refusee(client, pipeline, question):
    h = inscrire(client)
    assert client.post("/api/ask", json={"question": question}, headers=h).status_code == 422
    assert pipeline.appels == []


def test_quota_horaire(client, pipeline, monkeypatch):
    monkeypatch.setattr(api, "QUESTIONS_PER_HOUR", 2)
    h = inscrire(client)
    codes = [client.post("/api/ask", json={"question": f"Q{i}"}, headers=h).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    assert len(pipeline.appels) == 2


def test_panne_du_pipeline_message_generique(client, pipeline):
    pipeline.erreur = RuntimeError("clé OpenRouter sk-or-secret expirée")
    h = inscrire(client)
    r = client.post("/api/ask", json={"question": "Q"}, headers=h)
    assert r.status_code == 503
    assert "sk-or" not in r.text and r.json()["detail"] == api.INDISPONIBLE
