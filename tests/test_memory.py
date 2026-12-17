"""Mémoire locale : comptes, isolement entre utilisateurs, profil, cache des réponses."""
import time

import pytest

import memory
from memory import AuthError, MemoryStore


@pytest.fixture
def store(tmp_path):
    return MemoryStore(tmp_path / "m.db")


# ── Mots de passe et comptes ──────────────────────────────────────────────────

def test_mot_de_passe_hache_et_sale():
    h1, h2 = memory.hash_password("secret-123"), memory.hash_password("secret-123")
    assert h1 != h2 and "secret-123" not in h1          # sel aléatoire, jamais en clair
    assert memory.verify_password("secret-123", h1)
    assert not memory.verify_password("secret-124", h1)
    assert not memory.verify_password("x", "format-invalide")


def test_inscription_et_connexion(store):
    uid = store.register("eya", "motdepasse-solide")
    assert store.authenticate("EYA", "motdepasse-solide") == {"id": uid, "username": "eya"}


@pytest.mark.parametrize("username, password", [
    ("ab", "motdepasse"), ("nom avec espace", "motdepasse"), ("eya", "court"), ("eyadhm", "eyadhm  "),
])
def test_inscription_refusee(store, username, password):
    with pytest.raises(AuthError):
        store.register(username, password)


def test_identifiant_unique(store):
    store.register("eya", "motdepasse-1")
    with pytest.raises(AuthError, match="déjà utilisé"):
        store.register("Eya", "motdepasse-2")


def test_message_generique_si_compte_inconnu(store):
    store.register("eya", "motdepasse-1")
    with pytest.raises(AuthError) as inconnu:
        store.authenticate("personne", "motdepasse-1")
    with pytest.raises(AuthError) as mauvais:
        store.authenticate("eya", "mauvais-mdp")
    assert str(inconnu.value) == str(mauvais.value)     # ne révèle pas quels comptes existent


def test_verrouillage_apres_echecs(store, monkeypatch):
    store.register("eya", "motdepasse-1")
    for _ in range(memory.MAX_FAILED_LOGINS):
        with pytest.raises(AuthError):
            store.authenticate("eya", "faux")
    with pytest.raises(AuthError, match="Trop de tentatives"):
        store.authenticate("eya", "motdepasse-1")        # même le bon mot de passe est bloqué
    futur = time.time() + memory.LOCKOUT_SECONDS + 1
    monkeypatch.setattr(memory.time, "time", lambda: futur)
    assert store.authenticate("eya", "motdepasse-1")["username"] == "eya"


# ── Profil et historique ──────────────────────────────────────────────────────

def test_profil_par_defaut_puis_modifie(store):
    uid = store.register("eya", "motdepasse-1")
    assert store.get_profile(uid) == {"profil": "non_precise", "niveau": "standard"}
    store.set_profile(uid, "entreprise", "concis")
    assert store.get_profile(uid) == {"profil": "entreprise", "niveau": "concis"}
    with pytest.raises(ValueError):
        store.set_profile(uid, "pirate", "concis")


def test_chaque_utilisateur_ne_voit_que_ses_conversations(store):
    a, b = store.register("alice", "motdepasse-a"), store.register("bruno", "motdepasse-b")
    conv = store.create_conversation(a, "Quel est le délai de rapatriement ?")
    store.add_message(a, conv, "user", "Quel est le délai de rapatriement ?")
    store.add_message(a, conv, "assistant", "10 jours.", [{"number": "94-14", "score": 0.9}])

    assert [c["id"] for c in store.list_conversations(a)] == [conv]
    assert store.list_conversations(b) == []
    assert store.get_messages(b, conv) == []                         # lecture refusée
    with pytest.raises(PermissionError):
        store.add_message(b, conv, "user", "intrusion")             # écriture refusée
    store.delete_conversation(b, conv)                               # suppression sans effet
    assert store.get_messages(a, conv)[1] == {
        "role": "assistant", "content": "10 jours.", "sources": [{"number": "94-14", "score": 0.9}]}


def test_suppression_du_compte_efface_tout(store):
    uid = store.register("eya", "motdepasse-1")
    conv = store.create_conversation(uid, "question")
    store.add_message(uid, conv, "user", "question")
    store.delete_user(uid)
    assert store.list_conversations(uid) == [] and store.get_messages(uid, conv) == []
    with pytest.raises(AuthError):
        store.authenticate("eya", "motdepasse-1")


# ── Cache ─────────────────────────────────────────────────────────────────────

def test_normalisation_des_questions():
    n = memory.normalize_question
    assert n("  Quel est le DÉLAI de rapatriement ?? ") == n("quel est le delai de rapatriement")
    assert "10.000" in n("Un montant de 10.000 dinars.")              # les nombres restent intacts
    assert "94-14" in n("La circulaire 94-14, article 16.")
    assert n("allocation pour un adulte") != n("allocation pour un enfant")


def test_cle_de_cache_depend_du_profil_et_de_la_version():
    k = memory.cache_key
    base = k("Délai ?", {"profil": "entreprise", "niveau": "concis"}, "v1")
    assert base == k("délai", {"profil": "entreprise", "niveau": "concis"}, "v1")
    assert base != k("délai", {"profil": "particulier", "niveau": "concis"}, "v1")
    assert base != k("délai", {"profil": "entreprise", "niveau": "concis"}, "v2")


def test_cache_expire(store, monkeypatch):
    store.cache_put("k", "q", "réponse", [{"number": "94-14"}], "reglementaire_precis")
    assert store.cache_get("k", ttl_seconds=60)["answer"] == "réponse"
    assert store.cache_stats() == {"reponses": 1, "reutilisations": 1}
    futur = time.time() + 120
    monkeypatch.setattr(memory.time, "time", lambda: futur)
    assert store.cache_get("k", ttl_seconds=60) is None


def test_quota_compte_les_questions_de_la_derniere_heure(store, monkeypatch):
    a, b = store.register("alice", "motdepasse-a"), store.register("bruno", "motdepasse-b")
    conv = store.create_conversation(a, "q")
    for _ in range(3):
        store.add_message(a, conv, "user", "q")
        store.add_message(a, conv, "assistant", "r")
    assert store.questions_last_hour(a) == 3 and store.questions_last_hour(b) == 0
    plus_tard = time.time() + 3601
    monkeypatch.setattr(memory.time, "time", lambda: plus_tard)
    assert store.questions_last_hour(a) == 0
