"""
memory.py — Mémoire locale de l'assistant (SQLite, aucun service externe).

  - Comptes      : identifiant + mot de passe haché (scrypt, sel aléatoire),
                   verrouillage temporaire après plusieurs échecs.
  - Profil       : type d'utilisateur et niveau de détail, injectés dans la
                   rédaction des réponses (personnalisation).
  - Historique   : conversations et messages par utilisateur ; chacun ne voit
                   que les siens (toutes les requêtes filtrent sur user_id).
  - Cache        : réponses validées, partagées entre utilisateurs, indexées par
                   (question autonome normalisée, profil, version du corpus et des
                   modèles). Une question déjà posée ne coûte plus aucun appel LLM
                   de recherche ni de rédaction.

Fichier : MEMORY_DB_PATH (défaut data/bct_memory.db). Le dossier data/ est exclu
de git et de l'image Docker : il contient des données personnelles.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

PROFILS = {
    "non_precise": "Non précisé",
    "particulier": "Particulier (voyageur, résident à l'étranger…)",
    "entreprise": "Entreprise (exportateur, importateur)",
    "investisseur": "Investisseur (résident ou non-résident)",
    "banque": "Banque / intermédiaire agréé",
    "conformite": "Juriste / conformité",
}
NIVEAUX = {"standard": "Standard", "concis": "Concis", "detaille": "Détaillé"}

USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,32}$")
MIN_PASSWORD_LEN = 8
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 300

# scrypt : ~16 Mo de mémoire par hachage, résistant aux attaques par GPU
_SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    failed_logins INTEGER NOT NULL DEFAULT 0,
    locked_until  REAL NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS profiles (
    user_id    INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    profil     TEXT NOT NULL DEFAULT 'non_precise',
    niveau     TEXT NOT NULL DEFAULT 'standard',
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    sources         TEXT NOT NULL DEFAULT '[]',
    created_at      REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS answer_cache (
    key        TEXT PRIMARY KEY,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    sources    TEXT NOT NULL,
    intent     TEXT NOT NULL,
    created_at REAL NOT NULL,
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_conv_user ON conversations(user_id, updated_at);
CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id, id);
"""


class AuthError(ValueError):
    """Erreur d'inscription ou de connexion, avec un message affichable."""


# ── Mots de passe ─────────────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        candidate = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt),
                                   n=int(n), r=int(r), p=int(p), dklen=len(bytes.fromhex(digest)))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate.hex(), digest)


# Haché factice : même temps de calcul quand l'identifiant n'existe pas
# (ne révèle pas quels comptes existent).
_DUMMY_HASH = hash_password(secrets.token_hex(8))


# ── Cache : normalisation des questions ───────────────────────────────────────

def normalize_question(question: str) -> str:
    """Minuscules, sans accents, ponctuation et espaces superflus retirés."""
    text = unicodedata.normalize("NFKD", question or "")
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^\w%.,/-]+", " ", text)          # garde 10.000, 94-14, 25%
    text = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", text)  # ponctuation hors nombres
    return re.sub(r"\s+", " ", text).strip()


def cache_key(question: str, profile: dict | None, namespace: str) -> str:
    profile = profile or {}
    payload = json.dumps([normalize_question(question), profile.get("profil", "non_precise"),
                          profile.get("niveau", "standard"), namespace], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ── Stockage ──────────────────────────────────────────────────────────────────

class MemoryStore:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self):
        # Une connexion par opération : sûr avec les threads de Streamlit
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=10)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    # ── Comptes ──────────────────────────────────────────────────────────────
    def register(self, username: str, password: str) -> int:
        username = (username or "").strip()
        if not USERNAME_RE.match(username):
            raise AuthError("Identifiant : 3 à 32 caractères parmi lettres, chiffres, point, tiret, souligné.")
        if len(password or "") < MIN_PASSWORD_LEN:
            raise AuthError(f"Le mot de passe doit contenir au moins {MIN_PASSWORD_LEN} caractères.")
        if password.strip().lower() == username.lower():
            raise AuthError("Le mot de passe ne doit pas être l'identifiant.")
        now = time.time()
        try:
            with self._conn() as c:
                cur = c.execute("INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                                (username, hash_password(password), now))
                c.execute("INSERT INTO profiles (user_id, updated_at) VALUES (?, ?)", (cur.lastrowid, now))
                return cur.lastrowid
        except sqlite3.IntegrityError:
            raise AuthError("Cet identifiant est déjà utilisé.") from None

    def authenticate(self, username: str, password: str) -> dict:
        """Retourne {"id", "username"} ; lève AuthError (message volontairement générique)."""
        username = (username or "").strip()
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if row is None:
            verify_password(password or "", _DUMMY_HASH)
            raise AuthError("Identifiant ou mot de passe incorrect.")
        now = time.time()
        if row["locked_until"] > now:
            minutes = max(1, round((row["locked_until"] - now) / 60))
            raise AuthError(f"Trop de tentatives. Réessayez dans {minutes} min.")
        if not verify_password(password or "", row["password_hash"]):
            failed = row["failed_logins"] + 1
            locked = now + LOCKOUT_SECONDS if failed >= MAX_FAILED_LOGINS else 0
            with self._conn() as c:
                c.execute("UPDATE users SET failed_logins = ?, locked_until = ? WHERE id = ?",
                          (0 if locked else failed, locked, row["id"]))
            raise AuthError("Identifiant ou mot de passe incorrect.")
        with self._conn() as c:
            c.execute("UPDATE users SET failed_logins = 0, locked_until = 0 WHERE id = ?", (row["id"],))
        return {"id": row["id"], "username": row["username"]}

    def user_exists(self, user_id: int) -> bool:
        with self._conn() as c:
            return c.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is not None

    def delete_user(self, user_id: int) -> None:
        """Droit à l'effacement : supprime le compte, le profil et tout l'historique."""
        with self._conn() as c:
            c.execute("DELETE FROM users WHERE id = ?", (user_id,))

    # ── Profil ───────────────────────────────────────────────────────────────
    def get_profile(self, user_id: int) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT profil, niveau FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else {"profil": "non_precise", "niveau": "standard"}

    def set_profile(self, user_id: int, profil: str, niveau: str) -> None:
        if profil not in PROFILS or niveau not in NIVEAUX:
            raise ValueError("profil ou niveau inconnu")
        with self._conn() as c:
            c.execute("""INSERT INTO profiles (user_id, profil, niveau, updated_at) VALUES (?, ?, ?, ?)
                         ON CONFLICT(user_id) DO UPDATE SET profil = excluded.profil,
                         niveau = excluded.niveau, updated_at = excluded.updated_at""",
                      (user_id, profil, niveau, time.time()))

    # ── Historique ───────────────────────────────────────────────────────────
    def create_conversation(self, user_id: int, first_question: str) -> int:
        title = re.sub(r"\s+", " ", first_question).strip()
        title = title[:60] + ("…" if len(title) > 60 else "")
        now = time.time()
        with self._conn() as c:
            return c.execute("INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                             (user_id, title, now, now)).lastrowid

    def _owns(self, c, user_id: int, conversation_id: int) -> bool:
        return c.execute("SELECT 1 FROM conversations WHERE id = ? AND user_id = ?",
                         (conversation_id, user_id)).fetchone() is not None

    def add_message(self, user_id: int, conversation_id: int, role: str, content: str,
                    sources: list | None = None) -> None:
        now = time.time()
        with self._conn() as c:
            if not self._owns(c, user_id, conversation_id):
                raise PermissionError("conversation d'un autre utilisateur")
            c.execute("INSERT INTO messages (conversation_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
                      (conversation_id, role, content, json.dumps(sources or [], ensure_ascii=False, default=float), now))
            c.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))

    def list_conversations(self, user_id: int, limit: int = 30) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, title, updated_at FROM conversations WHERE user_id = ? "
                             "ORDER BY updated_at DESC, id DESC LIMIT ?", (user_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_messages(self, user_id: int, conversation_id: int) -> list[dict]:
        with self._conn() as c:
            if not self._owns(c, user_id, conversation_id):
                return []
            rows = c.execute("SELECT role, content, sources FROM messages WHERE conversation_id = ? ORDER BY id",
                             (conversation_id,)).fetchall()
        return [{"role": r["role"], "content": r["content"], "sources": json.loads(r["sources"])} for r in rows]

    def questions_last_hour(self, user_id: int) -> int:
        """Nombre de questions posées par l'utilisateur dans la dernière heure (quota)."""
        with self._conn() as c:
            return c.execute("""SELECT COUNT(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id
                                WHERE c.user_id = ? AND m.role = 'user' AND m.created_at > ?""",
                             (user_id, time.time() - 3600)).fetchone()[0]

    def delete_conversation(self, user_id: int, conversation_id: int) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id))

    # ── Cache des réponses ───────────────────────────────────────────────────
    def cache_get(self, key: str, ttl_seconds: float) -> dict | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM answer_cache WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            if ttl_seconds and time.time() - row["created_at"] > ttl_seconds:
                c.execute("DELETE FROM answer_cache WHERE key = ?", (key,))
                return None
            c.execute("UPDATE answer_cache SET hits = hits + 1 WHERE key = ?", (key,))
        return {"answer": row["answer"], "sources": json.loads(row["sources"]), "intent": row["intent"]}

    def cache_put(self, key: str, question: str, answer: str, sources: list, intent: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO answer_cache (key, question, answer, sources, intent, created_at) "
                      "VALUES (?, ?, ?, ?, ?, ?)",
                      (key, question, answer, json.dumps(sources, ensure_ascii=False, default=float), intent, time.time()))

    def cache_clear(self) -> int:
        with self._conn() as c:
            return c.execute("DELETE FROM answer_cache").rowcount

    def cache_stats(self) -> dict:
        with self._conn() as c:
            row = c.execute("SELECT COUNT(*) AS n, COALESCE(SUM(hits), 0) AS hits FROM answer_cache").fetchone()
        return {"reponses": row["n"], "reutilisations": row["hits"]}


# ── Instance partagée ─────────────────────────────────────────────────────────
_store: MemoryStore | None = None
_store_lock = threading.Lock()


def get_store() -> MemoryStore:
    global _store
    with _store_lock:
        if _store is None:
            from config import MEMORY_DB_PATH
            _store = MemoryStore(MEMORY_DB_PATH)
        return _store
