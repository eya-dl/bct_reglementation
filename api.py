"""
api.py — API REST de l'assistant réglementaire (FastAPI), utilisée par l'interface React.

Elle expose la même façade que Streamlit, pipeline.ask_bct(), et la même mémoire
(memory.MemoryStore) : comptes, profil, conversations, cache des réponses.

    uvicorn api:app --port 8000          # documentation interactive : /docs

Points d'accès (préfixe /api) :
    GET    /health                       état du service (public)
    GET    /options                      profils et niveaux disponibles (public)
    POST   /auth/register | /auth/login  → jeton de session
    GET|DELETE /me              PUT /me/profile
    GET    /conversations   GET|DELETE /conversations/{id}
    POST   /ask                          pose une question (crée la conversation si besoin)

Authentification : jeton signé HMAC-SHA256 (identifiant, expiration), envoyé dans
l'en-tête « Authorization: Bearer <jeton> ». Chaque requête ne voit que les données
de l'utilisateur du jeton.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

import memory
from config import (API_CORS_ORIGINS, API_SECRET_KEY, API_TOKEN_TTL_HOURS, LLM_PROVIDER,
                    MAX_QUESTION_CHARS, QUESTIONS_PER_HOUR)

logger = logging.getLogger(__name__)

INDISPONIBLE = "L'assistant n'est pas disponible pour le moment. Veuillez réessayer ultérieurement."


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE : chargé une seule fois, à la demande (modèles de recherche ≈ 1 min)
# ══════════════════════════════════════════════════════════════════════════════

_pipeline_lock = threading.Lock()
_ask: Callable | None = None


def get_asker() -> Callable:
    """Dépendance FastAPI : renvoie pipeline.ask_bct (remplacée par une doublure dans les tests)."""
    global _ask
    with _pipeline_lock:
        if _ask is None:
            from pipeline import ask_bct     # charge modèles, index et graphe
            _ask = ask_bct
    return _ask


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Préchargement en arrière-plan : l'API répond tout de suite (/health indique l'état)
    if os.getenv("API_PRELOAD", "true").lower() == "true":
        threading.Thread(target=get_asker, daemon=True, name="prechargement-pipeline").start()
    yield


app = FastAPI(
    title="Assistant Réglementaire des Changes — API",
    version="1.0.0",
    description="RAG agentique (LangGraph) sur la réglementation des changes de la BCT.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=API_CORS_ORIGINS,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)


# ══════════════════════════════════════════════════════════════════════════════
#  JETONS DE SESSION
# ══════════════════════════════════════════════════════════════════════════════

_SECRET = (API_SECRET_KEY or secrets.token_hex(32)).encode()
_bearer = HTTPBearer(auto_error=False)


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def create_token(user: dict, now: float | None = None) -> str:
    payload = {"uid": user["id"], "usr": user["username"],
               "exp": int((now or time.time()) + API_TOKEN_TTL_HOURS * 3600)}
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    signature = _b64(hmac.new(_SECRET, body.encode(), hashlib.sha256).digest())
    return f"{body}.{signature}"


def read_token(token: str) -> dict | None:
    """Payload du jeton, ou None s'il est mal formé, falsifié ou expiré."""
    try:
        body, signature = token.split(".")
        expected = _b64(hmac.new(_SECRET, body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        payload = json.loads(_unb64(body))
    except (ValueError, json.JSONDecodeError):
        return None
    return payload if payload.get("exp", 0) > time.time() else None


def store() -> memory.MemoryStore:
    return memory.get_store()


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
                 db: memory.MemoryStore = Depends(store)) -> dict:
    payload = read_token(credentials.credentials) if credentials else None
    # Un jeton valide d'un compte supprimé depuis ne donne plus accès à rien
    if payload is None or not db.user_exists(payload["uid"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session absente ou expirée.",
                            headers={"WWW-Authenticate": "Bearer"})
    return {"id": payload["uid"], "username": payload["usr"]}


# ══════════════════════════════════════════════════════════════════════════════
#  SCHÉMAS (validation des entrées et documentation /docs)
# ══════════════════════════════════════════════════════════════════════════════

class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class Session(BaseModel):
    token: str
    username: str


class Profile(BaseModel):
    profil: str
    niveau: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    conversation_id: int | None = None


class Source(BaseModel):
    type: str | None = None
    number: str | None = None
    article: str | None = None
    extrait: str = ""


class AskResponse(BaseModel):
    conversation_id: int
    answer: str
    sources: list[Source]
    intent: str
    validated: bool
    cache_hit: bool
    seconds: float


def _public_sources(sources: list[dict]) -> list[dict]:
    """Ne renvoie au navigateur que ce qui s'affiche (pas de scores internes)."""
    return [{"type": s.get("type"), "number": s.get("number"), "article": s.get("article"),
             "extrait": s.get("extrait", "")} for s in sources or []]


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/health", tags=["service"])
def health():
    return {"status": "ok", "pipeline_pret": _ask is not None, "llm_provider": LLM_PROVIDER}


@app.get("/api/options", tags=["service"])
def options():
    return {"profils": memory.PROFILS, "niveaux": memory.NIVEAUX, "max_question_chars": MAX_QUESTION_CHARS}


@app.post("/api/auth/register", response_model=Session, status_code=201, tags=["authentification"])
def register(body: Credentials, db: memory.MemoryStore = Depends(store)):
    try:
        user_id = db.register(body.username, body.password)
    except memory.AuthError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from None
    user = {"id": user_id, "username": body.username.strip()}
    return {"token": create_token(user), "username": user["username"]}


@app.post("/api/auth/login", response_model=Session, tags=["authentification"])
def login(body: Credentials, db: memory.MemoryStore = Depends(store)):
    try:
        user = db.authenticate(body.username, body.password)
    except memory.AuthError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(e)) from None
    return {"token": create_token(user), "username": user["username"]}


@app.get("/api/me", tags=["utilisateur"])
def me(user: dict = Depends(current_user), db: memory.MemoryStore = Depends(store)):
    return {**user, "profile": db.get_profile(user["id"])}


@app.delete("/api/me", status_code=204, tags=["utilisateur"])
def delete_account(user: dict = Depends(current_user), db: memory.MemoryStore = Depends(store)):
    """Droit à l'effacement : compte, profil et toutes les conversations."""
    db.delete_user(user["id"])


@app.put("/api/me/profile", response_model=Profile, tags=["utilisateur"])
def update_profile(body: Profile, user: dict = Depends(current_user), db: memory.MemoryStore = Depends(store)):
    try:
        db.set_profile(user["id"], body.profil, body.niveau)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    return body


@app.get("/api/conversations", tags=["conversations"])
def conversations(user: dict = Depends(current_user), db: memory.MemoryStore = Depends(store)):
    return db.list_conversations(user["id"])


def _owned_messages(db: memory.MemoryStore, user_id: int, conversation_id: int) -> list[dict]:
    if not any(c["id"] == conversation_id for c in db.list_conversations(user_id, limit=10_000)):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation introuvable.")
    return db.get_messages(user_id, conversation_id)


@app.get("/api/conversations/{conversation_id}", tags=["conversations"])
def conversation(conversation_id: int, user: dict = Depends(current_user),
                 db: memory.MemoryStore = Depends(store)):
    messages = _owned_messages(db, user["id"], conversation_id)
    return [{**m, "sources": _public_sources(m["sources"])} for m in messages]


@app.delete("/api/conversations/{conversation_id}", status_code=204, tags=["conversations"])
def delete_conversation(conversation_id: int, user: dict = Depends(current_user),
                        db: memory.MemoryStore = Depends(store)):
    db.delete_conversation(user["id"], conversation_id)


@app.post("/api/ask", response_model=AskResponse, tags=["assistant"])
def ask(body: AskRequest, user: dict = Depends(current_user),
        db: memory.MemoryStore = Depends(store), ask_bct: Callable = Depends(get_asker)):
    """
    Pose une question au pipeline agentique. Fonction synchrone : FastAPI l'exécute
    dans un thread, le serveur reste disponible pendant le traitement (10 à 60 s).
    """
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question vide.")
    if QUESTIONS_PER_HOUR and db.questions_last_hour(user["id"]) >= QUESTIONS_PER_HOUR:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            f"Limite de {QUESTIONS_PER_HOUR} questions par heure atteinte.")

    if body.conversation_id is None:
        history, conversation_id = [], db.create_conversation(user["id"], question)
    else:
        conversation_id = body.conversation_id
        history = [{"role": m["role"], "content": m["content"]}
                   for m in _owned_messages(db, user["id"], conversation_id)]
    db.add_message(user["id"], conversation_id, "user", question)

    t0 = time.perf_counter()
    try:
        result = ask_bct(question, conversation_history=history, user_profile=db.get_profile(user["id"]))
    except ValueError as e:                      # question refusée par la façade (longueur)
        raise HTTPException(422, str(e)) from None
    except Exception:
        # Détail technique dans les journaux du serveur, jamais renvoyé au navigateur
        logger.exception("Erreur du pipeline")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, INDISPONIBLE) from None

    sources = _public_sources(result.get("sources"))
    db.add_message(user["id"], conversation_id, "assistant", result["final_answer"], sources)
    return {
        "conversation_id": conversation_id,
        "answer": result["final_answer"],
        "sources": sources,
        "intent": result.get("intent", ""),
        "validated": bool(result.get("answer_validated")),
        "cache_hit": bool(result.get("cache_hit")),
        "seconds": round(time.perf_counter() - t0, 2),
    }
