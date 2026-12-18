# Assistant Réglementaire des Changes — BCT

Assistant conversationnel qui répond aux questions sur la réglementation tunisienne des
changes (lois, décrets, circulaires et avis de la Banque Centrale de Tunisie, 1975-2024),
en citant les textes et articles sur lesquels s'appuie chaque réponse.

Pipeline agentique **LangGraph** + recherche hybride (**BM25 + bge-m3**, fusion RRF,
reranking **bge-reranker-v2-m3**), interface **Streamlit**.

## Fonctionnement

```
question ─► contextualisation (historique) ─► cache ─┬─► réponse déjà validée
                                                     └─► intention ─► décomposition
     ┌──────────────── pour chaque sous-question ─────────────────┐
     │ réécriture ─► recherche hybride ─► articles cités (renvois) │
     │ ─► rédaction ─► contrôles hallucination + pertinence        │
     │      (en parallèle ; échec → nouvelle recherche ou replan)  │
     └─────────────────────────────────────────────────────────────┘
                              ─► réponse + sources ─► cache
```

- **Contextualisation** : « Et pour un enfant ? » devient une question autonome.
- **Intention** : réglementaire, notion générale, salutation ou hors périmètre (refus poli).
- **Contrôles** : la réponse doit être fondée sur les passages retrouvés et répondre à la
  question ; sinon le pipeline relance la recherche (2 fois max) ou reformule (2 fois max).
- **Renvois** : « conformément à l'article 5 de la loi n°76-18 » ajoute cet article au contexte.

## Installation

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # puis compléter
```

Les index (`chroma_db/`, `bm25_store.pkl`) sont construits par `preprocessing/` à partir de
`pdf_chunks/*_clean.md`. Lancer l'interface :

```powershell
venv\Scripts\streamlit run streamlit.py
```

Avec Docker : voir [DOCKER.md](../DOCKER.md).

## Choix du LLM : cloud ou hébergé en interne

`LLM_PROVIDER` dans `.env` :

| Valeur | Où partent les questions | Usage |
|---|---|---|
| `openrouter` | OpenRouter et le fournisseur du modèle | démonstration, modèles gratuits (quota 50 requêtes/jour sans crédit) |
| `local` | nulle part : serveur interne compatible OpenAI (Ollama, vLLM) | données confidentielles, pas de quota, coût fixe |

En local, deux niveaux de modèles : `LOCAL_LLM_MODEL` rédige les réponses,
`LOCAL_LLM_FAST_MODEL` traite les appels courts (intention, réécriture, contrôles).
La « réflexion » préalable des modèles hybrides (Qwen3) est désactivée (`LOCAL_LLM_THINK=false`) :
elle allonge la latence et peut consommer tout le budget de tokens (réponse vide).

```powershell
ollama pull qwen3:4b-instruct
ollama create qwen3-bct:4b -f ollama/qwen3-4b-bct.Modelfile
```

Le Modelfile porte le contexte à 8192 tokens : Ollama le limite à 4096 par défaut, ce que
dépasse une question avec relances ou articles cités (requête refusée).

Modèle par défaut : `qwen3-bct:4b`. Sur le poste de développement (GPU de 8 Go partagé avec
bge-m3 et le reranker), il a été meilleur que `qwen3:8b` sur les 43 questions : le 8B avec un
contexte de 8192 tokens ne tient plus à côté des modèles de recherche, et chaque question
prend 75 à 105 s (voir [eval/README.md](../eval/README.md#résultats)). Sur un serveur avec plus
de mémoire GPU, refaire la mesure avec `qwen3-bct:8b` (`ollama/qwen3-8b-bct.Modelfile`).
Utiliser un seul modèle pour les deux niveaux : deux modèles s'évinceraient l'un l'autre
de la mémoire à chaque appel. Garder la recherche sur le GPU (`RETRIEVER_DEVICE` vide) :
sur CPU elle passe de 0,5 s à 10 s par question.
Sur GPU, bge-m3 et le reranker sont chargés en demi-précision (`RETRIEVER_HALF=true`, défaut) :
2,3 Go au lieu de 4,5 Go, même précision de recherche (97 % / 94 % sur le jeu d'évaluation).
Sans cela, la mémoire GPU saturée (les autres applications en prennent aussi) ralentit
chaque appel au LLM à près d'une minute.

## Mémoire et personnalisation

Stockage local SQLite (`data/bct_memory.db`, exclu de git et de l'image Docker) :

- **Comptes** : identifiant et mot de passe haché (scrypt, sel aléatoire), verrouillage
  5 minutes après 5 échecs, message d'erreur identique que le compte existe ou non.
- **Profil** (particulier, entreprise, investisseur, banque, conformité ; niveau de détail) :
  adapte la forme des réponses, jamais les règles, montants ou délais.
- **Historique** : conversations enregistrées et rechargeables ; chaque utilisateur ne voit
  que les siennes. Suppression d'une conversation ou du compte entier (« Mes données »).
- **Cache des réponses** : une question déjà posée (même formulation normalisée, même profil)
  est resservie instantanément, sans appel LLM de rédaction. Seules les réponses validées par
  les contrôles sont mises en cache ; il est invalidé quand le corpus, le modèle ou les prompts
  changent (`PROMPT_VERSION`), et expire après `CACHE_TTL_DAYS`.

## Sécurité

- Clés dans `.env` uniquement (jamais dans git ni dans l'image Docker).
- Mode `local` : aucune donnée ne sort de l'infrastructure.
- Question limitée à `MAX_QUESTION_CHARS` caractères ; `QUESTIONS_PER_HOUR` questions par
  utilisateur (abus et maîtrise des coûts).
- Prompts : la question est traitée comme une donnée, jamais comme une consigne
  (résistance à l'injection de prompt) ; extraits de sources échappés avant affichage HTML.

## Mesure : évaluation, coûts, latence

Chaque question est instrumentée (`telemetry.py`) : appels LLM, tokens, temps par étape,
échecs des contrôleurs. Un jeu de 43 questions de référence permet de comparer les versions :
voir [eval/README.md](../eval/README.md).

Dernière mesure (Qwen3 4B local, jeu en attente de validation) : bon texte cité 95 %,
faits clés présents 88 %, 0 erreur, latence médiane 26,5 s, ~5,6 appels LLM par question.
Une question déjà validée est resservie par le cache en moins de 5 s, sans appel LLM.

## API REST et interface React

`api.py` expose la façade `ask_bct()` en API FastAPI ; `frontend/` est une interface React
(Vite) qui l'utilise. Streamlit reste disponible : les deux interfaces partagent la même
mémoire (comptes, conversations, cache).

```powershell
venv\Scripts\uvicorn api:app --port 8000      # documentation : http://localhost:8000/docs
cd frontend; npm install; npm run dev           # http://localhost:5173
```

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health`, `/api/options` | état du service, profils et niveaux (publics) |
| POST | `/api/auth/register`, `/api/auth/login` | renvoie un jeton de session signé |
| GET / DELETE / PUT | `/api/me`, `/api/me/profile` | utilisateur courant, suppression du compte, profil |
| GET / DELETE | `/api/conversations[/{id}]` | historique de l'utilisateur |
| POST | `/api/ask` | question → réponse, sources, validation |

Sécurité : jeton HMAC-SHA256 avec expiration (`API_TOKEN_TTL_HOURS`), chaque route filtre sur
l'utilisateur du jeton, entrées validées par Pydantic (longueur maximale), quota horaire,
erreurs techniques jamais renvoyées au navigateur, CORS limité (`API_CORS_ORIGINS`).
Côté React, les réponses Markdown sont affichées sans interpréter de HTML.

## Intégration continue

`.github/workflows/ci.yml` s'exécute à chaque push et pull request :

1. **back-end** : pyflakes puis pytest (Python 3.13, torch CPU) ;
2. **front-end** : vitest puis build de production ;
3. **images** : construction des images Docker de l'API et de l'interface, publiées sur
   GitHub Container Registry (`ghcr.io/<propriétaire>/bct-assistant`, `bct-web`) seulement
   après un push sur `main`.

## Tests

```powershell
venv\Scripts\pip install -r requirements-dev.txt
venv\Scripts\python -m pytest
cd frontend; npm test
```

Les tests n'appellent aucun LLM ni modèle (doublures) et utilisent une base mémoire
temporaire : ils tournent en quelques secondes.
