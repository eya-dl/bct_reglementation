# Lancer l'assistant avec Docker

L'image contient l'application Streamlit et le pipeline agentique (CPU).
La chaîne d'ingestion (Docling, marker…) n'y est pas : les index sont construits en local.

## Prérequis (à la racine du projet)

| Élément | Rôle |
|---|---|
| `.env` | fournisseur LLM et modèles (voir `.env.example`) |
| `chroma_db/` | index vectoriel bge-m3 (collection `reglementation_bct`) |
| `bm25_store.pkl` | index BM25 ; **doit exister** : sinon Docker crée un dossier à sa place |

## Démarrer

```powershell
docker compose up -d --build
```

Puis ouvrir http://localhost:8501. Si ce port est déjà pris (Streamlit lancé hors Docker),
choisir un autre port de l'hôte : `$env:BCT_PORT=8510; docker compose up -d`.

Dans le conteneur, la recherche (bge-m3, reranker) tourne sur CPU : une question prend plus de
temps qu'avec le GPU hors Docker.

Au premier démarrage, les modèles bge-m3 et bge-reranker-v2-m3 (~6,5 Go) sont téléchargés
dans le volume `hf_models` ; les démarrages suivants les réutilisent.
Suivre le chargement :

```powershell
docker compose logs -f
```

L'app est prête quand le journal affiche « Graphe compilé ».

## LLM hébergé en interne (Ollama)

Avec `LLM_PROVIDER=local` dans `.env`, aucune question ne sort du poste : le conteneur
appelle Ollama sur l'hôte (`host.docker.internal:11434`). Avec Docker Desktop, Ollama peut
rester sur son réglage par défaut (`127.0.0.1`) : Docker Desktop relaie la connexion. Ne pas
passer `OLLAMA_HOST=0.0.0.0`, qui ouvrirait Ollama à tout le réseau local. Sur un Linux avec
Docker Engine, faire écouter Ollama sur l'adresse du pont Docker (`172.17.0.1`).
Créer d'abord le modèle à contexte 8192 tokens :
`ollama pull qwen3:4b-instruct` puis `ollama create qwen3-bct:4b -f ollama/qwen3-4b-bct.Modelfile`.

## Mémoire des utilisateurs

Comptes (mots de passe hachés scrypt), profils, conversations et cache des réponses sont
dans le volume `bct_data` (fichier SQLite `bct_memory.db`). Sauvegarde :

```powershell
docker compose cp bct-assistant:/app/data/bct_memory.db ./sauvegarde_memoire.db
```

## Réutiliser les modèles déjà téléchargés sur le poste

Pour éviter le téléchargement, remplacer dans `docker-compose.yml` la ligne
`- hf_models:/models` par le cache Hugging Face local, par exemple :

```yaml
      - ${USERPROFILE}/.cache/huggingface:/models
```
