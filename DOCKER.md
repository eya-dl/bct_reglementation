# Lancer l'assistant avec Docker

L'image contient l'application Streamlit et le pipeline agentique (CPU).
La chaîne d'ingestion (Docling, marker…) n'y est pas : les index sont construits en local.

## Prérequis (à la racine du projet)

| Élément | Rôle |
|---|---|
| `.env` | `OPENROUTER_API_KEY_1…`, `OPENROUTER_MODEL`, `OPENROUTER_FALLBACK_MODELS` |
| `chroma_db/` | index vectoriel bge-m3 (collection `reglementation_bct`) |
| `bm25_store.pkl` | index BM25 ; **doit exister** : sinon Docker crée un dossier à sa place |

## Démarrer

```powershell
docker compose up -d --build
```

Puis ouvrir http://localhost:8501.

Au premier démarrage, les modèles bge-m3 et bge-reranker-v2-m3 (~6,5 Go) sont téléchargés
dans le volume `hf_models` ; les démarrages suivants les réutilisent.
Suivre le chargement :

```powershell
docker compose logs -f
```

L'app est prête quand le journal affiche « Graphe compilé ».

## Réutiliser les modèles déjà téléchargés sur le poste

Pour éviter le téléchargement, remplacer dans `docker-compose.yml` la ligne
`- hf_models:/models` par le cache Hugging Face local, par exemple :

```yaml
      - ${USERPROFILE}/.cache/huggingface:/models
```
