# Évaluation de l'assistant

Mesure la qualité, la latence et le coût de l'assistant sur un jeu de questions fixe,
pour comparer deux versions (modèle, prompts, paramètres) sur les mêmes bases.

## Le jeu de questions : `dataset.json`

43 questions rédigées à partir des articles du corpus (`pdf_chunks/*_clean.md`) :

| Catégorie | Nombre | Ce qui est vérifié |
|---|---|---|
| `precis` | 30 | un délai, un montant ou un pourcentage précis, avec le texte et l'article attendus |
| `composite` | 4 | deux questions en une (décomposition) |
| `suivi` | 3 | question de relance qui dépend de l'historique (« Et pour un enfant ? ») |
| `notion_generale` | 3 | définition (intermédiaire agréé, résident, option de change) |
| `salutation`, `hors_scope` | 3 | pas de recherche, refus poli hors périmètre |

Chaque question porte :

- `reponse_reference` : la réponse attendue, avec le texte source ;
- `sources_attendues` : le ou les textes (et l'article) qui doivent être cités ;
- `mots_cles` : les faits indispensables (chaque groupe doit apparaître, une variante suffit :
  `["10 jours", "dix jours"]`) ;
- `statut` : **`a_valider`** tant qu'un expert de la réglementation des changes ne l'a pas relue.

### Validation par un expert

Les réponses de référence ont été rédigées à partir du corpus, pas validées par un juriste.
Pour chaque question : relire la réponse de référence contre le texte officiel, puis passer
`statut` à `valide` ou `a_corriger` (en corrigeant la référence). Les résultats ne sont une
mesure fiable qu'une fois le jeu validé.

## Lancer une évaluation (depuis la racine du projet)

```powershell
# Recherche seule : sans LLM, gratuit, ~1 min — le bon texte est-il dans les 5 passages ?
venv\Scripts\python eval\run_eval.py --mode recherche

# Pipeline complet + juge LLM (comparaison à la réponse de référence, note 0/1/2)
venv\Scripts\python eval\run_eval.py --mode complet --juge --label qwen3-local

# Effet de la réécriture LLM sur la recherche : question brute, réécrite, les deux
venv\Scripts\python eval\run_eval.py --mode recherche --reecriture

# Juge plus fort que le modèle évalué (recommandé)
venv\Scripts\python eval\run_eval.py --mode complet --juge --juge-modele qwen3-bct:8b

# Juger après coup un résultat existant : sur un petit GPU, le modèle évalué et le juge
# ne se disputent pas la mémoire pendant la mesure de latence
venv\Scripts\python eval\run_eval.py --juger eval\resultats\<fichier>.json --juge-modele qwen3-bct:8b

# Quelques questions seulement
venv\Scripts\python eval\run_eval.py --mode complet --ids P01,C02,S01
```

Le fournisseur et les modèles sont ceux de `.env` (`LLM_PROVIDER`, voir `.env.example`).
Le cache des réponses est désactivé pour l'évaluation (`CACHE_ENABLED=false` est forcé),
sinon une deuxième passe mesurerait le cache et non le pipeline.

Résultats : `eval/resultats/<date>_<mode>_<label>.md` (tableau lisible) et `.json` (détail
de chaque question : réponse, sources, temps par étape, appels LLM, échecs des contrôleurs).

## Indicateurs

| Indicateur | Définition |
|---|---|
| texte attendu cité | un des `sources_attendues` figure dans les sources de la réponse |
| article attendu cité | idem, au niveau de l'article (quand il est précisé) |
| faits clés présents | tous les groupes de `mots_cles` apparaissent dans la réponse |
| intention correcte | l'intention détectée est `intent_attendu` |
| note du juge | 0 = faux, 1 = partiel, 2 = correct et complet (LLM juge, à recouper à la main) |
| latence médiane | secondes par question, de la question à la réponse |
| appels LLM / tokens | coût d'une question |
| échecs des contrôleurs | verdicts JSON illisibles, puis fail-safe (cause de relances inutiles) |

## Résultats

Mesures du 17/12/2026 sur le poste de développement (RTX 5060 Laptop, 8 Go), avec Ollama.
**Provisoires** : le jeu de questions n'est pas encore validé par un expert.

| | Qwen3 8B, 1re version | Qwen3 4B, version finale |
|---|---|---|
| erreurs | 0 / 43 | 0 / 43 |
| intention correcte | 98 % | 100 % |
| texte attendu cité | 87 % (34/39) | 95 % (37/39) |
| article attendu cité | 78 % | 89 % (16/18) |
| faits clés présents | 68 % | 88 % (35/40) |
| refus hors périmètre | 100 % | 100 % (2/2) |
| juge : correct et complet | 58 % | 60 % (24/40) |
| juge : note moyenne /2 | 1,38 | 1,50 |
| latence médiane / max | 34,8 s / 106,5 s | 26,5 s / 67,5 s |
| appels LLM / tokens par question | 6,3 / 6 349 | 5,6 / 6 584 |

La première version réécrivait la question avant la première recherche et avait un contexte
Ollama de 4096 tokens. La version finale cherche avec la question d'origine en plus de la
version réécrite, corrige le traitement des renvois entre articles, et a des contrôleurs plus
stricts. Le juge des deux colonnes est Qwen3 8B.

- **Recherche seule** (sans LLM) : bon texte dans les 5 passages pour 97 % des questions, bon
  article pour 94 %. Réécrire la question avant la première recherche faisait baisser ce
  taux (94 %) : elle n'est plus réécrite qu'au moment d'une relance.
- **Qwen3 8B avec un contexte de 8192 tokens** : la mesure a été arrêtée après 12 questions.
  Le modèle ne tient plus en mémoire GPU à côté de bge-m3 et du reranker, et chaque question
  prenait 75 à 105 s.
- **Le juge est sévère** : sur 12 réponses qui contiennent tous les faits clés, il en note
  partielles parce qu'elles ajoutent des délais ou conditions exacts mais absents de la
  réponse de référence (ex. P01, P16). Une relecture humaine de ses notes reste nécessaire.
- **Pas encore mesuré** : la correction guidée après une hallucination détectée (nouvelle
  rédaction avec le diagnostic du contrôleur, au lieu de relancer la même recherche) a été
  ajoutée après ces mesures.
