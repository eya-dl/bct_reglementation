# Évaluation — recherche — reecriture_qwen3_8b

Date : 2026-12-17T15:52:34  
Configuration : `{"juge": "modele principal", "modeles": ["qwen3-bct:8b"], "modeles_rapides": ["qwen3-bct:8b"], "provider": "local", "n_results": 5, "max_retries": 2, "max_replans": 2}`

## Résumé

| Indicateur | Valeur |
|---|---|
| questions | 36 |
| texte attendu top5 (question brute) | 97 % (35/36) |
| article attendu top5 (question brute) | 100 % (15/15) |
| texte attendu top5 (requête réécrite) | 94 % (34/36) |
| article attendu top5 (requête réécrite) | 93 % (14/15) |
| texte attendu top5 (brute + réécrite) | 94 % (34/36) |
| article attendu top5 (brute + réécrite) | 100 % (15/15) |

## Détail

| id | categorie | source_doc | source_article | source_doc_reecrite | source_doc_double | secondes |
|---|---|---|---|---|---|---|
| P01 | precis | ✅ | ✅ | ✅ | ✅ | 6.46 |
| P02 | precis | ✅ | ✅ | ✅ | ✅ | 8.76 |
| P03 | precis | ✅ | ✅ | ✅ | ✅ | 11.44 |
| P04 | precis | ✅ | ✅ | ✅ | ✅ | 5.6 |
| P05 | precis | ✅ | ✅ | ✅ | ✅ | 4.26 |
| P06 | precis | ✅ | ✅ | ✅ | ✅ | 7.79 |
| P07 | precis | ✅ | ✅ | ✅ | ✅ | 4.96 |
| P08 | precis | ✅ | ✅ | ✅ | ✅ | 9.68 |
| P09 | precis | ✅ | ✅ | ✅ | ✅ | 7.27 |
| P10 | precis | ✅ | ✅ | ✅ | ✅ | 4.89 |
| P11 | precis | ✅ | ✅ | ✅ | ✅ | 4.88 |
| P12 | precis | ✅ | ✅ | ✅ | ✅ | 4.67 |
| P13 | precis | ✅ | ✅ | ✅ | ✅ | 3.95 |
| P14 | precis | ✅ | — | ✅ | ✅ | 15.99 |
| P15 | precis | ✅ | — | ❌ | ❌ | 3.98 |
| P16 | precis | ✅ | — | ✅ | ✅ | 7.12 |
| P17 | precis | ✅ | ✅ | ✅ | ✅ | 10.0 |
| P18 | precis | ✅ | — | ✅ | ✅ | 4.45 |
| P19 | precis | ✅ | — | ✅ | ✅ | 6.58 |
| P20 | precis | ✅ | — | ✅ | ✅ | 11.5 |
| P21 | precis | ✅ | — | ✅ | ✅ | 20.59 |
| P22 | precis | ✅ | — | ✅ | ✅ | 44.65 |
| P23 | precis | ✅ | ✅ | ✅ | ✅ | 14.35 |
| P24 | precis | ✅ | — | ✅ | ✅ | 24.83 |
| P25 | precis | ✅ | — | ✅ | ✅ | 7.35 |
| P26 | precis | ✅ | — | ✅ | ✅ | 10.86 |
| P27 | precis | ✅ | — | ✅ | ✅ | 11.97 |
| P28 | precis | ✅ | — | ✅ | ✅ | 11.22 |
| P29 | precis | ✅ | — | ✅ | ✅ | 23.42 |
| P30 | precis | ✅ | — | ✅ | ✅ | 4.84 |
| C01 | composite | ✅ | — | ✅ | ✅ | 11.64 |
| C02 | composite | ✅ | — | ✅ | ✅ | 39.61 |
| C03 | composite | ❌ | — | ❌ | ❌ | 10.96 |
| C04 | composite | ✅ | — | ✅ | ✅ | 12.79 |
| N02 | notion_generale | ✅ | — | ✅ | ✅ | 13.19 |
| N03 | notion_generale | ✅ | — | ✅ | ✅ | 13.29 |
