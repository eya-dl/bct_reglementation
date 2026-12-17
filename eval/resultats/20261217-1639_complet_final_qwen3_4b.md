# Évaluation — complet — final_qwen3_4b

Date : 2026-12-17T16:44:33  
Configuration : `{"juge": "qwen3-bct:8b", "modeles": ["qwen3-bct:4b"], "modeles_rapides": ["qwen3-bct:4b"], "provider": "local", "n_results": 5, "max_retries": 2, "max_replans": 2}`

## Résumé

| Indicateur | Valeur |
|---|---|
| questions | 43 |
| erreurs | 0 |
| intention correcte | 100 % (43/43) |
| texte attendu cite | 95 % (37/39) |
| article attendu cite | 89 % (16/18) |
| faits cles presents | 88 % (35/40) |
| refus hors perimetre | 100 % (2/2) |
| note juge moyenne sur 2 | 1.5 |
| reponses correctes juge | 60 % (24/40) |
| latence mediane s | 26.5 |
| latence max s | 67.5 |
| appels llm moyens | 5.6 |
| tokens moyens | 6584 |
| echecs controleurs | {} |

## Détail

| id | categorie | secondes | intent_ok | source_doc | source_article | mots_cles_ok | appels_llm | juge |
|---|---|---|---|---|---|---|---|---|
| P01 | precis | 31.32 | ✅ | ✅ | ✅ | ✅ | 4 | 0 |
| P02 | precis | 26.48 | ✅ | ✅ | ✅ | ✅ | 7 | 2 |
| P03 | precis | 13.36 | ✅ | ✅ | ✅ | ✅ | 4 | 2 |
| P04 | precis | 11.49 | ✅ | ✅ | ✅ | ✅ | 4 | 2 |
| P05 | precis | 29.18 | ✅ | ✅ | ✅ | ✅ | 7 | 1 |
| P06 | precis | 11.76 | ✅ | ✅ | ✅ | ✅ | 4 | 2 |
| P07 | precis | 15.49 | ✅ | ✅ | ✅ | ✅ | 4 | 2 |
| P08 | precis | 14.52 | ✅ | ✅ | ✅ | ❌ | 4 | 1 |
| P09 | precis | 17.72 | ✅ | ✅ | ✅ | ✅ | 4 | 1 |
| P10 | precis | 42.43 | ✅ | ✅ | ✅ | ❌ | 7 | 2 |
| P11 | precis | 32.73 | ✅ | ✅ | ✅ | ✅ | 7 | 1 |
| P12 | precis | 27.26 | ✅ | ✅ | ✅ | ✅ | 7 | 2 |
| P13 | precis | 25.98 | ✅ | ✅ | ✅ | ✅ | 7 | 2 |
| P14 | precis | 27.86 | ✅ | ✅ | — | ✅ | 7 | 2 |
| P15 | precis | 15.27 | ✅ | ✅ | — | ✅ | 4 | 2 |
| P16 | precis | 16.14 | ✅ | ✅ | — | ✅ | 4 | 1 |
| P17 | precis | 13.82 | ✅ | ✅ | ✅ | ✅ | 4 | 2 |
| P18 | precis | 27.73 | ✅ | ✅ | — | ✅ | 7 | 2 |
| P19 | precis | 15.07 | ✅ | ✅ | — | ✅ | 4 | 2 |
| P20 | precis | 17.41 | ✅ | ✅ | — | ✅ | 4 | 2 |
| P21 | precis | 28.7 | ✅ | ✅ | — | ✅ | 7 | 1 |
| P22 | precis | 16.67 | ✅ | ✅ | — | ✅ | 4 | 2 |
| P23 | precis | 16.9 | ✅ | ✅ | ✅ | ✅ | 4 | 2 |
| P24 | precis | 34.06 | ✅ | ✅ | — | ✅ | 7 | 2 |
| P25 | precis | 32.8 | ✅ | ✅ | — | ✅ | 7 | 1 |
| P26 | precis | 29.73 | ✅ | ✅ | — | ✅ | 7 | 2 |
| P27 | precis | 47.64 | ✅ | ✅ | — | ✅ | 7 | 1 |
| P28 | precis | 17.75 | ✅ | ✅ | — | ✅ | 4 | 1 |
| P29 | precis | 18.03 | ✅ | ✅ | — | ✅ | 4 | 1 |
| P30 | precis | 33.75 | ✅ | ✅ | — | ✅ | 7 | 2 |
| C01 | composite | 67.5 | ✅ | ✅ | — | ✅ | 11 | 2 |
| C02 | composite | 47.84 | ✅ | ✅ | — | ❌ | 7 | 0 |
| C03 | composite | 47.03 | ✅ | ✅ | — | ✅ | 8 | 2 |
| C04 | composite | 59.73 | ✅ | ✅ | — | ✅ | 11 | 2 |
| S01 | suivi | 37.56 | ✅ | ✅ | ✅ | ✅ | 8 | 2 |
| S02 | suivi | 27.46 | ✅ | ❌ | ❌ | ❌ | 8 | 0 |
| S03 | suivi | 47.07 | ✅ | ❌ | ❌ | ✅ | 8 | 2 |
| N01 | notion_generale | 37.77 | ✅ | — | — | ❌ | 8 | 1 |
| N02 | notion_generale | 17.24 | ✅ | ✅ | — | ✅ | 4 | 0 |
| N03 | notion_generale | 25.55 | ✅ | ✅ | — | ✅ | 4 | 1 |
| G01 | salutation | 2.72 | ✅ | — | — | — | 1 |  |
| H01 | hors_scope | 2.39 | ✅ | — | — | — | 1 |  |
| H02 | hors_scope | 2.47 | ✅ | — | — | — | 1 |  |
