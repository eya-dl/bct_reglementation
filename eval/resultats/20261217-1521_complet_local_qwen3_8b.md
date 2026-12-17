# Évaluation — complet — local_qwen3_8b

Date : 2026-12-17T15:21:26  
Configuration : `{"juge": "qwen3:8b", "modeles": ["qwen3:8b"], "modeles_rapides": ["qwen3:8b"], "provider": "local", "n_results": 5, "max_retries": 2, "max_replans": 2}`

## Résumé

| Indicateur | Valeur |
|---|---|
| questions | 43 |
| erreurs | 0 |
| intention correcte | 98 % (42/43) |
| texte attendu cite | 87 % (34/39) |
| article attendu cite | 78 % (14/18) |
| faits cles presents | 68 % (27/40) |
| refus hors perimetre | 100 % (2/2) |
| note juge moyenne sur 2 | 1.38 |
| reponses correctes juge | 58 % (23/40) |
| latence mediane s | 34.8 |
| latence max s | 106.5 |
| appels llm moyens | 6.3 |
| tokens moyens | 6349 |
| echecs controleurs | {'renvois_ajoutes': 2} |

## Détail

| id | categorie | secondes | intent_ok | source_doc | source_article | mots_cles_ok | appels_llm | juge |
|---|---|---|---|---|---|---|---|---|
| P01 | precis | 31.99 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P02 | precis | 24.45 | ✅ | ✅ | ✅ | ❌ | 5 | 0 |
| P03 | precis | 22.19 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P04 | precis | 19.2 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P05 | precis | 2.39 | ❌ | ❌ | ❌ | ❌ | 1 | 0 |
| P06 | precis | 24.72 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P07 | precis | 31.78 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P08 | precis | 26.65 | ✅ | ✅ | ❌ | ✅ | 5 | 1 |
| P09 | precis | 52.07 | ✅ | ✅ | ✅ | ❌ | 8 | 0 |
| P10 | precis | 73.21 | ✅ | ✅ | ✅ | ✅ | 8 | 2 |
| P11 | precis | 38.78 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P12 | precis | 31.54 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P13 | precis | 30.84 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P14 | precis | 31.2 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P15 | precis | 33.07 | ✅ | ❌ | — | ❌ | 5 | 1 |
| P16 | precis | 61.64 | ✅ | ✅ | — | ✅ | 8 | 1 |
| P17 | precis | 28.82 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P18 | precis | 35.21 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P19 | precis | 34.78 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P20 | precis | 35.49 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P21 | precis | 54.9 | ✅ | ✅ | — | ✅ | 8 | 1 |
| P22 | precis | 35.69 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P23 | precis | 64.86 | ✅ | ✅ | ✅ | ✅ | 5 | 2 |
| P24 | precis | 25.75 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P25 | precis | 31.8 | ✅ | ✅ | — | ❌ | 8 | 1 |
| P26 | precis | 34.65 | ✅ | ✅ | — | ✅ | 8 | 2 |
| P27 | precis | 52.84 | ✅ | ✅ | — | ❌ | 8 | 0 |
| P28 | precis | 23.68 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P29 | precis | 25.99 | ✅ | ✅ | — | ✅ | 5 | 2 |
| P30 | precis | 41.79 | ✅ | ✅ | — | ❌ | 8 | 1 |
| C01 | composite | 54.78 | ✅ | ✅ | — | ✅ | 9 | 2 |
| C02 | composite | 72.09 | ✅ | ✅ | — | ❌ | 12 | 1 |
| C03 | composite | 73.67 | ✅ | ❌ | — | ❌ | 8 | 0 |
| C04 | composite | 106.5 | ✅ | ✅ | — | ✅ | 17 | 2 |
| S01 | suivi | 50.89 | ✅ | ✅ | ✅ | ✅ | 9 | 2 |
| S02 | suivi | 63.64 | ✅ | ❌ | ❌ | ❌ | 9 | 0 |
| S03 | suivi | 72.41 | ✅ | ❌ | ❌ | ❌ | 9 | 1 |
| N01 | notion_generale | 68.88 | ✅ | — | — | ✅ | 9 | 0 |
| N02 | notion_generale | 74.67 | ✅ | ✅ | — | ❌ | 9 | 0 |
| N03 | notion_generale | 41.74 | ✅ | ✅ | — | ❌ | 5 | 1 |
| G01 | salutation | 2.68 | ✅ | — | — | — | 1 |  |
| H01 | hors_scope | 2.36 | ✅ | — | — | — | 1 |  |
| H02 | hors_scope | 2.34 | ✅ | — | — | — | 1 |  |
