# Vidéo de démonstration — Assistant Réglementaire des Changes (BCT)

Vidéo générée automatiquement : `output/demo_bct.mp4` (1280×720, voix off française).

## Déroulé (≈ 3–4 min)

| # | Séquence | Contenu |
|---|----------|---------|
| 1 | Titre | Présentation de l'assistant |
| 2 | Problème | Corpus de 339 pages, textes de 1975 à 2024, besoin de citer l'article exact |
| 3 | Architecture 1/2 | Docling → découpage par article → BM25 + bge-m3 (ChromaDB) → RRF → reranker |
| 4 | Architecture 2/2 | Graphe LangGraph : intention, décomposition, réécriture, génération, contrôles hallucination / pertinence |
| 5 | Démo live | Nom utilisateur · salutation · question précise · sources citées · question en 2 parties · question de suivi · hors périmètre |
| 6 | Conclusion | Récapitulatif |

Pendant la démo live, des bandeaux en bas d'écran signalent chaque fonctionnalité ;
les temps d'attente du LLM sont accélérés ×6.

## Régénérer la vidéo

```powershell
streamlit run streamlit.py
```

```powershell
pip install playwright imageio-ffmpeg; python -m playwright install ffmpeg
```

```powershell
python demo/record_demo.py
```

- Navigateur : Microsoft Edge (headless), via Playwright.
- Voix off : voix Windows locale « Microsoft Hortense » (aucun service externe).
- Textes de narration et questions de démo : listes `SLIDES` et `DEMO` dans `record_demo.py`.
- Diapositives : `slides.html` (`slides.html?s=1` … `?s=6`).
