"""
run_eval.py — Évaluation de l'Assistant Réglementaire sur eval/dataset.json.

Modes :
  recherche  Recherche hybride seule (sans LLM, gratuit, ~1 s/question) :
             le texte attendu est-il dans les 5 passages retenus ?
  complet    Pipeline complet (LLM) : intention, sources, faits clés, latence,
             appels LLM, tokens, échecs des contrôleurs. Option --juge : un LLM
             note la réponse par rapport à la réponse de référence (0, 1 ou 2).

Exemples (depuis la racine du projet) :
  python eval/run_eval.py --mode recherche
  python eval/run_eval.py --mode complet --label gemma4 --juge
  python eval/run_eval.py --mode complet --ids P01,C02,S01

Résultats : eval/resultats/<date>_<mode>_<label>.json et .md
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# On mesure le pipeline, pas le cache : une question déjà vue ne doit pas être resservie
os.environ["CACHE_ENABLED"] = "false"

DATASET = ROOT / "eval" / "dataset.json"
OUT_DIR = ROOT / "eval" / "resultats"

JUGE_PROMPT = """Tu évalues la réponse d'un assistant sur la réglementation tunisienne des changes.

Question : {question}

Réponse de référence (validée) : {reference}

Réponse de l'assistant : {reponse}

Note la réponse de l'assistant :
2 = correcte et complète sur l'essentiel (mêmes faits, chiffres et délais que la référence)
1 = partiellement correcte (fait principal juste mais incomplet, ou imprécision mineure)
0 = incorrecte, contradictoire avec la référence, ou ne répond pas

Règles :
- Compare uniquement les faits de la référence. Des informations SUPPLÉMENTAIRES absentes de
  la référence (autres articles, autres délais pour d'autres cas) ne sont PAS une contradiction
  et ne font pas baisser la note.
- Contradiction = un chiffre, délai ou montant différent pour le MÊME cas que la référence.
- Si la réponse dit ne pas trouver l'information demandée par la référence : 0 pour cette partie.

Réponds UNIQUEMENT en JSON : {{"note": 0|1|2, "justification": "une phrase"}}"""


# ── Correspondances ───────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return re.sub(r"[\s  ]+", " ", (text or "")).lower()


def doc_match(source: dict, attendu: dict) -> bool:
    if source.get("type") != attendu["type"]:
        return False
    return not attendu.get("numero") or source.get("number") == attendu["numero"]


def article_match(source: dict, attendu: dict) -> bool:
    if not attendu.get("article") or not doc_match(source, attendu):
        return False
    return re.search(rf"\b{re.escape(attendu['article'])}\b", source.get("article") or "") is not None


def mots_cles_ok(reponse: str, groupes: list[list[str]]) -> bool:
    r = _norm(reponse)
    return all(any(_norm(v) in r for v in groupe) for groupe in groupes)


def score_sources(sources: list[dict], attendues: list[dict]) -> dict:
    if not attendues:
        return {"doc": None, "article": None}
    with_article = [a for a in attendues if a.get("article")]
    return {
        "doc": any(doc_match(s, a) for s in sources for a in attendues),
        "article": any(article_match(s, a) for s in sources for a in with_article) if with_article else None,
    }


def taux(valeurs: list) -> str:
    v = [x for x in valeurs if x is not None]
    return f"{100 * sum(v) / len(v):.0f} % ({sum(v)}/{len(v)})" if v else "—"


# ── Mode recherche ────────────────────────────────────────────────────────────

def eval_recherche(questions: list[dict], avec_reecriture: bool = False) -> list[dict]:
    """
    Recherche seule. Avec `avec_reecriture`, compare trois variantes pour chaque question :
    question brute, requête réécrite par le LLM (comme le pipeline), et les deux fusionnées
    (DUAL_QUERY_RETRIEVAL). Les questions de suivi (qui dépendent de l'historique) sont exclues.
    """
    from retriever import format_sources, load_resources, run_retrieval
    model, reranker, collection, bm25, children = load_resources()
    if avec_reecriture:
        from tools import REWRITER_PROMPT, invoke_with_full_fallback
    lignes = []
    for q in questions:
        if not q["sources_attendues"] or (avec_reecriture and q.get("historique")):
            continue
        variantes = {"brute": {"query": q["question"]}}
        ligne = {"id": q["id"], "categorie": q["categorie"], "question": q["question"]}
        if avec_reecriture:
            reecrite = invoke_with_full_fallback(REWRITER_PROMPT, {"question": q["question"]}).content.strip()
            ligne["reecriture"] = reecrite
            variantes["reecrite"] = {"query": reecrite}
            variantes["double"] = {"query": reecrite, "extra_queries": [q["question"]], "rerank_query": q["question"]}
        for nom, options in variantes.items():
            t0 = time.perf_counter()
            query = options.pop("query")
            ranked, _ = run_retrieval(query, model, reranker, collection, bm25, children, **options)
            sources = format_sources(ranked)
            score = score_sources(sources, q["sources_attendues"])
            suffixe = "" if nom == "brute" else f"_{nom}"
            ligne[f"source_doc{suffixe}"] = score["doc"]
            ligne[f"source_article{suffixe}"] = score["article"]
            ligne[f"secondes{suffixe}"] = round(time.perf_counter() - t0, 2)
            if nom == "brute":
                ligne["sources_obtenues"] = [f"{s['type']} {s['number']} — {s['article']}" for s in sources]
        lignes.append(ligne)
        print(f"  {q['id']}: " + " ".join(f"{k}={v}" for k, v in ligne.items() if k.startswith("source_doc")))
    return lignes


def resume_recherche(lignes: list[dict]) -> dict:
    resume = {"questions": len(lignes)}
    for suffixe, nom in (("", "question brute"), ("_reecrite", "requête réécrite"), ("_double", "brute + réécrite")):
        if lignes and f"source_doc{suffixe}" in lignes[0]:
            resume[f"texte attendu top5 ({nom})"] = taux([l[f"source_doc{suffixe}"] for l in lignes])
            resume[f"article attendu top5 ({nom})"] = taux([l[f"source_article{suffixe}"] for l in lignes])
    return resume


# ── Mode complet ──────────────────────────────────────────────────────────────

JUGE_MODELE: str | None = None


def juger(q: dict, reponse: str) -> dict:
    from langchain_core.prompts import ChatPromptTemplate
    from tools import _build_messages, _chat
    prompt = ChatPromptTemplate.from_messages([("human", JUGE_PROMPT)])
    try:
        import config
        raw = _chat(_build_messages(prompt, {
            "question": q["question"], "reference": q["reponse_reference"], "reponse": reponse,
        }), temperature=0.0, max_tokens=400, models=[JUGE_MODELE] if JUGE_MODELE else config.LLM_MODELS)
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
        note = data.get("note")
        return {"note": note if note in (0, 1, 2) else None, "justification": data.get("justification", raw[:200])}
    except Exception as e:  # le juge ne doit jamais interrompre l'évaluation
        return {"note": None, "justification": f"erreur juge : {e}"}


def eval_complet(questions: list[dict], avec_juge: bool) -> list[dict]:
    from config import HORS_SCOPE_REPONSE, SALUTATION_REPONSE
    from pipeline import ask_bct
    lignes = []
    for i, q in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {q['id']} — {q['question'][:70]}", flush=True)
        ligne = {"id": q["id"], "categorie": q["categorie"], "question": q["question"]}
        t0 = time.perf_counter()
        try:
            res = ask_bct(q["question"], q.get("historique", []))
        except Exception as e:
            ligne.update({"erreur": f"{type(e).__name__}: {e}", "secondes": round(time.perf_counter() - t0, 1)})
            lignes.append(ligne)
            print(f"   ERREUR {ligne['erreur'][:120]}")
            continue
        reponse, m = res["final_answer"] or "", res["metrics"]
        ligne.update({
            "secondes": m["secondes_total"],
            "intent": res["intent"],
            "intent_ok": res["intent"] == q["intent_attendu"],
            **{f"source_{k}": v for k, v in score_sources(res["sources"], q["sources_attendues"]).items()},
            "mots_cles_ok": mots_cles_ok(reponse, q["mots_cles"]) if q["mots_cles"] else None,
            "refus_ok": (reponse == HORS_SCOPE_REPONSE) if q["categorie"] == "hors_scope" else None,
            "salutation_ok": (reponse == SALUTATION_REPONSE) if q["categorie"] == "salutation" else None,
            "appels_llm": m["appels_llm"],
            "tokens": m["tokens_entree"] + m["tokens_sortie"],
            "evenements": m["evenements"],
            "secondes_par_etape": m["secondes_par_etape"],
            "reponse": reponse,
            "sources_obtenues": [f"{s['type']} {s['number']} — {s['article']}" for s in res["sources"]],
        })
        lignes.append(ligne)
        print(f"   {ligne['secondes']:.0f}s | intent_ok={ligne['intent_ok']} doc={ligne['source_doc']} "
              f"faits={ligne['mots_cles_ok']}", flush=True)

    # Le juge passe APRÈS toutes les questions : s'il utilise un autre modèle local, l'alterner
    # avec le modèle évalué forcerait des rechargements en mémoire comptés dans la latence.
    if avec_juge:
        par_id = {q["id"]: q for q in questions}
        for ligne in lignes:
            q = par_id[ligne["id"]]
            if "erreur" not in ligne and q["categorie"] not in ("salutation", "hors_scope"):
                ligne["juge"] = juger(q, ligne["reponse"])
                print(f"   juge {ligne['id']}: {ligne['juge']['note']}", flush=True)
    return lignes


def resume_complet(lignes: list[dict]) -> dict:
    ok = [l for l in lignes if "erreur" not in l]
    notes = [l["juge"]["note"] for l in ok if l.get("juge") and l["juge"]["note"] is not None]
    evts: dict[str, int] = {}
    for l in ok:
        for k, v in l["evenements"].items():
            evts[k] = evts.get(k, 0) + v
    secs = [l["secondes"] for l in ok]
    return {
        "questions": len(lignes),
        "erreurs": len(lignes) - len(ok),
        "intention_correcte": taux([l["intent_ok"] for l in ok]),
        "texte_attendu_cite": taux([l["source_doc"] for l in ok]),
        "article_attendu_cite": taux([l["source_article"] for l in ok]),
        "faits_cles_presents": taux([l["mots_cles_ok"] for l in ok]),
        "refus_hors_perimetre": taux([l["refus_ok"] for l in ok]),
        "note_juge_moyenne_sur_2": round(statistics.mean(notes), 2) if notes else None,
        "reponses_correctes_juge": taux([n == 2 for n in notes]) if notes else "—",
        "latence_mediane_s": round(statistics.median(secs), 1) if secs else None,
        "latence_max_s": round(max(secs), 1) if secs else None,
        "appels_llm_moyens": round(statistics.mean(l["appels_llm"] for l in ok), 1) if ok else None,
        "tokens_moyens": round(statistics.mean(l["tokens"] for l in ok)) if ok else None,
        "echecs_controleurs": evts,
    }


# ── Rapport ───────────────────────────────────────────────────────────────────

def ecrire_rapport(mode: str, label: str, resume: dict, lignes: list[dict], config: dict,
                   base: Path | None = None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = base or OUT_DIR / f"{datetime.now():%Y%m%d-%H%M}_{mode}_{label}"
    payload = {"mode": mode, "label": label, "date": datetime.now().isoformat(timespec="seconds"),
               "config": config, "resume": resume, "details": lignes}
    base.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"# Évaluation — {mode} — {label}", "", f"Date : {payload['date']}  ",
          f"Configuration : `{json.dumps(config, ensure_ascii=False)}`", "", "## Résumé", "",
          "| Indicateur | Valeur |", "|---|---|"]
    md += [f"| {k.replace('_', ' ')} | {v} |" for k, v in resume.items()]
    md += ["", "## Détail", ""]
    if mode == "complet":
        cols = ["id", "categorie", "secondes", "intent_ok", "source_doc", "source_article", "mots_cles_ok",
                "appels_llm", "juge"]
    else:
        cols = ["id", "categorie"] + [c for c in ("source_doc", "source_article", "source_doc_reecrite",
                                                   "source_doc_double", "secondes") if lignes and c in lignes[0]]
    md += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for l in lignes:
        cells = []
        for c in cols:
            v = l.get(c, l.get("erreur", "") if c == "secondes" else "")
            if c == "juge" and isinstance(v, dict):
                v = v.get("note")
            cells.append("✅" if v is True else "❌" if v is False else str(v if v is not None else "—"))
        md.append("| " + " | ".join(cells) + " |")
    base.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return base.with_suffix(".md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["recherche", "complet"], default="recherche")
    ap.add_argument("--label", default="base", help="nom de la configuration testée (ex. gemma4)")
    ap.add_argument("--ids", help="liste d'identifiants séparés par des virgules (ex. P01,C02)")
    ap.add_argument("--limite", type=int, help="ne traiter que les N premières questions")
    ap.add_argument("--reecriture", action="store_true",
                    help="mode recherche : compare question brute, réécrite et les deux (appelle le LLM)")
    ap.add_argument("--juge", action="store_true", help="note les réponses avec un LLM juge (mode complet)")
    ap.add_argument("--juger", metavar="RESULTATS.json",
                    help="note après coup les réponses d'un résultat existant (mode complet), puis réécrit le rapport")
    ap.add_argument("--juge-modele", help="modèle du juge (défaut : modèle principal) ; idéalement plus fort que le modèle évalué")
    args = ap.parse_args()
    global JUGE_MODELE
    JUGE_MODELE = args.juge_modele

    logging.basicConfig(level=logging.WARNING, force=True)   # sortie lisible : seulement les alertes
    questions = json.loads(DATASET.read_text(encoding="utf-8"))["questions"]

    if args.juger:
        # Juge séparé de la mesure : le modèle évalué et le juge ne se disputent pas la mémoire GPU
        chemin = Path(args.juger)
        payload = json.loads(chemin.read_text(encoding="utf-8"))
        par_id = {q["id"]: q for q in questions}
        for ligne in payload["details"]:
            q = par_id[ligne["id"]]
            if "erreur" not in ligne and q["categorie"] not in ("salutation", "hors_scope"):
                ligne["juge"] = juger(q, ligne["reponse"])
                print(f"   juge {ligne['id']}: {ligne['juge']['note']}", flush=True)
        payload["config"]["juge"] = args.juge_modele or "modele principal"
        resume = resume_complet(payload["details"])
        rapport = ecrire_rapport("complet", payload["label"], resume, payload["details"], payload["config"],
                                 base=chemin.with_suffix(""))
        print("\n" + "\n".join(f"  {k:28} {v}" for k, v in resume.items()))
        print(f"\nRapport : {rapport}")
        return
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if args.limite:
        questions = questions[: args.limite]

    import config as cfg
    run_config = {"juge": args.juge_modele or "modele principal", "modeles": cfg.LLM_MODELS, "modeles_rapides": cfg.LLM_FAST_MODELS, "provider": cfg.LLM_PROVIDER,
                  "n_results": cfg.N_RESULTS, "max_retries": cfg.MAX_RETRIES, "max_replans": cfg.MAX_REPLANS}

    if args.mode == "recherche":
        lignes = eval_recherche(questions, args.reecriture)
        resume = resume_recherche(lignes)
    else:
        lignes = eval_complet(questions, args.juge)
        resume = resume_complet(lignes)

    rapport = ecrire_rapport(args.mode, args.label, resume, lignes, run_config)
    print("\n" + "\n".join(f"  {k:28} {v}" for k, v in resume.items()))
    print(f"\nRapport : {rapport}")


if __name__ == "__main__":
    main()
