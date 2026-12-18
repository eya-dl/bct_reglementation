"""
evaluators.py — Contrôleurs qualité du pipeline (LLM « juge ») :
  - HallucinationGrader : la réponse est-elle fondée sur les passages retrouvés ?
  - AnswerGrader        : la réponse répond-elle à la question ?

Les verdicts sont lus avec parse_json_response() (tolère ```json, texte autour,
JSON tronqué). Si aucun verdict n'est lisible après `max_retries` essais, on
applique un fail-safe prudent (réponse considérée comme mauvaise).
"""
import logging

import telemetry
from config import CONTEXT_LIMIT, GRADER_MAX_TOKENS
from tools import (
    ANSWER_GRADER_PROMPT_V2,
    HALLUCINATION_PROMPT_V2,
    invoke_with_full_fallback,
    parse_json_response,
)

logger = logging.getLogger("evaluators")


class _Grader:
    name: str
    prompt = None
    key: str
    allowed: tuple[str, ...]
    failsafe: str

    def _verdict(self, variables: dict, max_retries: int) -> tuple[str, str]:
        """Retourne (verdict, analyse) ; fail-safe si aucun verdict lisible."""
        for attempt in range(max_retries):
            content = invoke_with_full_fallback(self.prompt, variables, max_tokens=GRADER_MAX_TOKENS).content
            verdict, data = parse_json_response(content, self.key, self.allowed)
            if verdict is not None:
                analyse = str(data.get("analyse", "")).strip()
                logger.info(f"[{self.name}] verdict={verdict} analyse={analyse[:150]}")
                return verdict, analyse
            telemetry.event(f"{self.key}_json_invalide")
            logger.warning(f"[{self.name}] tentative {attempt + 1}/{max_retries} : verdict illisible : {content[:120]!r}")
        telemetry.event(f"{self.key}_failsafe")
        logger.error(f"[{self.name}] Échec après toutes les tentatives — fail-safe sur '{self.failsafe}'")
        return self.failsafe, ""


class HallucinationGrader(_Grader):
    name, prompt, key = "HallucinationGrader", HALLUCINATION_PROMPT_V2, "hallucination"
    allowed = ("oui", "non")
    # Fail-safe : on suppose le PIRE (possible hallucination) plutôt que de laisser
    # passer une réponse non vérifiée.
    failsafe = "oui"

    def grade(self, context: str, generation: str, max_retries: int = 2) -> str:
        return self.grade_with_analysis(context, generation, max_retries)[0]

    def grade_with_analysis(self, context: str, generation: str, max_retries: int = 2) -> tuple[str, str]:
        """(verdict, analyse) : l'analyse sert de consigne de correction à la rédaction."""
        return self._verdict({"context": context[:CONTEXT_LIMIT], "generation": generation}, max_retries)


class AnswerGrader(_Grader):
    name, prompt, key = "AnswerGrader", ANSWER_GRADER_PROMPT_V2, "pertinence"
    allowed = ("utile", "non_utile")
    # Fail-safe : réponse supposée non utile, pour forcer une nouvelle tentative.
    failsafe = "non_utile"

    def grade(self, question: str, generation: str, max_retries: int = 2) -> str:
        return self._verdict({"question": question, "generation": generation}, max_retries)[0]


# ── Instances partagées ───────────────────────────────────────────────────────
hallucination_grader = HallucinationGrader()
answer_grader = AnswerGrader()
