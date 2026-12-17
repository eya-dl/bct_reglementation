"""
telemetry.py — Mesures d'exécution d'une question : appels LLM, tokens, temps par nœud.

Usage :
    with telemetry.run() as mesures:
        graph.invoke(...)
    mesures.summary()   # dict sérialisable

Les mesures sont rattachées au contexte d'exécution (contextvars) : deux questions
traitées en parallèle (deux onglets Streamlit) ne mélangent pas leurs compteurs.
Hors d'un `with telemetry.run()`, les appels d'enregistrement ne font rien.
"""
from __future__ import annotations

import contextvars
import functools
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

_current: contextvars.ContextVar["RunMetrics | None"] = contextvars.ContextVar("bct_run_metrics", default=None)
_step: contextvars.ContextVar[str] = contextvars.ContextVar("bct_step", default="hors_graphe")
_lock = threading.Lock()   # des appels LLM peuvent s'exécuter en parallèle (contrôleurs)


@dataclass
class LLMCall:
    step: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    ok: bool = True


@dataclass
class RunMetrics:
    started: float = field(default_factory=time.perf_counter)
    total_seconds: float = 0.0
    llm_calls: list[LLMCall] = field(default_factory=list)
    step_seconds: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    step_counts: Counter = field(default_factory=Counter)
    events: Counter = field(default_factory=Counter)      # ex. échecs de parsing des graders

    def summary(self) -> dict:
        ok = [c for c in self.llm_calls if c.ok]
        llm_by_step = defaultdict(lambda: {"appels": 0, "secondes": 0.0, "tokens": 0})
        for c in ok:
            s = llm_by_step[c.step]
            s["appels"] += 1
            s["secondes"] = round(s["secondes"] + c.seconds, 2)
            s["tokens"] += c.prompt_tokens + c.completion_tokens
        return {
            "secondes_total": round(self.total_seconds, 2),
            "appels_llm": len(ok),
            "appels_llm_echoues": len(self.llm_calls) - len(ok),
            "secondes_llm": round(sum(c.seconds for c in ok), 2),
            "tokens_entree": sum(c.prompt_tokens for c in ok),
            "tokens_sortie": sum(c.completion_tokens for c in ok),
            "modeles": dict(Counter(c.model for c in ok)),
            "secondes_par_etape": {k: round(v, 2) for k, v in self.step_seconds.items()},
            "passages_par_etape": dict(self.step_counts),
            "llm_par_etape": dict(llm_by_step),
            "evenements": dict(self.events),
        }


@contextmanager
def run():
    """Ouvre une mesure pour une question ; la referme (durée totale) en sortie."""
    metrics = RunMetrics()
    token = _current.set(metrics)
    try:
        yield metrics
    finally:
        metrics.total_seconds = time.perf_counter() - metrics.started
        _current.reset(token)


def current() -> RunMetrics | None:
    return _current.get()


def record_llm(model: str, prompt_tokens: int, completion_tokens: int, seconds: float, ok: bool = True) -> None:
    m = _current.get()
    if m is not None:
        with _lock:
            m.llm_calls.append(LLMCall(_step.get(), model, prompt_tokens or 0, completion_tokens or 0, seconds, ok))


def event(name: str) -> None:
    m = _current.get()
    if m is not None:
        with _lock:
            m.events[name] += 1


def in_step(name: str, fn, *args, **kwargs):
    """Exécute fn en attribuant ses appels LLM à l'étape `name` (utile dans un thread)."""
    token = _step.set(name)
    try:
        return fn(*args, **kwargs)
    finally:
        _step.reset(token)


def run_in_parallel(name: str, fn, *args, **kwargs):
    """
    Lance fn dans un thread qui hérite des mesures en cours (contextvars) ;
    retourne un concurrent.futures.Future.
    """
    from concurrent.futures import ThreadPoolExecutor
    ctx = contextvars.copy_context()
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(ctx.run, in_step, name, fn, *args, **kwargs)
    executor.shutdown(wait=False)
    return future


def timed_node(name: str, fn):
    """Enveloppe un nœud LangGraph : mesure sa durée et attribue ses appels LLM à son nom."""
    @functools.wraps(fn)
    def wrapper(state):
        token = _step.set(name)
        t0 = time.perf_counter()
        try:
            return fn(state)
        finally:
            m = _current.get()
            if m is not None:
                m.step_seconds[name] += time.perf_counter() - t0
                m.step_counts[name] += 1
            _step.reset(token)
    return wrapper
