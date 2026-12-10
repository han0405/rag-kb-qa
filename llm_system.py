"""Same interface as hw5_system.py, with a switchable answer generator.

    import llm_system
    llm_system.build(generator="llm")         # or "extractive" (the baseline in hw5_system.py)
    llm_system.answer("How long do I have to return boots?", "2026-10-29")

The model name is set in llm/config.py or with RAG_LLM_MODEL.
"""
import hw5_system
from llm.client import OllamaClient
from llm.helpcenter import LLMAnswerer

_STATE = {}


def build(generator="llm", client=None):
    hw5_system.build()
    _STATE["generator"] = generator
    if generator == "llm":
        _STATE["llm"] = LLMAnswerer(hw5_system._STATE["answerer"], client or OllamaClient())
    elif generator != "extractive":
        raise ValueError(f"unknown generator {generator!r}")


def retrieve(question: str, as_of: str, k: int = 5) -> list:
    return hw5_system.retrieve(question, as_of, k)


def answer(question: str, as_of: str) -> dict:
    if not _STATE:
        build()
    if _STATE["generator"] == "extractive":
        return hw5_system.answer(question, as_of)
    out = _STATE["llm"].answer(question, as_of)
    return {k: out[k] for k in ("answer", "citations", "abstained", "confidence")}
