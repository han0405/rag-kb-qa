"""Final system: build(), answer(question, as_of), retrieve(question, as_of, k). Pipeline in northbeam.py."""
import hw5lib as H
import northbeam as N

ABSTAIN_THRESHOLD = 0.10      # chosen on golden_dev.jsonl (abstention sweep in the report, Q2.2.3)
_STATE = {}


def build():
    kb, log = N.build_kb(H.load_articles(), H.load_tickets(), embedder="lsa", apply_updates=True)
    _STATE["kb"] = kb
    _STATE["event_log"] = log
    _STATE["answerer"] = N.Answerer(kb, abstain_threshold=ABSTAIN_THRESHOLD)


def retrieve(question: str, as_of: str, k: int = 5) -> list:
    if not _STATE:
        build()
    return _STATE["kb"].retrieve(question, as_of, k)


def answer(question: str, as_of: str) -> dict:
    if not _STATE:
        build()
    out = _STATE["answerer"].answer(question, as_of)
    return {k: out[k] for k in ("answer", "citations", "abstained", "confidence")}
