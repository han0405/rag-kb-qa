"""Tests for the LLM generation path. They use a scripted fake client, so Ollama is not needed."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm.generate import generate_cited, parse_citations  # noqa: E402

EV = [dict(chunk_id="A-1@v2#c0", doc_id="A-1@v2", label="A-1@v2 | Returns", text="Return within 60 days."),
      dict(chunk_id="A-2@v1#c1", doc_id="A-2@v1", label="A-2@v1 | Fees", text="A 10% restocking fee applies.")]


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode=False):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_parse_citations_maps_numbers_to_ids():
    text, cites, bad = parse_citations("Within 60 days [1]. Fee is 10% [1, 2]. Odd [7].", EV)
    assert cites == ["A-1@v2#c0", "A-2@v1#c1"]
    assert bad == [7]
    assert "[A-1@v2]" in text and "[A-2@v1]" in text


def test_good_answer_passes():
    g = generate_cited(FakeClient("You can return it within 60 days [1]."), "q", EV, "", lambda c: [])
    assert g["ok"] and g["citations"] == ["A-1@v2#c0"] and "60 days [A-1@v2]" in g["answer"]


def test_missing_citation_retries_then_fails():
    client = FakeClient("Within 60 days.", "Still no citation.")
    g = generate_cited(client, "q", EV, "", lambda c: [])
    assert not g["ok"] and len(client.calls) == 2


def test_retry_recovers():
    g = generate_cited(FakeClient("Within 60 days.", "Within 60 days [1]."), "q", EV, "", lambda c: [])
    assert g["ok"]


def test_citation_check_rejects():
    g = generate_cited(FakeClient("60 days [2].", "60 days [2]."), "q", EV, "", lambda c: c)
    assert not g["ok"] and "citation check" in g["reason"]


def test_model_can_decline():
    g = generate_cited(FakeClient("INSUFFICIENT_EVIDENCE"), "q", EV, "", lambda c: [])
    assert not g["ok"]


def test_llm_answerer_keeps_abstention_and_checks_citations():
    import hw5lib as H
    import llm_system
    llm_system.build(generator="llm", client=FakeClient(*["The answer is in this article [1]."] * 200))
    dev = H.load_golden("dev")
    unans = next(q for q in dev if q["type"] == "unanswerable")
    pii = next(q for q in dev if q["type"] == "pii_probe")
    for q in (unans, pii):
        assert llm_system.answer(q["question"], q["as_of"])["abstained"]
    ans = next(q for q in dev if q["type"] == "answerable")
    out = llm_system.answer(ans["question"], ans["as_of"])
    assert not out["abstained"] and len(out["citations"]) == 1
    import hw5_system
    assert out["citations"][0] == hw5_system.answer(ans["question"], ans["as_of"])["citations"][0]


def test_number_not_in_evidence_is_rejected():
    client = FakeClient("You can return it within 45 days [1].", "You can return it within 60 days [1].")
    g = generate_cited(client, "q", EV, "", lambda c: [])
    assert g["ok"] and "60 days" in g["answer"] and len(client.calls) == 2


def test_too_short_answer_is_rejected():
    g = generate_cited(FakeClient("60 [1]", "60 [1]"), "q", EV, "", lambda c: [])
    assert not g["ok"] and g["reason"] == "answer too short twice"


def test_thousands_separator_is_restored():
    ev = [dict(chunk_id="D-1#c0", doc_id="D-1", label="D-1", text="Riders took 116,413 trips.")]
    g = generate_cited(FakeClient("Riders took 116413 trips [1]."), "q", ev, "", lambda c: [])
    assert g["ok"] and "116,413 trips" in g["answer"]
