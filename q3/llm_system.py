"""Citi Bike assistant with LLM-generated answers. Routing, freshness and abstention are the ones in
q3/system.py; the LLM writes the answer from the routed record (or the retrieved records) and cites it."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import hw5lib as H                         # noqa: E402
from llm.generate import generate_cited   # noqa: E402
from system import CitiBikeAssistant      # noqa: E402

DOMAIN_RULE = ("The evidence is published Citi Bike trip records and NOAA weather. Answer only for the station, "
               "month or day the question names. Example answer: 5,210 trips started at W 21 St & 6 Ave in March 2026 [1].")


class CitiBikeLLMAssistant:
    def __init__(self, client, n_context=4, **kw):
        self.inner = CitiBikeAssistant(**kw)
        self.client, self.n_context = client, n_context
        self.docs = self.inner.docs

    def retrieve(self, question, as_of, k=5):
        return self.inner.retrieve(question, as_of, k)

    def answer(self, question, as_of):
        base = self.inner.answer(question, as_of)        # router, freshness filter, out-of-scope abstention
        if base["abstained"]:
            return base
        ids = list(dict.fromkeys(base["citations"] + self.inner.retrieve(question, as_of, self.n_context)))
        ids = ids[: max(self.n_context, len(base["citations"]))]
        by_id = self.inner.by_id
        evidence = [dict(chunk_id=c, doc_id=H.doc_of(c), label=f"{H.doc_of(c)} | {by_id[H.doc_of(c)]['title']}",
                         text=by_id[H.doc_of(c)]["text"]) for c in ids]

        def check(cites):        # cited record must be one we showed, and published by as_of when freshness is on
            return [c for c in cites if c not in ids
                    or (self.inner.freshness and by_id[H.doc_of(c)]["current_from"] > as_of)]

        g = generate_cited(self.client, question, evidence, DOMAIN_RULE, check)
        if not g["ok"]:
            return self.inner._abstain(g["reason"], base["confidence"])
        return {"answer": g["answer"], "citations": g["citations"], "abstained": False,
                "confidence": base["confidence"]}
