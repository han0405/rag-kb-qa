"""LLM answers for the help-center system. Retrieval, the 0.10 abstention threshold, PII and injection
guards and the citation check are the ones in northbeam.Answerer; only the answer text is generated."""
import northbeam as N

from .generate import generate_cited

DOMAIN_RULE = ("Prefer official articles over community posts. If two official articles disagree, say that they "
               "disagree, give both answers and cite both. Example answer: You can return boots within 60 days of "
               "delivery [2].")


def chunk_label(c):
    bits = [c["title"], f"source: {c['source']}"]
    if c.get("region"):
        bits.append(f"region: {c['region']}")
    return f"{c['doc_id']} | " + " | ".join(bits)


class LLMAnswerer:
    """answer(question, as_of) with the same output keys as northbeam.Answerer."""

    def __init__(self, answerer: N.Answerer, client, n_context=5):
        self.base, self.kb, self.client, self.n_context = answerer, answerer.kb, client, n_context

    def evidence_ids(self, question, as_of, base_out):
        """Chunks the extractive pipeline selected (incl. multi-hop and conflict partners), then top retrieved."""
        ranked = [self.kb.ids[i] for i, _ in self.kb.rank(question, as_of, **self.base.retrieve_kw)
                  [: self.base.n_retrieve]]
        ev = list(dict.fromkeys(base_out["citations"] + ranked))[: max(self.n_context, len(base_out["citations"]))]
        return ev, set(ranked) | set(base_out["citations"])

    def answer(self, question, as_of):
        base = self.base.answer(question, as_of)       # PII guard, retrieval, confidence < 0.10 -> abstain
        if base["abstained"]:
            return base
        ids, retrieved = self.evidence_ids(question, as_of, base)
        evidence = [dict(chunk_id=c, doc_id=self.kb.chunks[c]["doc_id"], label=chunk_label(self.kb.chunks[c]),
                         text=self.kb.chunks[c]["text"]) for c in ids]

        def check(cites):
            return self.base.check_citations({"citations": cites}, list(retrieved), as_of)

        g = generate_cited(self.client, question, evidence, DOMAIN_RULE, check)
        if not g["ok"]:
            return self.base._abstain(g["reason"], base["confidence"])
        if not self.base._guard_text(g["answer"]):
            return self.base._abstain("the generated answer failed the output guards", base["confidence"])
        return {"answer": g["answer"], "citations": g["citations"], "abstained": False,
                "confidence": base["confidence"]}
