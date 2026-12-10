"""The two Citi Bike tools the agent can call. Both wrap code in q3/system.py without changing it.

Each tool returns (text for the model, evidence records). An empty evidence list means "no record"; the text
then says why (unknown station, month not published yet, name shared by several stations, weak match).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "q3"))
import hw5lib as H                  # noqa: E402
import northbeam as N               # noqa: E402
from system import CitiBikeAssistant  # noqa: E402

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "stats_lookup",
        "description": ("Look up a published Citi Bike statistic in the station and day tables: trips started or "
                        "ended, member share, e-bike share or median trip length for one named station in one "
                        "month (or 'last month'); total trips or Central Park weather on one date; or a station's "
                        "name history. Use it whenever the question names a station, a month or a date."),
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "The user's question, with station names and dates "
                                                          "copied exactly."}},
            "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "retrieve",
        "description": ("Full-text search over all Citi Bike station-month, daily and station-name records. Use "
                        "it when the question does not name a specific station and month or a specific date."),
        "parameters": {"type": "object", "properties": {
            "question": {"type": "string", "description": "Search query."}},
            "required": ["question"]}}},
]


class CitiBikeTools:
    def __init__(self, assistant: CitiBikeAssistant = None):
        self.a = assistant or CitiBikeAssistant(router=True)

    def _record(self, doc_id):
        d = self.a.by_id[doc_id]
        return dict(chunk_id=doc_id + "#c0", doc_id=doc_id, label=f"{doc_id} | {d['title']}", text=d["text"],
                    current_from=d["current_from"])

    def stats_lookup(self, question, as_of):
        """Keyed table lookup: the rule-based parser in CitiBikeAssistant._route (freshness filter included)."""
        out = self.a._route(question, as_of)
        if out is None:
            return "NO_RECORD: the question does not name a station and month or a date that the tables hold.", []
        if out["abstained"]:
            return f"NO_RECORD: {out['answer']}", []
        recs = [self._record(H.doc_of(c)) for c in out["citations"]]
        return "\n".join(f"{r['doc_id']}: {r['text']}" for r in recs), recs

    def retrieve(self, question, as_of, k=4):
        """Hybrid BM25 + dense search with the freshness filter, and the retrieval path's 0.5 match threshold."""
        ids = self.a.retrieve(question, as_of, k)
        if not ids:
            return "NO_RECORD: no published record matches.", []
        top = self.a.by_id[H.doc_of(ids[0])]
        qt = set(N.stem_tokens(question))
        if len(qt & set(N.stem_tokens(top["title"] + " " + top["text"]))) / max(1, len(qt)) < 0.5:
            return "NO_RECORD: the best record does not match the question.", []
        recs = [self._record(H.doc_of(c)) for c in ids]
        return "\n".join(f"{r['doc_id']}: {r['text']}" for r in recs), recs

    def call(self, name, question, as_of):
        if name not in ("stats_lookup", "retrieve"):
            return f"NO_RECORD: unknown tool {name}.", []
        return getattr(self, name)(question, as_of)
