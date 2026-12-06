"""Q3 evaluation with the hw5lib harness. Run: python q3/evaluate.py"""
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import hw5lib as H              # noqa: E402
from system import CitiBikeAssistant  # noqa: E402

OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)
G = H.load_golden(path=os.path.join(HERE, "golden.jsonl"))

t0 = time.perf_counter()
systems = {
    "baseline: BM25, no freshness, no abstention": CitiBikeAssistant(router=False, freshness=False, abstain=False,
                                                                     method="bm25"),
    "retrieval path: hybrid + freshness + abstention": CitiBikeAssistant(router=False),
    "full system: + query router": CitiBikeAssistant(router=True),
    "full system without freshness filter": CitiBikeAssistant(router=True, freshness=False),
}
build_s = time.perf_counter() - t0
rows, per_q = [], []
queries = [(q["question"], q["as_of"]) for q in G] * 4
for name, s in systems.items():
    a, df = H.evaluate_answers(s.answer, G, verbose=False)
    r, _ = H.evaluate_retrieval(lambda q, d, k=5, s=s: s.retrieve(q, d, k), G, verbose=False)
    lat = H.measure_latency(s.answer, queries, warmup=10)
    rows.append(dict(system=name, accuracy=a["accuracy"], citation_precision=a["citation_precision"],
                     stale_answer_rate=a["stale_answer_rate"], abstain_precision=a["abstain_precision"],
                     abstain_recall=a["abstain_recall"], abstain_rate_answerable=a["abstain_rate_answerable"],
                     retrieval_recall_at_3=r["recall@3"], p50_ms=lat["p50_ms"], p95_ms=lat["p95_ms"],
                     n_timed=lat["n"], **{f"acc_{k}": v for k, v in a["by_type"].items()}))
    per_q.append(df.assign(system=name))
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(OUT, "q3_comparison.csv"), index=False)
pq = pd.concat(per_q)
pq.to_csv(os.path.join(OUT, "q3_answers.csv"), index=False)
full = systems["full system: + query router"]
meta = dict(docs=len(full.docs), docs_by_kind=full.docs["kind"].value_counts().to_dict(),
            quarantined_station_months=len(full.quarantine),
            quarantine_rules=full.quarantine["violation"].value_counts().to_dict() if len(full.quarantine) else {},
            build_seconds_all_four=round(build_s, 1), golden=len(G),
            golden_by_type=pd.Series([q["type"] for q in G]).value_counts().to_dict())
json.dump(meta, open(os.path.join(OUT, "q3_meta.json"), "w"), indent=1)
print(tab.round(3).to_string())
print(meta)
