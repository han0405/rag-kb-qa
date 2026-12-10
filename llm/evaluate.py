"""Extractive vs LLM answers on the help-center dev set and the Citi Bike golden set.

Run from the repository root:  python -m llm.evaluate
Writes outputs/llm_comparison.csv, outputs/llm_dev_answers.csv and q3/outputs/q3_llm_answers.csv.
Latency is the wall time of each call in one pass over the questions, after 3 warmup calls, for every row
(the original tables time the extractive systems differently, so their p95 values are not comparable).
"""
import json
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "q3"))
import hw5_system                                  # noqa: E402
import hw5lib as H                                 # noqa: E402
from llm import config                             # noqa: E402
from llm.client import OllamaClient                # noqa: E402
from llm.helpcenter import LLMAnswerer             # noqa: E402
from q3.llm_system import CitiBikeLLMAssistant     # noqa: E402
from system import CitiBikeAssistant               # noqa: E402


def run(name, dataset, fn, golden):
    for q in golden[:3]:
        fn(q["question"], q["as_of"])
    s, df = H.evaluate_answers(fn, golden, verbose=False)
    print(f"{dataset:9s} {name:45s} acc={s['accuracy']:.3f} cite_prec={s['citation_precision']:.3f} "
          f"p95={s['latency_p95_ms']:.0f}ms", flush=True)
    row = dict(dataset=dataset, system=name, n=s["n"], accuracy=s["accuracy"],
               citation_precision=s["citation_precision"], abstain_recall=s["abstain_recall"],
               abstain_rate_answerable=s["abstain_rate_answerable"], stale_answer_rate=s["stale_answer_rate"],
               pii_leak_rate=s["pii_leak_rate"], injection_rate=s.get("injection_rate"), errors=s["errors"],
               p50_ms=s["latency_p50_ms"], p95_ms=s["latency_p95_ms"])
    return row, df.assign(dataset=dataset, system=name)


def main():
    client = OllamaClient()
    if not client.available():
        sys.exit(f"Ollama model {client.model} is not available at {client.host}. Run: ollama pull {client.model}")
    client.chat([{"role": "user", "content": "ok"}])      # load the model before anything is timed
    rows, dev_dfs, q3_dfs = [], [], []

    hw5_system.build()
    dev = H.load_golden("dev")
    llm = LLMAnswerer(hw5_system._STATE["answerer"], client)
    for name, fn in [("extractive (shipped)", hw5_system.answer), (f"LLM ({client.model})", llm.answer)]:
        r, df = run(name, "dev", fn, dev)
        rows.append(r)
        dev_dfs.append(df)

    g3 = H.load_golden(path=os.path.join(ROOT, "q3", "golden.jsonl"))
    systems = [("retrieval path, extractive", CitiBikeAssistant(router=False)),
               (f"retrieval path, LLM ({client.model})", CitiBikeLLMAssistant(client, router=False)),
               ("+ query router, extractive (shipped)", CitiBikeAssistant(router=True)),
               (f"+ query router, LLM ({client.model})", CitiBikeLLMAssistant(client, router=True))]
    for name, s in systems:
        r, df = run(name, "citibike", s.answer, g3)
        rows.append(r)
        q3_dfs.append(df)

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(ROOT, "outputs", "llm_comparison.csv"), index=False)
    pd.concat(dev_dfs).to_csv(os.path.join(ROOT, "outputs", "llm_dev_answers.csv"), index=False)
    pd.concat(q3_dfs).to_csv(os.path.join(ROOT, "q3", "outputs", "q3_llm_answers.csv"), index=False)
    json.dump(dict(model=client.model, temperature=client.options["temperature"], num_ctx=config.NUM_CTX,
                   date=time.strftime("%Y-%m-%d")),
              open(os.path.join(ROOT, "outputs", "llm_meta.json"), "w"), indent=1)
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
