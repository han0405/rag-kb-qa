"""Evaluate the LangGraph agent on the 31 Citi Bike golden questions against the rule-based router.

Run from the repository root:  python -m agent.evaluate
Writes agent/outputs/agent_comparison.csv and agent/outputs/agent_answers.csv.

Correct tool = the tool the rule router uses: stats_lookup when its keyed parser handles the question,
retrieve otherwise. Questions stopped by the scope guard never reach the agent and are left out of the tool
metric. Latency: one timed pass after 3 warmup calls, for every row.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "q3"))
import hw5lib as H                                   # noqa: E402
from agent.graph import CitiBikeAgent                # noqa: E402
from agent.tools import CitiBikeTools                # noqa: E402
from llm.client import OllamaClient                  # noqa: E402
from q3.llm_system import CitiBikeLLMAssistant      # noqa: E402
from system import OUT_OF_SCOPE, CitiBikeAssistant  # noqa: E402

OUT = os.path.join(ROOT, "agent", "outputs")


def gold_tool(rule: CitiBikeAssistant, q):
    if OUT_OF_SCOPE.search(q["question"]):
        return "guard"
    return "stats_lookup" if rule._route(q["question"], q["as_of"]) is not None else "retrieve"


def summarize(name, s, extra=None):
    print(f"{name:52s} acc={s['accuracy']:.3f} cite_prec={s['citation_precision']:.3f} "
          f"p95={s['latency_p95_ms']:.0f}ms {extra or ''}", flush=True)
    return dict(system=name, n=s["n"], accuracy=s["accuracy"], citation_precision=s["citation_precision"],
                abstain_recall=s["abstain_recall"], abstain_rate_answerable=s["abstain_rate_answerable"],
                stale_answer_rate=s["stale_answer_rate"], errors=s["errors"], p50_ms=s["latency_p50_ms"],
                p95_ms=s["latency_p95_ms"], **(extra or {}))


def main():
    client = OllamaClient()
    if not client.available():
        sys.exit(f"Ollama model {client.model} is not available. Run: ollama pull {client.model}")
    client.chat([{"role": "user", "content": "ok"}])
    os.makedirs(OUT, exist_ok=True)
    G = H.load_golden(path=os.path.join(ROOT, "q3", "golden.jsonl"))
    rule = CitiBikeAssistant(router=True)
    gold = {q["qid"]: gold_tool(rule, q) for q in G}
    by_q = {q["question"]: q["qid"] for q in G}
    rows, frames = [], []

    for name, fn in [("rule router, extractive (shipped)", rule.answer),
                     (f"rule router, LLM answer ({client.model})", CitiBikeLLMAssistant(client).answer)]:
        for q in G[:3]:
            fn(q["question"], q["as_of"])
        s, df = H.evaluate_answers(fn, G, verbose=False)
        rows.append(summarize(name, s))
        frames.append(df.assign(system=name))

    tools = CitiBikeTools(rule)
    for model_query in (False, True):
        agent = CitiBikeAgent(answer_client=client, tools=tools, model_query=model_query)
        name = f"LangGraph agent ({client.model}), " + ("model-written tool query" if model_query
                                                         else "user question passed to tool")
        trace = {}

        def fn(question, as_of, agent=agent, trace=trace):
            st = agent.run(question, as_of)
            trace[by_q.get(question)] = st["tool_calls"]
            return st["result"]

        for q in G[:3]:
            fn(q["question"], q["as_of"])
        s, df = H.evaluate_answers(fn, G, verbose=False)
        df["gold_tool"] = df["qid"].map(gold)
        df["tool_calls"] = df["qid"].map(lambda k: trace.get(k, []))
        df["first_tool"] = df["tool_calls"].map(lambda t: t[0][0] if t else "none")
        reach = df[df["gold_tool"] != "guard"]
        extra = dict(tool_choice_acc=float((reach["first_tool"] == reach["gold_tool"]).mean()),
                     n_tool_scored=len(reach),
                     first_tool_counts=reach["first_tool"].value_counts().to_dict(),
                     mean_tool_calls=float(reach["tool_calls"].map(len).mean()))
        rows.append(summarize(name, s, extra))
        frames.append(df.assign(system=name))

    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(OUT, "agent_comparison.csv"), index=False)
    pd.concat(frames).to_csv(os.path.join(OUT, "agent_answers.csv"), index=False)
    print(tab.drop(columns=["first_tool_counts"], errors="ignore").round(3).to_string())


if __name__ == "__main__":
    main()
