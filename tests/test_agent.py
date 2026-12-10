"""Tests for the LangGraph agent. A scripted router and answer client stand in for Ollama."""
import json
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
pytest.importorskip("langgraph")
from langchain_core.messages import AIMessage  # noqa: E402

from agent.graph import CitiBikeAgent  # noqa: E402
from agent.tools import CitiBikeTools  # noqa: E402

G = {json.loads(l)["qid"]: json.loads(l) for l in open(os.path.join(ROOT, "q3", "golden.jsonl"))}


class Router:
    """Returns a tool call for each scripted tool name; None means no tool."""
    def __init__(self, *names, query=None):
        self.names, self.query, self.n = list(names), query, 0

    def invoke(self, messages):
        name = self.names.pop(0)
        self.n += 1
        if name is None:
            return AIMessage(content="I can't help.")
        q = self.query or messages[1].content          # messages[0] is the system prompt
        return AIMessage(content="", tool_calls=[{"name": name, "args": {"question": q}, "id": f"c{self.n}"}])


class Answer:
    def __init__(self, text):
        self.text = text

    def chat(self, messages, json_mode=False):
        return self.text


@pytest.fixture(scope="module")
def tools():
    return CitiBikeTools()


def test_stats_lookup_returns_the_record(tools):
    q = G["Q001"]
    text, recs = tools.stats_lookup(q["question"], q["as_of"])
    assert [r["doc_id"] for r in recs] == q["gold_doc_ids"] and q["answer_key"] in text


def test_stats_lookup_respects_freshness(tools):
    q = G["Q025"]                       # month not published yet on as_of
    text, recs = tools.stats_lookup(q["question"], q["as_of"])
    assert recs == [] and text.startswith("NO_RECORD")


def test_agent_answers_with_citation(tools):
    q = G["Q001"]
    agent = CitiBikeAgent(router_llm=Router("stats_lookup"),
                          answer_client=Answer(f"{q['answer_key']} trips started there [1]."), tools=tools)
    st = agent.run(q["question"], q["as_of"])
    assert st["tool_calls"][0][0] == "stats_lookup"
    assert not st["result"]["abstained"] and st["result"]["citations"] == [q["gold_doc_ids"][0] + "#c0"]


def test_agent_falls_back_once_then_abstains(tools):
    q = G["Q023"]                       # no such station: both tools find nothing
    router = Router("stats_lookup", "retrieve", "retrieve")
    st = CitiBikeAgent(router_llm=router, answer_client=Answer("x [1]."), tools=tools).run(q["question"], q["as_of"])
    assert st["result"]["abstained"] and len(st["tool_calls"]) <= 2


def test_scope_guard_runs_before_the_agent(tools):
    router = Router()                   # would fail if called
    st = CitiBikeAgent(router_llm=router, answer_client=Answer("x"), tools=tools).run(
        G["Q026"]["question"], G["Q026"]["as_of"])
    assert st["result"]["abstained"] and router.n == 0


def test_no_tool_means_abstain(tools):
    q = G["Q001"]
    st = CitiBikeAgent(router_llm=Router(None), answer_client=Answer("x"), tools=tools).run(q["question"], q["as_of"])
    assert st["result"]["abstained"] and st["tool_calls"] == []
