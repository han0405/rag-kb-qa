"""A small LangGraph agent for the Citi Bike assistant.

    route --(tool call)--> tools --(records)--> answer --> END
      ^                      |
      +---(NO_RECORD, once)--+
    route --(no tool)--> give_up --> END
    (out-of-scope questions are stopped before the graph by the scope guard in q3/system.py)

The LLM picks the tool (or none). The as_of date comes from the graph state, not from the model, so the
freshness filter cannot be bypassed. The answer node reuses llm.generate: numbered evidence, [n] citations,
citation, number and length checks, one retry, then abstain.
"""
import os
import sys
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from llm import config                             # noqa: E402
from llm.client import OllamaClient                # noqa: E402
from llm.generate import generate_cited            # noqa: E402

from .tools import TOOL_SPECS, CitiBikeTools       # noqa: E402
from system import OUT_OF_SCOPE                    # noqa: E402  (q3/system.py, on the path via .tools)

# Declining is left to the scope guard: with a "reply NO_TOOL when out of scope" option, qwen2.5:3b also
# declined questions the records answer (see README).
ROUTER_PROMPT = """You answer questions about New York City Citi Bike trip records by calling a tool.
Always call exactly one tool and pass the user's question unchanged."""

ANSWER_RULE = ("The evidence is published Citi Bike trip records and NOAA weather. Answer only for the station, "
               "month or day the question names. Example answer: 5,210 trips started at W 21 St & 6 Ave in March "
               "2026 [1].")
MAX_TOOL_CALLS = 2


class State(TypedDict):
    question: str
    as_of: str
    messages: Annotated[list, add_messages]
    tool_calls: list          # [(tool name, argument)] in order
    evidence: list
    result: dict


def abstain(why):
    return {"answer": f"I can't answer that from the Citi Bike records ({why}).", "citations": [],
            "abstained": True, "confidence": 0.0}


class CitiBikeAgent:
    def __init__(self, router_llm=None, answer_client=None, tools: CitiBikeTools = None, model_query=False):
        """model_query=False passes the user's question to the tool (the model only picks the tool);
        True passes the query the model wrote."""
        self.model_query = model_query
        if router_llm is None:
            from langchain_ollama import ChatOllama
            router_llm = ChatOllama(model=config.MODEL, base_url=config.HOST, temperature=0, seed=config.SEED,
                                    num_ctx=config.NUM_CTX, num_predict=config.MAX_TOKENS).bind_tools(TOOL_SPECS)
        self.router_llm = router_llm
        self.answer_client = answer_client or OllamaClient()
        self.tools = tools or CitiBikeTools()
        self.graph = self._build()

    # nodes
    def route(self, s: State):
        msg = self.router_llm.invoke([SystemMessage(ROUTER_PROMPT)] + s["messages"])
        return {"messages": [msg]}

    def run_tools(self, s: State):
        msg = s["messages"][-1]
        out, calls, ev = [], list(s["tool_calls"]), list(s["evidence"])
        for tc in msg.tool_calls[:1]:                  # one tool per step
            written = (tc["args"] or {}).get("question") or s["question"]
            arg = written if self.model_query else s["question"]
            text, recs = self.tools.call(tc["name"], arg, s["as_of"])
            calls.append((tc["name"], written))
            ev += recs
            out.append(ToolMessage(content=text, tool_call_id=tc["id"]))
        return {"messages": out, "tool_calls": calls, "evidence": ev}

    def answer(self, s: State):
        ev = list({e["chunk_id"]: e for e in s["evidence"]}.values())
        shown = {e["chunk_id"] for e in ev}

        def check(cites):
            return [c for c in cites if c not in shown or next(e for e in ev if e["chunk_id"] == c)
                    ["current_from"] > s["as_of"]]

        g = generate_cited(self.answer_client, s["question"], ev, ANSWER_RULE, check)
        if not g["ok"]:
            return {"result": abstain(g["reason"])}
        return {"result": {"answer": g["answer"], "citations": g["citations"], "abstained": False,
                           "confidence": 1.0}}

    def give_up(self, s: State):
        last = s["messages"][-1]
        why = "no tool fits the question" if isinstance(last, AIMessage) and not s["tool_calls"] else \
            (last.content.replace("NO_RECORD: ", "") if isinstance(last, ToolMessage) else "no record found")
        return {"result": abstain(why)}

    # edges
    @staticmethod
    def after_route(s: State):
        last = s["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else "give_up"

    @staticmethod
    def after_tools(s: State):
        if s["evidence"]:
            return "answer"
        return "route" if len(s["tool_calls"]) < MAX_TOOL_CALLS else "give_up"

    def _build(self):
        g = StateGraph(State)
        g.add_node("route", self.route)
        g.add_node("tools", self.run_tools)
        g.add_node("answer", self.answer)
        g.add_node("give_up", self.give_up)
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self.after_route, ["tools", "give_up"])
        g.add_conditional_edges("tools", self.after_tools, ["answer", "route", "give_up"])
        g.add_edge("answer", END)
        g.add_edge("give_up", END)
        return g.compile()

    def run(self, question, as_of):
        """Returns the final state: result, tool_calls, evidence, messages."""
        if OUT_OF_SCOPE.search(question):           # same input guard as the shipped assistant
            return {"result": abstain("the records hold completed trips per station and day, not this"),
                    "tool_calls": [], "evidence": [], "messages": [], "guarded": True}
        return self.graph.invoke({"question": question, "as_of": as_of, "messages": [HumanMessage(question)],
                                  "tool_calls": [], "evidence": [], "result": {}})

    def answer_fn(self, question, as_of):
        return self.run(question, as_of)["result"]
