"""Agentic layer on top of the existing FilingsQA retriever/generator.

    Retriever -> Answerer -> Verifier --grounded--> Finalize
        ^                        |
        |____ not grounded ______|  (rewritten query + feedback, bounded retries)

Pattern adapted from fluiz7/grounded-rag (MIT), re-implemented on FAISS + BGE + Ollama.
"""
import json
import re
from typing import TypedDict

import ollama
from langgraph.graph import END, START, StateGraph

from api.generate import Generator
from api.retrieval import Retriever
from config.settings import LLM_MODEL, OLLAMA_HOST

REFUSAL = "I don't have enough information in the retrieved filings to answer that."
MAX_RETRIES = 2

CRITIC_PROMPT = """You are a strict verifier of answers about SEC filings.
Decide whether EVERY claim in the ANSWER is supported by the CONTEXT.
Reply with one JSON object only:
{{"grounded": true or false,
  "unsupported_claims": ["..."],
  "query": "<if not grounded, a better search query for the missing evidence, else empty>"}}

QUESTION: {question}

CONTEXT:
{context}

ANSWER: {answer}"""

REWRITE_PROMPT = """The SEC filing excerpts retrieved for this question did not contain the answer.
Queries already tried: {tried}
Write ONE different search query (company name, deal terms, synonyms) likely to find it.
Reply with the query only.

QUESTION: {question}"""

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


class State(TypedDict, total=False):
    question: str
    query: str
    queries_tried: list
    contexts: list
    answer: str
    draft: str
    feedback: str
    critique: str
    grounded: bool
    attempts: int


def _key(c):
    return (c["accession_number"], c["item"], c["text"][:80])


def unsupported_numbers(answer, contexts):
    """Deterministic check: every number in the answer must appear in the retrieved text."""
    haystack = " ".join(c["text"] for c in contexts).replace(",", "")
    return [n for n in _NUM.findall(answer) if n.replace(",", "").rstrip(".") not in haystack]


def _chat_json(client, prompt):
    out = client.chat(model=LLM_MODEL, format="json", options={"temperature": 0},
                      messages=[{"role": "user", "content": prompt}])["message"]["content"]
    try:
        data = json.loads(out)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}  # fail closed: no verdict == not grounded


def build_graph(retriever: Retriever, generator: Generator, top_k: int = 5):
    client = ollama.Client(host=OLLAMA_HOST)

    def retrieve(s: State):
        query = s.get("query") or s["question"]
        seen = {_key(c) for c in s.get("contexts", [])}
        fresh = [c for c in retriever.search(query, top_k=top_k) if _key(c) not in seen]
        merged = (s.get("contexts", []) + fresh)[: 2 * top_k]
        return {"contexts": merged, "attempts": s.get("attempts", 0) + 1,
                "queries_tried": s.get("queries_tried", []) + [query]}

    def answer(s: State):
        q = s["question"]
        if s.get("feedback"):
            q += f"\n(Your previous answer was rejected: {s['feedback']} Fix this.)"
        return {"answer": generator.generate(q, s["contexts"])}

    def verify(s: State):
        ans, ctxs = s["answer"], s["contexts"]
        if "don't have enough information" in ans.lower():
            tried = s.get("queries_tried", [])
            new_q = client.chat(model=LLM_MODEL, options={"temperature": 0}, messages=[{
                "role": "user",
                "content": REWRITE_PROMPT.format(question=s["question"], tried=tried)},
            ])["message"]["content"].strip().strip("\"'")
            return {"grounded": False, "critique": "answerer found nothing; rewriting query",
                    "feedback": "", "query": new_q if new_q not in tried else s["question"]}
        bad = unsupported_numbers(ans, ctxs)
        if bad:
            return {"grounded": False, "draft": ans, "query": s["question"],
                    "feedback": f"these figures do not appear in the sources: {bad}",
                    "critique": f"numeric check failed: {bad}"}
        ctx_text = "\n\n".join(f"[{i+1}] {c['company_name']} | {c['item']}\n{c['text']}"
                               for i, c in enumerate(ctxs))
        v = _chat_json(client, CRITIC_PROMPT.format(question=s["question"], context=ctx_text, answer=ans))
        claims = v.get("unsupported_claims") or []
        grounded = v.get("grounded") is True and not claims
        return {"grounded": grounded, "critique": json.dumps(v),
                "draft": "" if grounded else ans,
                "feedback": "" if grounded else "unsupported claims: " + "; ".join(map(str, claims)),
                "query": v.get("query") or s["question"]}

    def finalize(s: State):
        return {} if s.get("grounded") else {"answer": REFUSAL}

    def route(s: State):
        return "finalize" if s.get("grounded") or s.get("attempts", 0) > MAX_RETRIES else "retrieve"

    g = StateGraph(State)
    g.add_node("retrieve_node", retrieve)
    g.add_node("answer_node", answer)
    g.add_node("verify_node", verify)
    g.add_node("finalize_node", finalize)
    g.add_edge(START, "retrieve_node")
    g.add_edge("retrieve_node", "answer_node")
    g.add_edge("answer_node", "verify_node")
    g.add_conditional_edges(
        "verify_node", route,
        {"retrieve": "retrieve_node", "finalize": "finalize_node"},
    )
    g.add_edge("finalize_node", END)
    return g.compile()
