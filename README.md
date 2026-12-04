# FilingsQA

Fully local question answering over SEC 8-K filings, with an agentic verification layer that checks answers against the retrieved filings before returning them. No paid APIs.

**Stack:** Python · FAISS · BGE-small embeddings · Ollama (Qwen2.5-3B) · LangGraph · FastAPI

## How it works

```
Question -> Retriever -> Answerer -> Verifier --grounded--> Answer
                ^                       |
                |___ not grounded ______|  (rewritten query + feedback, max 2 retries)
                                        |
                                        '-- still not grounded --> Refusal
```

- **Retriever:** BGE-small embeddings, FAISS top-k search over chunked 8-K items. Results from retries are merged and deduplicated.
- **Answerer:** Qwen2.5-3B via Ollama, instructed to answer only from the retrieved text.
- **Verifier:** (1) a deterministic check that every number in the answer appears in the retrieved text, then (2) an LLM pass that checks each claim against the context. A malformed verifier reply counts as "not grounded".
- **Retry / refusal:** if the answer isn't grounded or nothing was found, the query is rewritten and retrieval runs again. After the retry budget, the system refuses rather than return an unverified answer.

## Results

Hand-built golden set of 10 questions over 8-K filings, run locally with Qwen2.5-3B.

| System | Correct | Median latency | p95 latency |
|---|---|---|---|
| Baseline RAG (`/ask`) | 10/10 | 78 s | 92 s |
| Agentic RAG (`/ask_agentic`) | 10/10 | 177 s | 195 s |

Latency was measured on a laptop with about 2 GB of free RAM, so absolute times will be lower on a GPU. 9 of 10 questions passed verification on the first attempt; 1 (q03) needed a second retrieval round and was then verified. Rejection reasons were not logged in this run.

Example refusal (a company that is not in the index), after 3 retrieval rounds with rewritten queries:

```json
{"question": "What was the base purchase price for Acme Robotics?",
 "answer": "I don't have enough information in the retrieved filings to answer that.",
 "grounded": false, "attempts": 3}
```

## Run it

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
python -m ingest.build_index          # build the FAISS index (needs SEC_USER_AGENT in .env)
uvicorn api.main:app --reload
# POST /ask (baseline) or /ask_agentic (with verification) at http://127.0.0.1:8000/docs
```

Evaluation: `python -m eval.run_generation`, `python -m eval.run_agentic`, `python score.py`.

## Limitations

- The golden set is small (10 questions) and every question is answerable, so it measures correctness, not hallucination resistance.
- The numeric check confirms a number appears somewhere in the retrieved text, not that it belongs to the right company or deal.
- A 3B model verifying its own answers can be biased; a separate, larger verifier model is a natural next experiment.
- Latency is higher for the agentic path because of extra model calls and retries.

## Credits

The retrieve, answer and critique loop pattern is adapted from [fluiz7/grounded-rag](https://github.com/fluiz7/grounded-rag) (MIT), re-implemented here on FAISS, BGE and Ollama.
