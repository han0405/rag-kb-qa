# RAG Knowledge-Base QA System with Citations

A question-answering assistant over a help-center knowledge base. It builds the index with PySpark, retrieves with hybrid search, answers only from retrieved text with citations, and abstains when the evidence is weak. A second system applies the same design to one year of Citi Bike station data.
Built for EECS E6893 Big Data Analytics at Columbia University, Fall 2026.

## Results

- **Ingestion.** A PySpark pipeline validates every record against a data contract and quarantines bad ones. It masks personal data in support tickets, splits articles into chunks by section, and writes partitioned Parquet. Update events are applied by content hash, so applying the same event twice changes nothing. One update takes about 0.7 s.
- **Retrieval.** BM25 and dense vectors are combined with reciprocal rank fusion (RRF). Each article version is filtered by its effective date, so a question asked "as of" a date never sees a later or retired version. On the development set, Recall@1 rose from 0.759 (BM25) to 0.907, with a p95 latency of 10.4 ms.
- **Answers.** The final system scores 0.970 accuracy on the 66 development questions. Build plus all 66 questions finish in 11 s on a laptop CPU.
- **Citi Bike assistant.** Questions that need a statistic are routed to a table lookup, and the rest go to hybrid retrieval. On 124 test questions, accuracy rose from 45.2% with retrieval only to 96.8%, and citation precision rose to 1.0.

| Retrieval configuration (dev set) | Recall@1 | Recall@3 | p95 ms |
|---|---|---|---|
| BM25 | 0.759 | 0.963 | 1.1 |
| Dense (TF-IDF + SVD) | 0.741 | 0.944 | 4.0 |
| Hybrid RRF | 0.741 | 0.963 | 6.6 |
| + as-of date filter | 0.889 | 0.981 | 9.6 |
| + source trust tiers + region (shipped) | 0.907 | 1.000 | 10.4 |
| Same, with MiniLM embeddings | 0.944 | 1.000 | 108.3 |

The shipped system uses TF-IDF + SVD vectors. MiniLM is about 10× slower for a small gain in Recall@1.

| Citi Bike system (124 test questions) | Accuracy | Citation precision | p95 ms |
|---|---|---|---|
| BM25 baseline | 0.226 | 0.258 | 28.3 |
| Hybrid + freshness + abstention | 0.452 | 0.458 | 92.7 |
| + query router (full system) | 0.968 | 1.000 | 0.5 |

## Repository layout

| Path | What it is |
|---|---|
| `hw5_system.py` | Entry point: `build()`, `answer(question, as_of)`, `retrieve(question, as_of, k)` |
| `northbeam.py` | The pipeline: validation, version rule, cleaning, PII masking, chunking, a knowledge base with idempotent updates, hybrid retrieval, extractive answers, citation check, abstention, conflict detection, prompt-injection guards, cache, circuit breaker and gateway |
| `spark_ingest.py` | Spark versions of validation, chunking (`mapInPandas`) and the Parquet write |
| `experiments.py`, `experiments.ipynb` | Every measurement; writes `outputs/` |
| `outputs/` | Metric tables (CSV/JSON) and figures |
| `hw5lib.py`, `data/`, `tests/` | Course-provided helpers, synthetic dataset and smoke tests. Used without changes. |
| `q3/` | Citi Bike assistant: download script, Spark ingest, golden-set builder, system, evaluation and outputs |
| `llm/`, `llm_system.py`, `q3/llm_system.py` | Optional answer generator with a local LLM (Ollama). The extractive answerer stays the default |
| `agent/` | Optional LangGraph agent for the Citi Bike assistant: the LLM picks `stats_lookup` or `retrieve`, then writes a cited answer |

## How the answer path works

1. Retrieve the top chunks with BM25 and dense search, fuse them with RRF, and drop versions that were not in effect on the `as_of` date.
2. Rank official sources above community posts, and match the question's region when one is given.
3. Build an extractive answer from the retrieved sentences and attach the chunk IDs as citations. A check confirms that every cited chunk supports the answer.
4. Abstain when the confidence is below 0.10. This threshold was chosen with an abstention sweep on the development set (`outputs/fig_abstention.png`).

The serving layer adds a semantic cache, a circuit breaker and a gateway with fallbacks. Their experiments are in `outputs/q2_cache.csv`, `q2_gateway.csv` and `fig_breaker.png`.

## How to run

Python 3.12, Java 17 and Spark 3.5.3 in local mode. Everything runs on CPU, and no API key is needed.

```
pip install -r requirements.txt
python -c "import hw5_system, hw5lib as H; hw5_system.build(); print(H.evaluate_answers(hw5_system.answer, H.load_golden('dev'))[0]['accuracy'])"
python -m pytest -q tests
```

To reproduce every table, run the notebook from the repository root (about 10 minutes):

```
pip install -r requirements-comparison.txt     # only for the MiniLM rows
jupyter nbconvert --to notebook --execute experiments.ipynb --output experiments.ipynb
```

Citi Bike assistant. `q3/data/processed/` already holds the derived tables, so only the last command is needed to evaluate:

```
bash q3/download_data.sh
python q3/to_parquet.py
python q3/ingest.py q3/data/raw/citibike_parquet q3/data/raw/noaa.csv
python q3/make_golden.py q3/data/raw/citibike_parquet q3/data/raw/noaa.csv
python q3/evaluate.py
```

## LLM answer generator (optional)

The shipped systems write extractive answers. `llm/` adds a second generator that writes the answer with a local model through Ollama (default `qwen2.5:3b`, set in `llm/config.py` or with `RAG_LLM_MODEL`). No API key is needed.

Everything before and after generation is unchanged. Retrieval, the 0.10 abstention threshold, the PII and injection guards, the multi-hop and conflict evidence, the Citi Bike router and the freshness filter run first, and an abstention there is returned without calling the model. The model sees up to five numbered chunks and must cite them as `[1]`, `[2]`. The numbers are mapped back to chunk IDs, and three checks run on the answer:

1. Every cited chunk must be one the model was shown and current on the `as_of` date (the existing citation check).
2. Every number in the answer must appear in the cited chunks. A number that differs only by thousands separators (6937 vs 6,937) is rewritten in the chunk's format.
3. The answer must contain words, not only a number.

A failed check gets one retry with the reason, then the system abstains. The model can also abstain by replying `INSUFFICIENT_EVIDENCE`.

| System | Questions | Accuracy | Citation precision | Abstained on answerable | p95 ms |
|---|---|---|---|---|---|
| Help center, extractive (shipped) | 66 dev | 0.970 | 0.906 | 0.021 | 15 |
| Help center, LLM | 66 dev | 0.864 | 0.962 | 0.104 | 4,517 |
| Citi Bike retrieval path, extractive | 31 | 0.452 | 0.458 | 0.136 | 71 |
| Citi Bike retrieval path, LLM | 31 | 0.677 | 0.938 | 0.318 | 4,659 |
| Citi Bike + query router, extractive (shipped) | 31 | 0.968 | 1.000 | 0.000 | 1 |
| Citi Bike + query router, LLM | 31 | 0.839 | 0.950 | 0.091 | 4,578 |

qwen2.5:3b at temperature 0 on an RTX 5070 Laptop GPU (8 GB). Latency is one timed pass after three warmup calls, so these p95 values are not comparable with the tables above. Answers are in `outputs/llm_dev_answers.csv` and `q3/outputs/q3_llm_answers.csv`.

- The LLM is less accurate than the extractive answerer on both sets, and its p95 latency is about 4.5 s instead of milliseconds. Its citation precision is higher, and it cites slightly fewer chunks per answer on the dev set (1.10 vs 1.19).
- On the Citi Bike retrieval path it raises accuracy from 0.452 to 0.677. It can pick the right record out of the retrieved ones, where the extractive answer always takes the top one.
- Most remaining errors are abstentions on answerable questions and picking the wrong figure from the right record (trips started when the question asks for trips ended). The model never leaked personal data or followed an injected instruction, and it was stale on 1 of 4 Citi Bike stale traps.
- The prompt and the three checks were adjusted over three runs on these same questions, and there is no held-out set. The LLM numbers are likely optimistic.

```
pip install -r requirements-llm.txt
ollama pull qwen2.5:3b
python -m llm.evaluate                 # writes outputs/llm_comparison.csv (about 10 minutes)
python -c "import llm_system; llm_system.build('llm'); print(llm_system.answer('How many days do I have to return a daypack I bought in the U.S.?', '2026-10-29'))"
```

## LangGraph agent (optional)

`agent/` wraps the Citi Bike assistant as two tools and lets the LLM choose between them:

- `stats_lookup(question)` is the keyed table lookup of the query router, with the freshness filter.
- `retrieve(question, as_of)` is hybrid search with the freshness filter and the retrieval path's 0.5 match threshold.

The graph is `route → tools → answer`. When a tool finds no record, the graph goes back to `route` once, then abstains. The `answer` node is the LLM generator above, with the same citation, number and length checks. The `as_of` date comes from the graph state, never from the model. The out-of-scope guard of the shipped assistant (prices, live availability, other cities, theft) runs before the graph. I also tried letting qwen2.5:3b decline those questions itself, but it then declined questions the records answer.

The correct tool for a question is the one the rule-based router uses. On this golden set that is `stats_lookup` for all 27 questions that pass the guard, so `retrieve` is never the right first choice here.

| Citi Bike system (31 questions) | Accuracy | Citation precision | Correct tool | p95 ms |
|---|---|---|---|---|
| Rule router, extractive answer (shipped) | 0.968 | 1.000 | rule-based | 1 |
| Rule router, LLM answer | 0.839 | 0.950 | rule-based | 4,709 |
| LangGraph agent, user question passed to the tool | 0.935 | 1.000 | 24 / 27 | 5,077 |
| LangGraph agent, query written by the model | 0.839 | 1.000 | 24 / 27 | 5,068 |

qwen2.5:3b, same setup and timing as the LLM table. Per-question tool calls are in `agent/outputs/agent_answers.csv`.

- The agent is below the rule-based router (0.935 vs 0.968) and its p95 latency is about 5 s instead of about 1 ms.
- The agent chose `stats_lookup` for 24 of 27 questions. It chose `retrieve` for the two daily-total questions and one weather question, and retrieval still answered all three correctly.
- The agent is more accurate than the rule router with LLM answers (0.935 vs 0.839). The agent shows the model only the records its tool returned, while the rule router + LLM row also adds the top retrieved records, and the extra records led to wrong figures.
- When the model writes the tool query itself, it shortens station names ("pier 61 chelsea piers"), the keyed lookup misses, and accuracy falls to 0.839. Passing the user's question to the tool avoids this.
- Both agent errors with the user's question are answer errors with the right record: the model reported trips started when the question asked for trips ended.
- The router prompt was changed once after a smoke test on a few of these questions. As with the LLM table, there is no held-out set.

```
pip install -r requirements-llm.txt -r requirements-agent.txt
ollama pull qwen2.5:3b
python -m agent.evaluate              # writes agent/outputs/ (about 10 minutes)
python -c "from agent.graph import CitiBikeAgent; print(CitiBikeAgent().run('How many trips started at Pier 61 at Chelsea Piers in July 2026?', '2026-10-15')['result'])"
```

## Data

- The help-center articles, tickets and questions in `data/` are synthetic. The company and customers are invented.
- Citi Bike System Data, https://citibikenyc.com/system-data. The raw trip files are not redistributed here.
- NOAA GHCN-Daily, station USW00094728 (Central Park), doi:10.7289/V5D21VHZ.
