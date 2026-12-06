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

## Data

- The help-center articles, tickets and questions in `data/` are synthetic. The company and customers are invented.
- Citi Bike System Data, https://citibikenyc.com/system-data. The raw trip files are not redistributed here.
- NOAA GHCN-Daily, station USW00094728 (Central Park), doi:10.7289/V5D21VHZ.
