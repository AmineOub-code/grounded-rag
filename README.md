# grounded-rag

**A local, evaluable RAG for technical documentation. Every answer cites its source, or the system says it does not know.**

> 🇫🇷 *Assistant de questions-réponses sur de la documentation technique (manuels, procédures, codes d'erreur), 100 % local. Chaque réponse cite le document, la section et l'extrait exact qui la justifient. Si l'information n'est pas dans la documentation, le système refuse de répondre au lieu d'inventer. Tout est mesuré.*

| 40 questions on a fictional robot manual | Correct, out of 30 | Wrong | Refused although the answer exists | Correct refusals, out of 10 | Median time |
|---|---|---|---|---|---|
| **qwen2.5 7B**, citations checked | **27** | 1 | 2 | **10** | 22 s |
| qwen2.5 3B, citations checked | 19 | 0 | 11 | 10 | 19 s |
| No LLM, sentences copied from the manual | 20 | 1 | 9 | 9 | 2 ms |

Open models run by Ollama on a GitHub machine without a GPU ([run](https://github.com/AmineOub-code/grounded-rag/actions/runs/51871934994), 26 December 2026). Small set, written by the author: read it as an order of magnitude. [What failed, and why](#with-a-real-llm).

In industry, a wrong answer from a documentation assistant is worse than no answer: a technician who reads "brake distance < 2 m" instead of "< 0.9 m" makes a bad decision. This project treats RAG as an engineering problem:

1. **Chunk** with the document's structure: heading-aware sections, sliding windows or parent-child chunks; YAML front matter becomes metadata you can **filter** on.
2. **Understand the query**: normalisation, metadata-filter extraction (rules, LLM or your own plugin), optional LLM **rewriting**, **multi-query** expansion and **HyDE**.
3. **Retrieve** with BM25 (written from scratch) + embeddings (offline n-grams, multilingual e5, or an API), fused with **RRF** or a **weighted** sum, optionally diversified with **MMR**; then **rerank** with a cross-encoder.
4. **Generate** with any OpenAI-compatible LLM (vLLM, Ollama, **Mistral** preset) under a **JSON schema**: `{answerable, answer, citations[{source, quote}]}`, streaming included.
5. **Verify** every citation (the quote must be in its passage, numbers included) and check the other sentences of the answer against it (claim-level faithfulness: word overlap by default, NLI or LLM judge in option; see the limits below). If not, one corrective retry, then the system abstains.
6. **Measure** everything: retrieval (Recall@k, MRR, nDCG), RAGAS-style end-to-end metrics (context precision/recall, faithfulness, answer relevancy/correctness, refusals, latency, tokens and cost), and an **ablation** runner that changes one component at a time.
7. **Observe**: every answer can carry a per-stage trace (timings, retrieved passages and scores, token counts), in the CLI (`--trace`) and the API (`"trace": true`).

```text
$ grounded-rag ask "Comment réarmer le robot après un arrêt d'urgence ?"

✔ [grounded] Pour réarmer, tourner le bouton dans le sens horaire, vérifier que la zone est dégagée,
puis appuyer sur le bouton bleu RESET pendant 2 secondes. ...

  [1] 01_securite.md · AMR-200 – Consignes de sécurité > Arrêt d'urgence
      « Pour réarmer, tourner le bouton dans le sens horaire, vérifier que la zone est dégagée, puis
        appuyer sur le bouton bleu RESET pendant 2 secondes. »

$ grounded-rag ask "Quel est le prix du robot ?"

∅ [refused] The documentation provided does not answer this question.
```

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
      A[PDF / Markdown<br/>+ YAML front matter] --> B[Chunking<br/>markdown · sliding · parent-child<br/>metadata kept]
      B --> C[BM25<br/>from scratch]
      B --> D[Embeddings<br/>n-grams · e5 · API<br/>on-disk cache]
    end
    subgraph Query
      Q[Question] --> N[Normalise +<br/>filter extraction]
      N --> W[Rewrite · multi-query · HyDE<br/>optional LLM]
    end
    W --> C & D
    C & D --> E[Fusion RRF / weighted<br/>+ metadata filters + MMR]
    E --> K[Cross-encoder rerank<br/>top-N → top-k]
    K --> P[Parent expansion]
    P --> F[LLM, JSON schema<br/>Mistral · vLLM · Ollama · extractive]
    F --> G{Quotes in their passage?<br/>Every claim supported?}
    G -- yes --> H[✔ Grounded answer<br/>+ citations + trace]
    G -- no --> R[1 corrective retry] --> G2{verified?}
    G2 -- yes --> H
    G2 -- no --> I[⚠ Abstain]
    F -- answerable=false --> J[∅ Refuse]
```

## Quick start (offline, no GPU, ~2 s)

```bash
git clone https://github.com/AmineOub-code/grounded-rag && cd grounded-rag
pip install -e ".[dev]"
grounded-rag ask "Que signifie le code E-214 ?" --trace          # answer + per-stage timings and scores
grounded-rag search "réarmer après un arrêt d'urgence" --mmr 0.7  # passages the LLM would receive
grounded-rag ask "Recharge de la batterie ?" --filter doc=03_batterie.md
grounded-rag eval --compare --ragas --out reports/my_eval.md   # retrieval + RAGAS-style metrics
grounded-rag ablate --out reports/my_ablation.md               # one component changed at a time
pytest -q
```

Use your own documents: `grounded-rag --corpus path/to/your/pdfs ask "..."`. Any config value can be overridden from the command line: `--set retrieval.mode=bm25 --set chunking.strategy=parent_child`.

### With Mistral

```bash
export MISTRAL_API_KEY=...            # read from the environment only, never written in a file or a log
grounded-rag -c configs/mistral.yaml ask "Comment réarmer le robot ?" --stream --trace
grounded-rag -c configs/mistral.yaml eval --ragas --judge --out reports/eval_mistral.md
grounded-rag -c configs/full.yaml ask "Que faire si le robot affiche E-214 ?"   # e5 + reranker + multi-query + Mistral
```

### With a local LLM and dense multilingual embeddings

```bash
pip install -e ".[dense,api]"
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000        # or: ollama pull qwen2.5:7b
grounded-rag -c configs/local-llm.yaml ask "Que faire en cas de code F-450 ?"
grounded-rag -c configs/local-llm.yaml serve            # POST /ask, /ask/stream (SSE), /search, GET /health
```

Or everything in containers (GPU required for vLLM): `docker compose up`.

## Results on the demo set

The demo corpus is a **fictional** manual for an autonomous mobile robot, "AMR-200" (6 documents: safety, ROS 2 navigation, battery, maintenance, error codes, fleet API). It is fictional on purpose: the model cannot have seen it during pre-training, so any correct answer must come from retrieval. The evaluation set has **40 questions**: 30 answerable (factual, paraphrased, identifiers such as `E-214`, and 3 in English) and **10 that the documentation does not answer** (price, stairs, 5G…).

Measured with the default offline configuration (`reports/eval_offline_baseline.md`, reproducible with `grounded-rag eval --compare --sweep 0.3 0.4 0.5 0.6 0.7`):

| Retrieval | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 76.7 % | 90.0 % | 93.3 % | 0.823 |
| Embeddings (char n-gram TF-IDF) | **86.7 %** | **100 %** | **100 %** | **0.917** |
| Hybrid (RRF) | 80.0 % | 86.7 % | 90.0 % | 0.842 |

| Extractive answers, abstention threshold | Correct answers | False refusals | Grounded but wrong | Correct refusals |
|---|---|---|---|---|
| 0.3 | 73.3 % | 20.0 % | 6.7 % | 90 % |
| **0.4 (default)** | 66.7 % | 30.0 % | **3.3 %** | 90 % |
| 0.5 | 60.0 % | 36.7 % | 3.3 % | 90 % |
| 0.7 | 40.0 % | 56.7 % | 3.3 % | 90 % |

Median latency of the offline pipeline: about 2 ms per question on CPU (retrieval + extractive answer, measured in a cloud container).

### What the numbers say

- **The threshold is a safety dial.** Lowering it answers more questions but doubles the share of wrong answers (3.3 % → 6.7 %). For maintenance documentation, I chose 0.4: a refusal costs a look in the manual, a wrong answer can cost a machine. This value was chosen on the same 40 questions, so treat it as a starting point, not a tuned result.
- **Hybrid is not automatically better.** On this small French corpus, character n-grams already capture exact identifiers, so adding BM25 through RRF slightly hurts. The default config therefore uses the best measured mode. With real dense embeddings the balance changes, which is why `--compare` exists: measure on your corpus, don't assume.
- **Known failures, kept visible on purpose:**
  - **The default claim check is word overlap, not understanding.** Its first version accepted *"Ne jamais appuyer sur le bouton bleu RESET"* against a manual that says to press it: 30 hand-written contradictions out of 30 passed. It now compares negations and a few opposites (colours, left/right, max/min) clause by clause: 8 out of 30 still pass (for example *"mode automatique"* instead of *"mode manuel"*), and 2 faithful sentences out of 32 are wrongly refused. Do not rely on it alone for safety instructions: use `kind: llm` or `kind: nli`, then have a person check.
  - *"Quelle est la durée de la garantie des moteurs ?"* is answered with the **battery** warranty: lexically close, semantically wrong. This is the 1 unanswerable question out of 10 that slips through. Fixing it needs an LLM that checks the answer matches the question, not just the quote.
  - *"Quel poids maximum peut-on poser sur le plateau ?"*: the manual says "charge utile", not "poids". Retrieval finds the right passage, but the extractive generator refuses. A dense model and an LLM are needed for paraphrases.
  - English questions over French documents are found by retrieval but not answered by the extractive generator: cross-lingual answering is a job for the LLM.

The extractive generator cannot hallucinate (it only copies sentences), which makes it a strict lower bound and a deterministic engine for CI. The LLM is there to fix paraphrases and most cross-language questions: see the measurements below. The Mistral configuration has not been measured.

### With a real LLM

Same retrieval, same 40 questions, only the generator changes. Reports: [7B](reports/eval_llm_qwen2.5-7b.md), [3B](reports/eval_llm_qwen2.5-3b.md). Reproduce with `grounded-rag -c configs/eval-llm.yaml eval`, or with the `eval-llm` workflow.

- **The 7B model answers paraphrases that copied sentences miss**: "Quel poids maximum" finds "charge utile", and one of the two missed payload and battery questions in English is answered.
- **It refuses the motor warranty question**, which the extractive generator answers with the battery warranty.
- **Its one "wrong" answer is a scoring artefact.** Before working under the cover, it lists the right three steps (emergency stop, main switch off, padlock) without the word "consignation" that the scorer expects. I kept the automatic score.
- **Its two refusals are real misses**: the mapping tool, and the battery life asked in English.
- **The 3B model is not better than no LLM.** It refuses 11 answerable questions. For 2 of them (relocalisation, braking distance) its answer was right but did not pass the checks.
- **22 s per question is too slow for a technician.** A GPU or an API is needed, and has not been measured here.

### End-to-end metrics (RAGAS-style) and ablation

Default offline configuration (`reports/eval_offline_ragas.md`), deterministic judge:

| Context precision | Context recall | Faithfulness | Answer relevancy | Answer correctness | Refusal accuracy | Latency p50 / p95 |
|---|---|---|---|---|---|---|
| 91.7 % | 100 % | 100 % | 34.2 % | 66.7 % | 90 % | ~2 ms |

Ablation on the same 40 questions (`reports/ablation_offline.md`, `grounded-rag ablate`), one component changed at a time:

| Configuration | Recall@1 | Recall@5 | MRR | Context precision | Correct answers | Correct refusals |
|---|---|---|---|---|---|---|
| BM25 | 77 % | 93 % | 0.823 | 82 % | 67 % | 90 % |
| Dense (char n-grams, default) | **87 %** | **100 %** | **0.917** | **92 %** | 67 % | 90 % |
| Hybrid RRF | 80 % | 90 % | 0.842 | 84 % | 67 % | 90 % |
| Hybrid weighted (α = 0.5) | 87 % | 97 % | 0.888 | 89 % | 67 % | 90 % |
| Hybrid + MMR (λ = 0.7) | 80 % | 90 % | 0.850 | 85 % | 67 % | 90 % |
| Sliding windows (no structure) | 83 % | 100 % | 0.907 | 89 % | **17 %** | 90 % |
| Parent-child chunks | 77 % | 97 % | 0.850 | 85 % | 67 % | 90 % |
| e5-small dense / hybrid, + cross-encoder reranker | not measured here (needs a model download) | | | | | |
| Query rewriting, multi-query, HyDE, Mistral generation | not measured here (needs an API key) | | | | | |

What it shows:
- **Weighted fusion beats RRF here** (MRR 0.888 vs 0.842): RRF gives BM25's weaker ranking the same vote as the better dense ranking, a weighted sum lets the stronger signal dominate. Neither beats dense alone on this small corpus.
- **Structure matters for answers more than for retrieval.** 220-word sliding windows still *find* the right area (they span several sections), but the extractive answers collapse from 67 % to 17 %: without headings in the chunk, the sentence that answers loses the context that makes it match the question.
- **Faithfulness is 100 % by construction** for the extractive generator (it copies sentences); the metric exists for LLM generators, where it is the one to watch.
- **Answer relevancy is a proxy** here (cosine in the offline n-gram space), useful to compare configurations, not as an absolute score; `--judge` replaces it with an LLM grade.
- Rows that need a model download or an API key are marked "not measured here" rather than estimated. The CI job `models` measures the e5 / reranker rows on GitHub, where Hugging Face is reachable.

## What matters in a RAG

| Stage | Technique | When it helps | Cost / risk | Here |
|---|---|---|---|---|
| Chunking | Heading-aware chunks with the heading path in the text | Structured docs (manuals, reports): the title carries the vocabulary | Long sections need windows | `strategy: markdown` |
| | Sliding windows with overlap | Unstructured text (transcripts, OCR) | Mixes topics, loses context | `strategy: sliding` |
| | Parent-child | Precise matching on small chunks, but the LLM needs the full section | Bigger prompts | `strategy: parent_child` |
| | Metadata + filters | Questions scoped to a product, a date, a team… | A wrong filter hides the answer (auto filters fall back to no filter) | front matter, `--filter`, `query.filters` |
| Query | Rewriting | Conversational or vague questions | One LLM call, may drift | `query.rewrite` |
| | Multi-query + RRF | Vocabulary mismatch between user and corpus | N LLM calls + N searches | `query.multi_query` |
| | HyDE | Short questions vs long passages in dense search | Invented passage: used only to search, never as evidence | `query.hyde` |
| Retrieval | BM25 | Identifiers, codes, names, numbers | Misses paraphrases | `mode: bm25` |
| | Dense embeddings (e5 with `query:`/`passage:` prefixes) | Paraphrases, other languages | Model + index; weak on exact codes | `mode: dense` |
| | Hybrid RRF / weighted | Mixed questions | RRF needs no calibration; weighted needs tuning | `fusion` |
| | MMR | Near-duplicate chunks crowd the top-k | Can drop a relevant duplicate | `mmr_lambda` |
| Reranking | Cross-encoder on the top-N | Precision@1 when the right passage is in the pool | One model pass per pair | `rerank.kind: cross-encoder` |
| Generation | JSON schema + verbatim quotes | Machine-checkable answers | Needs a model that follows schemas | `llm` |
| Verification | Citation check (numbers included) | Catches invented quotes | — | always on |
| | Claim-level faithfulness | Catches facts added *around* true quotes | Lexical: word overlap plus a short list of contradictions, not understanding; NLI/LLM: slower, not measured here | `generation.faithfulness` |
| | Abstention | Out-of-scope questions | False refusals: a dial, not a bug | `min_coverage`, retry → abstain |
| Evaluation | Retrieval metrics | Is the answer in what the LLM sees? | Needs labelled questions | `eval --compare` |
| | RAGAS-style metrics | End-to-end quality and failure modes | LLM judges are noisy: keep deterministic fallbacks | `eval --ragas [--judge]` |
| | Ablation | Proves which component earns its cost | Same set used to tune → optimistic | `ablate` |
| Ops | Traces, token counts, cost | Debugging and budgeting | — | `--trace`, `"trace": true`, `pricing` |

## Configuration reference

All keys are optional; `config.yaml` lists them with comments. Defaults run offline.

| Section | Keys |
|---|---|
| `chunking` | `strategy` (markdown, sliding, parent_child), `max_words`, `overlap`, `parent_max_words`, `child_words`, `child_overlap` |
| `retrieval` | `mode` (bm25, dense, hybrid), `top_k`, `fusion` (rrf, weighted), `rrf_k`, `alpha`, `mmr_lambda`, `candidates` |
| `embedder` | `kind` (hashing, sentence-transformers, openai, mistral), `model`, `query_prefix`, `passage_prefix`, `cache_dir`, `base_url`, `api_key_env` |
| `rerank` | `kind` (none, cross-encoder, llm), `model`, `top_n` |
| `query` | `rewrite`, `multi_query`, `hyde`, `filters` (`{kind: rules, rules: [...]}`, `{kind: llm, fields: {...}}`, `{kind: "pkg.module:callable"}`), `llm` |
| `llm` | `kind` (extractive, openai, mistral), `model`, `base_url`, `api_key_env`, `temperature`, `response_format` (json_schema, json_object, none), `stream`, `system_prompt`, `min_coverage` (extractive) |
| `generation` | `max_retries`, `faithfulness` (`{kind: off/lexical/llm/nli, min_overlap, model, threshold}`), `scope` (cited, retrieved), `judge` |
| `pricing` | `input_per_m`, `output_per_m`, `currency` (cost estimate in reports) |

Python API:

```python
from grounded_rag import RAGPipeline, load_config

rag = RAGPipeline(load_config("config.yaml"))
ans = rag.ask("Que signifie le code E-214 ?", filters={"doc": "05_codes_erreur.md"}, trace=True)
print(ans.status, ans.answer, [c.quote for c in ans.citations], ans.trace["stages"])
hits = rag.search("arrêt d'urgence", top_k=3, mmr_lambda=0.7)   # passages only
```

## Design choices

| Choice | Why |
|---|---|
| Heading-aware chunks, heading path prepended to the text | A table row "E-214 \| perte de localisation" means nothing without its section title. |
| BM25 implemented with numpy | Understand and control tokenisation: identifiers like `E-214`, `AMR-CB-12`, `inflation_radius` are kept whole **and** split. |
| Reciprocal Rank Fusion | Combines ranks, so BM25 and cosine scores never need calibrating against each other. |
| JSON schema + guided decoding | vLLM and Ollama can force valid JSON; the parser still tolerates prose around it for other servers. |
| Quote verification with a number check | The most dangerous hallucination in technical docs is a wrong number. A test (`test_hallucinated_quote_triggers_retry_then_abstains`) caught exactly this bug during development. |
| Claim-level faithfulness after citation checks | A true quote can sit next to an invented number. A test (`test_mistral_hallucinated_number_is_caught_then_abstains`) caught the checker accepting "12 seconds" because "AMR-CB-12" was in the passage: numbers are now matched as whole tokens. |
| One corrective retry, then abstain | Gives the model a chance to copy the quote correctly, without looping. |
| API keys only from environment variables | `api_key_env: MISTRAL_API_KEY`; the clients never print or log the key. |
| Corpus IDF for abstention | If the key word of a question ("prix", "escaliers") never appears in the corpus, the system should not answer. |

## Project layout

```text
grounded_rag/
  ingest.py        PDF / Markdown loading, chunking strategies, front matter metadata
  filters.py       query-time metadata filters (=, in, ranges, contains)
  text.py          FR/EN normalisation and tokenisation
  bm25.py          BM25 Okapi from scratch
  embeddings.py    offline n-grams, sentence-transformers (e5), OpenAI-compatible / Mistral API, disk cache
  retriever.py     BM25 / dense / hybrid (RRF or weighted), filters, MMR, multi-query fusion
  query.py         normalisation, filter extraction, rewriting, multi-query, HyDE
  rerank.py        cross-encoder and LLM reranking
  llm.py           OpenAI-compatible client (vLLM, Ollama, Mistral preset, streaming, usage) + extractive baseline
  generator.py     JSON validation, citation verification, faithfulness, retry, abstention
  faithfulness.py  claim-level checks: lexical, NLI, LLM judge
  pipeline.py      orchestration of all stages + per-stage trace
  trace.py         timings and debug information per stage
  evaluation.py    Recall@k, MRR, nDCG, accuracy, refusal metrics
  metrics.py       RAGAS-style end-to-end metrics, latency, tokens, cost
  ablation.py      one-component-at-a-time comparisons
  cli.py           grounded-rag ask | search | eval | ablate | serve
  server.py        FastAPI: /ask, /ask/stream (SSE), /search, /health
configs/           local LLM, Mistral, "everything on"
data/demo_corpus/  fictional AMR-200 manual
data/eval/qa.jsonl 40 annotated questions
reports/           generated evaluation reports
tests/             unit tests with fakes (no network), regression guard, mocked Mistral; real-model tests behind `-m models`
```

## Roadmap

- Publish the measured rows that need models or an API key (e5, reranker, Mistral generation, rewriting, HyDE), and response time on a GPU.
- Check with the LLM judge that the answer addresses the question (the warranty case above).
- Bigger evaluation set, with a held-out split for choosing thresholds and fusion weights.

## Author

**Amine Oubraim**, engineer from Arts et Métiers with a Master's in Advanced Systems and Robotics (Sorbonne Université). I build AI that has to work outside the notebook: a local voice command prototype with an LLM for an autonomous vehicle at Expleo, model predictive control, and reinforcement learning.
[LinkedIn](https://www.linkedin.com/in/amine-o-11769a202/) · [Portfolio](https://ao-qbykf8letw.vercel.app/)

The code is developed with AI assistants. MIT License.
