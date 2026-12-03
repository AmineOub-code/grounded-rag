# grounded-rag

**A local, evaluable RAG for technical documentation. Every answer cites its source, or the system says it does not know.**

> 🇫🇷 *Assistant de questions-réponses sur de la documentation technique (manuels, procédures, codes d'erreur), 100 % local. Chaque réponse cite le document, la section et l'extrait exact qui la justifient. Si l'information n'est pas dans la documentation, le système refuse de répondre au lieu d'inventer. Tout est mesuré.*

In industry, a wrong answer from a documentation assistant is worse than no answer: a technician who reads "brake distance < 2 m" instead of "< 0.9 m" makes a bad decision. This project treats RAG as an engineering problem:

1. **Retrieve** with BM25 (written from scratch) + embeddings, fused with Reciprocal Rank Fusion.
2. **Generate** with any local open-source LLM (vLLM, Ollama) under a **JSON schema**: `{answerable, answer, citations[{source, quote}]}`.
3. **Verify** every citation: the quote must be found in the passage it points to, and **every number it contains must be in that passage**. If not, the model gets one corrective retry, then the system abstains.
4. **Measure** retrieval (Recall@k, MRR, nDCG), answer accuracy, and the ability to refuse questions the documentation does not cover.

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
    A[PDF / Markdown] --> B[Structure-aware chunking<br/>heading path + page kept]
    B --> C[BM25<br/>from scratch]
    B --> D[Embeddings<br/>offline n-grams / e5 / API]
    Q[Question] --> C & D
    C & D --> E[Reciprocal Rank Fusion<br/>top-k passages]
    E --> F[LLM, JSON schema<br/>vLLM / Ollama / extractive]
    F --> G{Every quote found<br/>in its passage?}
    G -- yes --> H[✔ Grounded answer<br/>+ citations]
    G -- no --> R[1 corrective retry] --> G2{verified?}
    G2 -- yes --> H
    G2 -- no --> I[⚠ Abstain]
    F -- answerable=false --> J[∅ Refuse]
```

## Quick start (offline, no GPU, ~2 s)

```bash
git clone https://github.com/AmineOub-code/grounded-rag && cd grounded-rag
pip install -e ".[dev]"
grounded-rag ask "Que signifie le code E-214 ?"
grounded-rag eval --compare --out reports/my_eval.md
pytest -q
```

Use your own documents: `grounded-rag --corpus path/to/your/pdfs ask "..."`.

### With a local LLM and dense multilingual embeddings

```bash
pip install -e ".[dense,api]"
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000        # or: ollama pull qwen2.5:7b
grounded-rag -c configs/local-llm.yaml ask "Que faire en cas de code F-450 ?"
grounded-rag -c configs/local-llm.yaml serve            # POST /ask, POST /search, GET /health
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
  - *"Quelle est la durée de la garantie des moteurs ?"* is answered with the **battery** warranty: lexically close, semantically wrong. This is the 1 unanswerable question out of 10 that slips through. Fixing it needs an LLM that checks the answer matches the question, not just the quote.
  - *"Quel poids maximum peut-on poser sur le plateau ?"*: the manual says "charge utile", not "poids". Retrieval finds the right passage, but the extractive generator refuses. A dense model and an LLM are needed for paraphrases.
  - English questions over French documents are found by retrieval but not answered by the extractive generator: cross-lingual answering is a job for the LLM.

The extractive generator cannot hallucinate (it only copies sentences), which makes it a strict lower bound and a deterministic engine for CI. The LLM configuration is meant to fix the paraphrase and cross-lingual failures. Its numbers are not reported here because they have not been measured yet: run `grounded-rag -c configs/local-llm.yaml eval --out reports/eval_local_llm.md` to get them.

## Design choices

| Choice | Why |
|---|---|
| Heading-aware chunks, heading path prepended to the text | A table row "E-214 \| perte de localisation" means nothing without its section title. |
| BM25 implemented with numpy | Understand and control tokenisation: identifiers like `E-214`, `AMR-CB-12`, `inflation_radius` are kept whole **and** split. |
| Reciprocal Rank Fusion | Combines ranks, so BM25 and cosine scores never need calibrating against each other. |
| JSON schema + guided decoding | vLLM and Ollama can force valid JSON; the parser still tolerates prose around it for other servers. |
| Quote verification with a number check | The most dangerous hallucination in technical docs is a wrong number. A test (`test_hallucinated_quote_triggers_retry_then_abstains`) caught exactly this bug during development. |
| One corrective retry, then abstain | Gives the model a chance to copy the quote correctly, without looping. |
| Corpus IDF for abstention | If the key word of a question ("prix", "escaliers") never appears in the corpus, the system should not answer. |

## Project layout

```text
grounded_rag/
  ingest.py      PDF / Markdown loading, structure-aware chunking
  text.py        FR/EN normalisation and tokenisation
  bm25.py        BM25 Okapi from scratch
  embeddings.py  offline n-gram embedder, sentence-transformers, OpenAI-compatible API
  retriever.py   hybrid retrieval with RRF
  llm.py         OpenAI-compatible client (vLLM/Ollama) + offline extractive baseline
  generator.py   JSON validation, citation verification, retry, abstention
  evaluation.py  Recall@k, MRR, nDCG, accuracy, refusal metrics
  cli.py         grounded-rag ask | eval | serve
  server.py      FastAPI endpoints
data/demo_corpus/  fictional AMR-200 manual
data/eval/qa.jsonl 40 annotated questions
reports/           generated evaluation reports
tests/             unit tests + regression guard on the demo set (run in CI)
```

## Roadmap

- Measure the full stack (multilingual-e5 + Qwen2.5-7B via vLLM) and publish the comparison with the offline baseline.
- Cross-encoder reranking step and its effect on Recall@1.
- LLM-as-a-judge check that the answer addresses the question (fixes the warranty case above).
- Bigger evaluation set, with a held-out split for choosing thresholds.

## Author

**Amine Oubraim**, engineer from Arts et Métiers with a Master's in Advanced Systems and Robotics (Sorbonne Université). I build AI that has to work outside the notebook: a local voice → LLM → JSON pipeline for an autonomous vehicle at Expleo, model predictive control, and reinforcement learning.
[LinkedIn](https://www.linkedin.com/in/amine-o-11769a202/) · [Portfolio](https://ao-qbykf8letw.vercel.app/)

MIT License.
