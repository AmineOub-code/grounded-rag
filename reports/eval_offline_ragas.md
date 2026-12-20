# Evaluation report

- Corpus: `data/demo_corpus` (29 chunks) · Dataset: `data/eval/qa.jsonl` (30 answerable, 10 unanswerable)
- Embedder: `hashing-char-ngrams` · LLM: `extractive-baseline` · top_k = 5

## Retrieval

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| dense | 86.7 % | 100.0 % | 100.0 % | 0.917 | 0.938 |

Recall@5 by question type (dense):

| Type | n | Recall@1 | Recall@5 |
|---|---|---|---|
| anglais | 3 | 66.7 % | 100.0 % |
| factuel | 17 | 94.1 % | 100.0 % |
| identifiant | 5 | 100.0 % | 100.0 % |
| paraphrase | 5 | 60.0 % | 100.0 % |

## Answers

| Setting | Answer accuracy | False refusals | Grounded but wrong | Correct refusals | Overall | Median latency |
|---|---|---|---|---|---|---|
| extractive-baseline | 66.7 % | 30.0 % | 3.3 % | 90.0 % | 72.5 % | 1.3 ms |

## End-to-end (RAGAS-style, judge: deterministic)

| Context precision | Context recall | Faithfulness | Answer relevancy | Answer correctness | Answer F1 | Refusal accuracy | Latency p50 / p95 | Tokens in / out |
|---|---|---|---|---|---|---|---|---|
| 91.7 % | 100.0 % | 100.0 % | 34.2 % | 66.7 % | 12.1 % | 90.0 % | 1.5 / 1.6 ms | 21720 / 1072 |
