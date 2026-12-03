# Evaluation report

- Corpus: `data/demo_corpus` (29 chunks) · Dataset: `data/eval/qa.jsonl` (30 answerable, 10 unanswerable)
- Embedder: `hashing-char-ngrams` · LLM: `extractive-baseline` · top_k = 5

## Retrieval

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|---|
| bm25 | 76.7 % | 90.0 % | 93.3 % | 0.823 | 0.851 |
| dense | 86.7 % | 100.0 % | 100.0 % | 0.917 | 0.938 |
| hybrid | 80.0 % | 86.7 % | 90.0 % | 0.842 | 0.856 |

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
| min_coverage=0.3 | 73.3 % | 20.0 % | 6.7 % | 90.0 % | 77.5 % | 1.9 ms |
| min_coverage=0.4 | 66.7 % | 30.0 % | 3.3 % | 90.0 % | 72.5 % | 1.8 ms |
| min_coverage=0.5 | 60.0 % | 36.7 % | 3.3 % | 90.0 % | 67.5 % | 1.9 ms |
| min_coverage=0.6 | 56.7 % | 40.0 % | 3.3 % | 90.0 % | 65.0 % | 1.8 ms |
| min_coverage=0.7 | 40.0 % | 56.7 % | 3.3 % | 90.0 % | 52.5 % | 1.9 ms |
