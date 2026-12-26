# Evaluation report

- Corpus: `data/demo_corpus` (29 chunks) · Dataset: `data/eval/qa.jsonl` (30 answerable, 10 unanswerable)
- Embedder: `hashing-char-ngrams` · LLM: `qwen2.5:3b-instruct` · top_k = 5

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
| qwen2.5:3b-instruct | 63.3 % | 36.7 % | 0.0 % | 100.0 % | 72.5 % | 19466.9 ms |
