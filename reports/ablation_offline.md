# Ablation · demo_corpus · data/eval/qa.jsonl

Une ligne = une configuration ; tout le reste est identique. Métriques définies dans `grounded_rag/metrics.py` (juge déterministe sauf mention).

| Configuration | Recall@1 | Recall@5 | MRR | Context precision | Context recall | Faithfulness | Answer relevancy | Réponses correctes | Refus corrects | Latence p50 / p95 |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 77 % | 93 % | 0.823 | 82 % | 100 % | 100 % | 34 % | 67 % | 90 % | 1.5 / 1.7 ms |
| dense (n-grammes hachés) | 87 % | 100 % | 0.917 | 92 % | 100 % | 100 % | 34 % | 67 % | 90 % | 1.6 / 1.9 ms |
| hybride RRF (n-grammes) | 80 % | 90 % | 0.842 | 84 % | 100 % | 100 % | 34 % | 67 % | 90 % | 1.7 / 1.9 ms |
| hybride pondéré α=0,5 | 87 % | 97 % | 0.888 | 89 % | 100 % | 100 % | 34 % | 67 % | 90 % | 1.7 / 2.0 ms |
| hybride + MMR λ=0,7 | 80 % | 90 % | 0.850 | 85 % | 100 % | 100 % | 34 % | 67 % | 90 % | 2.5 / 2.7 ms |
| découpage fenêtres glissantes | 83 % | 100 % | 0.907 | 89 % | 100 % | 100 % | 16 % | 17 % | 90 % | 3.1 / 3.6 ms |
| parent-enfant | 77 % | 97 % | 0.850 | 85 % | 100 % | 100 % | 32 % | 67 % | 90 % | 1.5 / 1.7 ms |
| dense e5-small | non mesuré ici (modèle non téléchargeable dans cet environnement) |  |  |  |  |  |  |  |  |  |
| hybride e5-small | non mesuré ici (modèle non téléchargeable dans cet environnement) |  |  |  |  |  |  |  |  |  |
| hybride e5-small + reranker | non mesuré ici (modèle non téléchargeable dans cet environnement) |  |  |  |  |  |  |  |  |  |
| hybride + réécriture (Mistral) | non mesuré ici (clé MISTRAL_API_KEY absente ou API injoignable) |  |  |  |  |  |  |  |  |  |
| hybride + multi-requêtes ×3 (Mistral) | non mesuré ici (clé MISTRAL_API_KEY absente ou API injoignable) |  |  |  |  |  |  |  |  |  |
| HyDE (Mistral) | non mesuré ici (clé MISTRAL_API_KEY absente ou API injoignable) |  |  |  |  |  |  |  |  |  |
| génération Mistral | non mesuré ici (clé MISTRAL_API_KEY absente ou API injoignable) |  |  |  |  |  |  |  |  |  |
