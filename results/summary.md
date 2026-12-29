Model qwen (46 question pairs)

| Arm | Lexical acc. (%) | Paraphrased acc. (%) | Tokens (mean) | Gold section in context, paraphrased (%) |
|---|---|---|---|---|
| always | 78.3 | 76.1 | 4204 | 100 |
| bm25_k1 | 89.1 | 67.4 | 264 | 65 |
| bm25_k2 | 87.0 | 65.2 | 568 | 70 |
| llm_select | 56.5 | 63.0 | 1050 | 54 |

H1 (lexical, bm25_k2 - always): +8.7 pp, 90% CI [+0.0, +17.4]: **not shown equivalent**

Accuracy (%) by mix (share of paraphrased questions)

| Share | always | bm25_k1 | bm25_k2 | llm_select |
|---|---|---|---|---|
| 0% | 78.3 | 89.1 | 87.0 | 56.5 |
| 25% | 77.7 | 83.7 | 81.5 | 58.2 |
| 50% | 77.2 | 78.3 | 76.1 | 59.8 |
| 75% | 76.6 | 72.8 | 70.7 | 61.4 |
| 100% | 76.1 | 67.4 | 65.2 | 63.0 |

Model phi (46 question pairs)

| Arm | Lexical acc. (%) | Paraphrased acc. (%) | Tokens (mean) | Gold section in context, paraphrased (%) |
|---|---|---|---|---|
| always | 82.6 | 76.1 | 4204 | 100 |
| bm25_k1 | 84.8 | 63.0 | 264 | 65 |
| bm25_k2 | 82.6 | 58.7 | 568 | 70 |
| llm_select | 69.6 | 67.4 | 1067 | 63 |

H1 (lexical, bm25_k2 - always): +0.0 pp, 90% CI [-8.7, +8.7]: **not shown equivalent**

Accuracy (%) by mix (share of paraphrased questions)

| Share | always | bm25_k1 | bm25_k2 | llm_select |
|---|---|---|---|---|
| 0% | 82.6 | 84.8 | 82.6 | 69.6 |
| 25% | 81.0 | 79.3 | 76.6 | 69.0 |
| 50% | 79.3 | 73.9 | 70.7 | 68.5 |
| 75% | 77.7 | 68.5 | 64.7 | 67.9 |
| 100% | 76.1 | 63.0 | 58.7 | 67.4 |

H2 (paraphrased questions, exact McNemar, Holm over 4)

| Model | Comparison | only first right | only second right | p (Holm) | Confirmed? |
|---|---|---|---|---|---|
| qwen | bm25_k2 < always | 5 | 10 | 0.905 | no |
| qwen | llm_select > bm25_k2 | 11 | 12 | 1 | no |
| phi | bm25_k2 < always | 2 | 10 | 0.154 | no |
| phi | llm_select > bm25_k2 | 10 | 6 | 0.909 | no |

H1 equivalent in both models: False; H2 confirmed: 0 of 4. **H: not supported**
