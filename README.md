# E000060 — Memory sections loaded on demand with real project documents and two local models: does the result of E000023 hold?

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000060 |
| Techniques | memory sections loaded on demand (BM25 top-k, model-selected section) against the whole file, real project documents (READMEs of 12 concluded experiments of this repository) split into sections at headings, questions written by a local model, in a lexical and a paraphrased version, kept only if answerable from the gold section, two local models: Qwen2.5-7B-Instruct-AWQ and Phi-4-mini-instruct, exact McNemar test with Holm correction and paired bootstrap equivalence |
| References | [1], [2], [3], [4] |
| Pros / cons | + Real project documents instead of generated memory files, a second model, and accuracy by mix of question styles, which removes three limits of E000023; Pre-registered family of tests with exact McNemar, Holm and a paired bootstrap equivalence interval; Reports the trade-off in tokens: 86% fewer tokens with bm25_k2, with the accuracy cost by question mix / − Only 46 question pairs after the answerability filter, so the intervals are wide and no pre-registered test could be confirmed; The question writer is one of the two evaluated models and the questions are filtered by that writer; Twelve READMEs of one repository are technical prose, not short rule-style memory files; Paraphrase is measured by content-word overlap, not judged by people |
| Potential benefits | Practical: for a memory file of about 4 000 tokens, loading the two best BM25 sections saved 86% of the tokens and did not lose accuracy on questions that reuse the file's words (up to +8.7 pp for Qwen), but lost 11 to 17 points when the question was a paraphrase; a fallback to the whole file when the top score is low, or a hybrid with embeddings, is the obvious next test |
| Processing time | 01:01:18 |
| Conclusion | H1 is not supported: neither equivalence was shown and none of the four paraphrase comparisons was confirmed. On 46 question pairs about 12 real READMEs (12 to 18 sections each, about 4 200 tokens per file), loading the 2 sections ranked highest by BM25 (bm25_k2) used 568 tokens against 4 204 for the whole file (86% fewer). On lexical questions bm25_k2 was not worse than the whole file: Qwen2.5-7B-Instruct-AWQ 87.0% against 78.3% (+8.7 pp, 90% CI [+0.0, +17.4]) and Phi-4-mini-instruct 82.6% against 82.6% (0.0 pp, CI [-8.7, +8.7]); equivalence within 5 pp was not shown for either (interval too wide with 46 pairs). On paraphrased questions bm25_k2 lost accuracy: 65.2% against 76.1% (Qwen) and 58.7% against 76.1% (Phi), but only 5 against 10 and 2 against 10 discordant pairs, Holm p 0.905 and 0.154, so the pre-registered loss was not confirmed; the gold section was in the context in 70% of the paraphrased questions. llm_select (the model names the section from an index of one-line descriptions) was not better than bm25_k2 (Qwen 63.0% against 65.2%, Phi 67.4% against 58.7%, Holm p 1 and 0.909) and was worse on lexical questions (56.5% and 69.6%). Exploratory mixes: bm25_k2 matches or beats the whole file up to about 50% paraphrased questions for Qwen and up to about 25% for Phi, and falls behind above that. Limits: 46 pairs written by Qwen (one of the two evaluated models) and filtered by answerability, twelve READMEs of one repository, two small models, a window of 7 680 tokens, a lexical and paraphrased split measured by content-word overlap. |
| Concluded on | 2026-12-29 |
| Fields that may benefit | agent memory files, context engineering, LLM evaluation |
| Relevance at conclusion | 2.05N 2 · E 2 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| Relevance at last commit | 2.05N 2 · E 2 · R 3 · T 1.25 · A 1.5 · C 2.5 |
| DOI (Zenodo) | [10.5281/zenodo.25756385](https://doi.org/10.5281/zenodo.25756385) (all versions); v1.0.0: [10.5281/zenodo.25756386](https://doi.org/10.5281/zenodo.25756386) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000060](https://huggingface.co/datasets/Vigomba/experimentsAI-E000060) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-29 · ERS at conclusion: 2.05 · ERS at last commit: 2.05 · Total processing time: 01:01:17 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Queue of 2026-12-24 · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000060` before the final run. `derived_from`: E000023 (synthetic memory files, one model, a 50/50 mix of question styles chosen by me).

## 1. Intention and hypothesis

E000023 measured, on generated memory files and one model, how many answers are lost and how many tokens are saved when only the BM25 top sections are loaded instead of the whole file. Its limits were synthetic files, one model and a question mix chosen by me. This experiment replaces the files with real project documents, adds a second model, and reports accuracy for several mixes of question styles.

- **Files (`src/docs.py`, stored in `results/docs.json`):** the READMEs of the 12 first concluded experiments of this repository (E000001 to E000012; documents written in this repository, so there is no third-party licence issue and nothing is downloaded), split into sections at `##` and `###` headings, keeping sections of 250 to 2 400 characters in document order up to 6 000 tokens per file (12 to 18 sections per file). The queue entry asked for permissively licensed public files; public context files of coding agents were not used because their licences are not recorded in the datasets found by the literature search, and the repository's own documents are real, long, heterogeneous project memory.
- **Questions (`src/genq.py`, stored in `results/questions.json`):** for every section, Qwen2.5-7B-Instruct-AWQ writes one question about a specific fact (answer copied from the section), and the same question again in different words (`paraphrased`). A pair is kept only if the writer, given the gold section alone, answers both versions correctly (answer string present) and the paraphrase shares a smaller share of the section's content words than the original (so the mix really differs in vocabulary); at most 10 pairs per file. The question writer is also one of the two evaluated models, which favours it slightly; the pairs are filtered by answerability, so accuracy differences measure retrieval and reading of a long file, not answerability.
- **Arms:** `always` (the whole file, 3 600 to 4 700 tokens), `bm25_k1`, `bm25_k2` (sections ranked by BM25 as in E000023, k1 = 1.5, b = 0.75), `llm_select` (two calls: the model sees an index of section ids with a one-line description and the question, and names one section; then that section only; tokens count both calls). A prompt above 7 600 tokens counts as wrong (none is expected).
- **Models:** `Qwen/Qwen2.5-7B-Instruct-AWQ` and `microsoft/Phi-4-mini-instruct` (MIT, bf16), vLLM, greedy, window 7 680 tokens (the 12 GB GPU leaves about 1 GiB of KV cache to Phi-4-mini), at most 64 new tokens.
- **Scoring:** an answer is correct if it contains the gold answer string (case-insensitive, not preceded by a word character, dot or hyphen, not followed by a word character or hyphen).
- **H1 (per model, 2 equivalence tests on lexical questions; 4 comparisons on paraphrased questions, Holm over 4):** (a) on lexical questions `bm25_k2` is equivalent to `always` (90% paired bootstrap interval of the difference within +-5 pp, per model); (b) on paraphrased questions `bm25_k2` answers fewer questions than `always`, and `llm_select` answers more than `bm25_k2` (exact McNemar, per model). H1 holds when both equivalences and all four comparisons are confirmed.
- **Exploratory (not corrected):** `bm25_k1`; tokens per arm; gold section in context; accuracy by mix of question styles (share of paraphrased questions 0, 25, 50, 75, 100%), which answers whether the 50/50 mix of E000023 mattered.
- **Adaptations of the queue entry:** real files are the repository's own documents instead of public context files with permissive licences (see above); the question mixes are computed from the two pure style results (accuracy is linear in the mix, so no extra model call is needed); no external data, no cost.
- **Smoke test (real, 12 question pairs per model, used only to check the code path and the window):** Qwen (12 pairs): always 75.0 / 75.0 (lexical / paraphrased), bm25_k2 83.3 / 50.0, llm_select 66.7 / 66.7; Phi-4-mini: always 75.0 / 66.7, bm25_k2 75.0 / 41.7, llm_select 75.0 / 75.0. Design changes before the pre-registration: the first question generation kept only 35 pairs (only a sample of sections per file was used), so every section became a candidate (46 pairs kept of 197 candidates, 154 parsed); the question generator, the retrieval and both models ran without errors.
- **Expectation written before the run:** the lexical equivalence is the weakest part (about 46 pairs make a 5 pp interval hard to reach); the paraphrased comparisons are likely to hold for `bm25_k2` against `always` only if BM25 misses many paraphrases; H1 about 20%.
- **Literature (two real searches, 2026-12-29):** [1], [2], [3]; sparse on-demand loading is reported to save most tokens while missing a share of realistic queries, and BM25 against full context depends on the model; no study measures both question styles on real project documents with two small local models.

## 2. Methodology

### 2.1 Reproduce
```bash
cd experiments/E000060-memory-real-files
uv sync --frozen && bash scripts/reproduce.sh      # needs a CUDA GPU; downloads Qwen2.5-7B-Instruct-AWQ and Phi-4-mini-instruct from Hugging Face on first use
```

### 2.2 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12 (managed); vLLM and tools as in `uv.lock`. Greedy decoding is not bit-deterministic across batches. The documents are read from `experiments/E0000NN*/README.md` of this repository at the commit of the pre-registration; their text is stored in `results/docs.json`.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 46 question pairs (92 questions) x 4 arms per model; the final stage took about 10 min per model including the model load.

### 3.1 Results by model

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


**Reading by the pre-registered analysis:** the lexical equivalence was not shown in either model (intervals [+0.0, +17.4] and [-8.7, +8.7] pp, wider than +-5 pp), and none of the four paraphrase comparisons was confirmed after Holm (p 0.154 to 1). **H1 is not supported** (my expectation was about 20%).

### 3.2 Exploratory observations
- **Token saving:** `bm25_k2` used 568 tokens on average against 4 204 for the whole file (86% fewer); `bm25_k1` 264 (94% fewer); `llm_select` about 1 050 (index plus section).
- **Lexical questions:** `bm25_k2` was not worse than the whole file (Qwen +8.7 pp, Phi 0.0 pp), possibly because a short context helps the 7B and 3.8B models find the fact.
- **Paraphrased questions:** `bm25_k2` lost 10.9 pp (Qwen) and 17.4 pp (Phi) against the whole file; the gold section was in the top 2 in 70% of cases.
- **Mix of question styles:** `bm25_k2` matches or beats the whole file up to about 50% paraphrased questions for Qwen and about 25% for Phi; above that it is behind. The 50/50 mix of E000023 sits near the crossing for Qwen.
- **Model-selected section (`llm_select`):** the least accurate arm on lexical questions (56.5% Qwen, 69.6% Phi), about equal to `bm25_k2` on paraphrased ones, and it costs a second call.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** There are no training seeds: the 46 question pairs come from one fixed sampling seed (`configs/protocol.yaml`) and the 12 files are fixed; models are deterministic (greedy), so there is no model initialization, training or train, validation and test split, and no tuning step (BM25 parameters come from E000023 and are not tuned; there is no tuning seed and no independent tuning draw); the question pairs are not independent draws from a population of memory files, the intervals describe these 12 documents only.
- **Scope of the conclusion.** Twelve READMEs of one repository (technical prose with tables and code), 46 question pairs, two small models; it does not cover agent memory files written as short rules, longer files or other models.
- **Few questions.** The answerability filter keeps 46 of 197 candidate pairs, so the intervals are wide and the lexical equivalence within 5 pp is hard to reach.
- **Question writer.** One of the two models writes the questions and filters them by answering them, which can favour that model and the questions it finds easy.
- **Paraphrase measure.** The lexical and paraphrased versions differ in content-word overlap (mean 0.59 against 0.33), not in a human judgement of paraphrase.
- **Pre-registration.** Plan committed and pushed before the final run; hash in `experiment.yaml`.

- **Results-time caveats.** (1) 46 pairs: the intervals are wide and the test could not confirm differences of 10 to 17 points; (2) the questions were written by one of the two evaluated models; (3) twelve READMEs of one repository; (4) the mixes are computed from the two pure-style results.

### 3.5 Findings registered
- **F-275 (inconclusive):** 86% fewer tokens with the two top BM25 sections; equal or higher accuracy on lexical questions, lower on paraphrased ones, but nothing confirmed after Holm; H1 not supported.
- **F-276 (exploratory):** `bm25_k2` matches or beats the whole file up to about 50% (Qwen) and 25% (Phi) paraphrased questions; `llm_select` is the least accurate arm on lexical questions.

## 4. Paper draft

**Abstract.** Loading only the best-matching sections of a memory file saves tokens but can miss answers. This experiment tests that trade-off on real documents: the READMEs of 12 concluded experiments of this repository, split into sections, with 46 question pairs (a question that reuses the file's words and a paraphrase) written and filtered by a local model, and two local models (Qwen2.5-7B-Instruct-AWQ and Phi-4-mini-instruct). Loading the 2 top BM25 sections used 86% fewer tokens than the whole file and was as accurate on lexical questions (87.0% against 78.3% for Qwen, 82.6% against 82.6% for Phi), but lost 11 to 17 points on paraphrased questions (65.2% and 58.7% against 76.1%); a model-selected section was no better. The pre-registered hypothesis was not supported because no equivalence was shown and none of the four comparisons passed Holm correction with 46 pairs.

**Discussion.** E000023 found, on generated files and one model, that BM25 loading loses little on lexical questions and much on paraphrased ones. On real documents the same shape appears in two models: a short context was as good as or better than the whole file when the question reused the file's words, and 11 to 17 points worse when it did not, because the right section was in the top two in only 70% of the paraphrased cases. Asking the model to name the section from short descriptions did not fix this and was worse on lexical questions. Which loading rule is better therefore depends on the share of paraphrased questions an agent faces; in these files the crossing is around 25 to 50%. With 46 pairs the pre-registered tests were too weak to confirm differences of this size.

**Conclusion.** H1 is not supported: no equivalence was shown and no paraphrase comparison passed Holm correction; the trade-off (86% fewer tokens against a loss that grows with the share of paraphrased questions) is reported with its limits.



## 5. Relevance score

Both dates: 2026-12-29. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: replication of E000023 on real files with a second model, 2.0; E: pre-registered paired tests but nothing confirmed with 46 pairs, 2.0; R: pinned versions, stored documents and questions, 3.0; A: numbers for the trade-off but nothing confirmed, 1.5; C: active topic, 2.5). Hand computation: 0.25*2.0 + 0.25*2.0 + 0.15*3.0 + 0.10*1.25 + 0.15*1.5 + 0.10*2.5 = 0.500 + 0.500 + 0.450 + 0.125 + 0.225 + 0.250 = 2.050. ERS = **2.05** (N 2.0, E 2.0, R 3.0, T 1.25, A 1.5, C 2.5).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.0 | The two 2026-12-29 searches (snippet-level) found studies of on-demand skill loading (about a quarter of realistic queries missed), BM25 against full context on memory tasks with model-dependent results, and datasets of real agent context files; none measures BM25 top-k and model-selected sections on real project documents with lexical and paraphrased questions in two small local models; this is a replication of E000023 on real files: 2.0. |
| E evidence | 2.0 | Pre-registered family with exact McNemar, Holm and a paired bootstrap equivalence interval, two models and real documents; but with only 46 question pairs neither equivalence was shown and none of the four comparisons was confirmed, so the evidence is a bounded descriptive trade-off rather than a decision: 2.0. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, configs, document sections and questions stored in results, plan pushed before the final run (commit 925b60db); the questions come from a model run, so regenerating them can give different pairs (the stored ones are used by default); 01:01:17 of summed run time (smoke tests and two question generations included); no clean-clone run and no third-party reproduction: 3.0. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: a controlled test on real documents with two local models and a retrieval baseline; not integrated in an agent. |
| A applicability | 1.5 | Gives numbers for a practical trade-off (86% fewer tokens against up to 17 points lost on paraphrased questions) but nothing was confirmed and the document type and the number of questions limit direct use: 1.5. |
| C timeliness | 2.5 | Memory files and on-demand context loading for agents are an active 2026 topic (the references came from the two searches): 2.5. |

Search queries: "dataset of AGENTS.md CLAUDE.md files from open source GitHub repositories permissive license empirical study"; "on-demand loading of memory file sections vs full context agent skills retrieval BM25 paraphrased queries miss rate".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-29: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000054 | 2.0 | 3.0 | 3.0 | 3 | 1.25 | 0.5 | 2.5 | 2.15 |
| E000055 | 1.5 | 2.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.10 |
| E000056 | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.35 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000058 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.30 |
| **E000060 (this)** | 2.0 | 2.0 | 3.0 | 3 | 1.25 | 1.5 | 2.5 | 2.05 |

- WARN: R: sentence identical to E000058: "no clean-clone run and no third-party reproduction: 3.0...."

<!-- END:ers-validation -->

## 6. References
1. Comparative Approaches to Agent Retrieval over Large Skill Libraries (arXiv:2608.06196).
2. MemoryTax: The Bitter Lesson of Agent Memory (arXiv:2610.29823).
3. Agent READMEs: An Empirical Study of Context Files for Agentic Coding (arXiv:2511.12884).
4. E000023 (this repository).
