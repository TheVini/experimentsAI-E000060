"""Stage `docs`: select the real documents (writes results/docs.json). Stage `questions`: Qwen writes a lexical and a paraphrased question per sampled section; keep a pair only if both are answered from the gold section alone.

python -m src.docs_stage ; python -m src.genq --stage docs|questions
"""
import argparse, json, random, re, time
from pathlib import Path

import yaml

from . import docs, runlog
from .llm import chat, load

ROOT = Path(__file__).resolve().parents[1]
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
WRITE_SYS = "You write exam questions about a document section."
WRITE = ("Section:\n{sec}\n\nWrite ONE question about a specific fact in this section (a number, name, command, path or short phrase), and the exact answer copied word for word from the section.\n"
         "Then write the same question again as PARAPHRASE, using different words: do not reuse the content words of the section (names and numbers may stay), keep the meaning.\n"
         "Format exactly:\nQUESTION: ...\nANSWER: ...\nPARAPHRASE: ...")
ANS_SYS = "Answer using only the given section. Reply with the requested fact only, no explanation."
tokw = lambda s: set(w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3)


def stage_docs():
    files = docs.load_files()
    out = [{"id": f["id"], "sections": [{"name": docs.section_name(i, s)[0], "head": docs.section_name(i, s)[1], "desc": docs.describe(i, s), "text": s} for i, s in enumerate(f["sections"])], "tokens": f["tokens"]} for f in files]
    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "results" / "docs.json").write_text(json.dumps(out), encoding="utf-8")
    print(len(out), "files", [(f["id"], len(f["sections"]), f["tokens"]) for f in out])


def correct(ans, gold):
    return re.search(r"(?<![\w.-])" + re.escape(gold) + r"(?![\w-])", ans, re.I) is not None


def stage_questions():
    info = runlog.start_info(); t0 = time.time()
    files = json.loads((ROOT / "results" / "docs.json").read_text(encoding="utf-8"))
    rng = random.Random(P["question_seed"]); cands = []
    for f in files:
        for si in sorted(rng.sample(range(len(f["sections"])), len(f["sections"]))):     # every section is a candidate; pairs are kept in document order up to the per-file cap
            cands.append((f["id"], si))
    llm = load("qwen")
    w = chat(llm, [WRITE.format(sec=next(s for s in files if s["id"] == fid)["sections"][si]["text"]) for fid, si in cands], max_tokens=200, system=WRITE_SYS)
    rows = []
    for (fid, si), o in zip(cands, w):
        m = re.search(r"QUESTION:\s*(.+?)\s*\n\s*ANSWER:\s*(.+?)\s*\n\s*PARAPHRASE:\s*(.+)", o, re.S)
        if not m:
            continue
        q, a, p = (x.strip().split("\n")[0].strip() for x in m.groups())
        sec = next(s for s in files if s["id"] == fid)["sections"][si]
        if a.lower() not in sec["text"].lower() or len(a) > 80 or len(a) < 2:
            continue
        rows.append({"file": fid, "section": si, "gold": sec["name"], "question": q, "paraphrase": p, "answer": a,
                     "overlap_q": len(tokw(q) & tokw(sec["text"])) / max(1, len(tokw(q))), "overlap_p": len(tokw(p) & tokw(sec["text"])) / max(1, len(tokw(p)))})
    prompts = []
    for r in rows:
        sec = next(s for s in files if s["id"] == r["file"])["sections"][r["section"]]["text"]
        prompts += [f"Section:\n{sec}\n\nQuestion: {r['question']}", f"Section:\n{sec}\n\nQuestion: {r['paraphrase']}"]
    ans = chat(llm, prompts, max_tokens=64, system=ANS_SYS)
    (ROOT / "results" / "questions_all.json").write_text(json.dumps(rows), encoding="utf-8")
    keep = []
    for i, r in enumerate(rows):
        r["ok_q"], r["ok_p"] = correct(ans[2 * i], r["answer"]), correct(ans[2 * i + 1], r["answer"])
        if r["ok_q"] and r["ok_p"] and r["overlap_p"] < r["overlap_q"]:
            keep.append(r)
    per, final = {}, []
    for r in keep:
        if per.get(r["file"], 0) < P["sections_per_file_questions"]:
            per[r["file"]] = per.get(r["file"], 0) + 1; final.append(r)
    (ROOT / "results" / "questions.json").write_text(json.dumps(final), encoding="utf-8")
    runlog.write({**info, "stage": "questions", "model": P["question_writer"], "duration_s": round(time.time() - t0, 1)})
    import numpy as np
    print("candidates", len(cands), "parsed", len(rows), "kept", len(keep), "final", len(final), "per file", per)
    print("mean overlap lexical", round(float(np.mean([r["overlap_q"] for r in final])), 2), "paraphrased", round(float(np.mean([r["overlap_p"] for r in final])), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["docs", "questions"], required=True); a = ap.parse_args()
    stage_docs() if a.stage == "docs" else stage_questions()
