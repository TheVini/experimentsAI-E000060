"""E000060: memory sections loaded on demand with real project documents and two local models.

python -m src.main --stage smoke|final --model qwen|phi      (needs results/docs.json and results/questions.json from src.genq)
"""
import argparse, json, re, time
from pathlib import Path

import yaml

from . import runlog
from .docs import ntok
from .retrieval import bm25_rank

ROOT = Path(__file__).resolve().parents[1]
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml", encoding="utf-8"))
SELECT_SYS = "You pick which document section is needed to answer a question. Reply with the section id only (for example S07)."
ANS_SYS = "Answer using only the given document text. Reply with the requested fact only, no explanation."


def correct(ans, gold):
    return re.search(r"(?<![\w.-])" + re.escape(gold) + r"(?![\w-])", ans, re.I) is not None


def run(stage, model):
    from .llm import load, chat
    info = runlog.start_info(); t0 = time.time()
    files = {f["id"]: f for f in json.loads((ROOT / "results" / "docs.json").read_text(encoding="utf-8"))}
    qs = json.loads((ROOT / "results" / "questions.json").read_text(encoding="utf-8"))
    if stage == "smoke":
        qs = qs[:12]
    items = []
    for q in qs:
        f = files[q["file"]]; secs = f["sections"]; texts = [s["text"] for s in secs]; names = [s["name"] for s in secs]
        index = "\n".join(f"- {s['desc']}" for s in secs)
        for style, question in (("lexical", q["question"]), ("paraphrased", q["paraphrase"])):
            base = {"file": q["file"], "style": style, "gold": q["gold"], "answer_gold": q["answer"], "question": question}
            rank = bm25_rank(texts, question)
            arms = {"always": list(range(len(texts))), "bm25_k1": sorted(rank[:1]), "bm25_k2": sorted(rank[:2])}
            for arm, idx in arms.items():
                mem = "\n\n".join(texts[i] for i in idx)
                items.append({**base, "arm": arm, "tokens": ntok(mem), "gold_in_context": q["gold"] in [names[i] for i in idx], "_prompt": f"Document:\n{mem}\n\nQuestion: {question}", "_names": None})
            items.append({**base, "arm": "llm_select", "tokens": None, "gold_in_context": None, "_prompt": None,
                          "_select": f"Document sections:\n{index}\n\nQuestion: {question}\nWhich section is needed?", "_names": (names, texts)})
    llm = load(model, max_len=P["window"]); tk = llm.get_tokenizer()
    sel = [it for it in items if it["arm"] == "llm_select"]
    picks = chat(llm, [it["_select"] for it in sel], max_tokens=8, system=SELECT_SYS)
    for it, p in zip(sel, picks):
        names, texts = it.pop("_names"); m = re.search(r"S\d+", p)
        i = names.index(m.group(0)) if m and m.group(0) in names else None
        mem = texts[i] if i is not None else ""
        it["picked"] = p.strip()[:20]; it["gold_in_context"] = bool(i is not None and names[i] == it["gold"])
        it["tokens"] = ntok(mem) + ntok(it["_select"]); it["_prompt"] = f"Document:\n{mem}\n\nQuestion: {it['question']}"
    for it in items:
        it.pop("_names", None); it["overflow"] = len(tk.encode(it["_prompt"])) > P["window"] - 80
    ok = [it for it in items if not it["overflow"]]; answers = []
    for i in range(0, len(ok), 128):
        answers += chat(llm, [it["_prompt"] for it in ok[i:i + 128]], max_tokens=64, system=ANS_SYS); print(min(i + 128, len(ok)), "/", len(ok), round(time.time() - t0), "s", flush=True)
    amap = {id(it): a for it, a in zip(ok, answers)}
    for it in items:
        it["response"] = amap.get(id(it), ""); it["correct"] = (not it["overflow"]) and correct(it["response"], it["answer_gold"])
        for k in ("_prompt", "_select"):
            it.pop(k, None)
    out = ROOT / "results" / (f"smoke_{model}.json" if stage == "smoke" else f"raw_{model}.json"); out.write_text(json.dumps(items), encoding="utf-8")
    runlog.write({**info, "stage": stage, "model": model, "prompts": len(items), "duration_s": round(time.time() - t0, 1)})
    for arm in P["arms"]:
        for st in ("lexical", "paraphrased"):
            v = [it for it in items if it["arm"] == arm and it["style"] == st]
            print(model, arm, st, round(100 * sum(it["correct"] for it in v) / len(v), 1), "overflow", sum(it["overflow"] for it in v), "gold_in_ctx", round(100 * sum(bool(it["gold_in_context"]) for it in v) / len(v)))
    print("done", stage, model, len(items), round(time.time() - t0), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=["smoke", "final"], required=True); ap.add_argument("--model", choices=["qwen", "phi"], required=True)
    a = ap.parse_args(); run(a.stage, a.model)
