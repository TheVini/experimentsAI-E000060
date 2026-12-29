"""Pre-registered analysis: results/raw_{qwen,phi}.json -> results/summary.{json,md}.
Real project documents (the READMEs of 12 concluded experiments, split at headings into sections, each file up to about 6000 tokens) as memory files; for each of up to 10 sampled sections per file, one lexical and one paraphrased question written by Qwen2.5-7B-Instruct-AWQ and kept only if the writer answered both correctly from the gold section alone; answer correct if it contains the gold string. Arms: always (whole file), bm25_k1, bm25_k2, llm_select (two calls, index of section ids and one-line descriptions). Two models: Qwen2.5-7B-Instruct-AWQ and Phi-4-mini-instruct.
H1 (per model, lexical questions, equivalence): bm25_k2 versus always, 90% paired bootstrap interval of the difference within +-5 pp.
H2 (family of 4, Holm; paraphrased questions, exact McNemar, per model): (a) bm25_k2 answers fewer questions than always; (b) llm_select answers more than bm25_k2.
H = H1 for both models and all four H2 comparisons confirmed.
Exploratory: bm25_k1; tokens; gold section in context; accuracy by mix of lexical and paraphrased questions (share of paraphrased questions 0, 25, 50, 75, 100%)."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P = yaml.safe_load(open(ROOT / "configs" / "protocol.yaml"))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    rng = np.random.default_rng(P["bootstrap_seed"]); B = P["bootstrap"]; out = {}; L = []
    data = {m: json.loads((RES / f"raw_{m}.json").read_text(encoding="utf-8")) for m in P["models"]}
    key = lambda r: (r["file"], r["gold"], r["question"], r["style"])
    h1 = []; h2 = []; rows2 = []
    for m in P["models"]:
        idx = {(r["arm"], key(r)): r for r in data[m]}; keys = sorted({key(r) for r in data[m]})
        L += [f"Model {m} ({len(keys) // 2} question pairs)", "", "| Arm | Lexical acc. (%) | Paraphrased acc. (%) | Tokens (mean) | Gold section in context, paraphrased (%) |", "|---|---|---|---|---|"]
        acc = {}
        for arm in P["arms"]:
            a = {}
            for st in ("lexical", "paraphrased"):
                v = [idx[(arm, k)] for k in keys if k[3] == st]; a[st] = 100 * np.mean([r["correct"] for r in v]); a[st + "_ctx"] = 100 * np.mean([bool(r["gold_in_context"]) for r in v]); a[st + "_tok"] = np.mean([r["tokens"] for r in v])
            acc[arm] = a; out[f"{m}_{arm}"] = a
            L.append(f"| {arm} | {a['lexical']:.1f} | {a['paraphrased']:.1f} | {(a['lexical_tok'] + a['paraphrased_tok']) / 2:.0f} | {a['paraphrased_ctx']:.0f} |")
        lk = [k for k in keys if k[3] == "lexical"]; pk = [k for k in keys if k[3] == "paraphrased"]
        d = np.array([float(idx[("bm25_k2", k)]["correct"]) - float(idx[("always", k)]["correct"]) for k in lk]); ix = rng.integers(0, len(d), size=(B, len(d))); bm = d[ix].mean(1)
        lo, hi = np.quantile(bm, [.05, .95]); eq = bool(lo > -P["equivalence_margin_pp"] / 100 and hi < P["equivalence_margin_pp"] / 100); h1.append(eq)
        out[f"{m}_h1"] = {"diff": float(d.mean()), "ci90": [float(lo), float(hi)], "equivalent": eq}
        L += ["", f"H1 (lexical, bm25_k2 - always): {100 * d.mean():+.1f} pp, 90% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]: " + ("**equivalent**" if eq else "**not shown equivalent**"), ""]
        for name, a_, b_ in (("bm25_k2 < always", "always", "bm25_k2"), ("llm_select > bm25_k2", "llm_select", "bm25_k2")):
            x = sum(1 for k in pk if idx[(a_, k)]["correct"] and not idx[(b_, k)]["correct"]); y = sum(1 for k in pk if idx[(b_, k)]["correct"] and not idx[(a_, k)]["correct"])
            p = stats.binomtest(x, x + y, 0.5).pvalue if x + y else 1.0; rows2.append((m, name, x, y, p))
        L += ["Accuracy (%) by mix (share of paraphrased questions)", "", "| Share | " + " | ".join(P["arms"]) + " |", "|---|" + "---|" * len(P["arms"])]
        for s in P["mix_shares"]:
            L.append(f"| {int(100 * s)}% | " + " | ".join(f"{(1 - s) * acc[a]['lexical'] + s * acc[a]['paraphrased']:.1f}" for a in P["arms"]) + " |")
        L.append("")
    ph = holm(np.array([r[4] for r in rows2]))
    L += ["H2 (paraphrased questions, exact McNemar, Holm over 4)", "", "| Model | Comparison | only first right | only second right | p (Holm) | Confirmed? |", "|---|---|---|---|---|---|"]
    for (m, name, x, y, p), pp in zip(rows2, ph):
        ok = bool(pp < 0.05 and ((name.startswith("bm25") and y > x) or (name.startswith("llm") and x > y))); h2.append(ok)
        L.append(f"| {m} | {name} | {x if name.startswith('llm') else y} | {y if name.startswith('llm') else x} | {pp:.3g} | {'yes' if ok else 'no'} |"); out[f"h2_{m}_{name}"] = {"p_holm": float(pp), "confirmed": ok}
    out["h"] = bool(all(h1) and all(h2)); L += ["", f"H1 equivalent in both models: {all(h1)}; H2 confirmed: {sum(h2)} of 4. **H: " + ("supported" if out["h"] else "not supported") + "**"]
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8"); (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
