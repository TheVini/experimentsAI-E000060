"""BM25 over memory sections."""
import math
import re
from collections import Counter

STOP = set("the a an of and to is are what which does do how we for in on at it its by with before".split())
tok = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def bm25_rank(docs, query, k1=1.5, b=0.75):
    toks = [tok(d) for d in docs]
    avg = sum(len(t) for t in toks) / len(toks)
    df = Counter(w for t in toks for w in set(t))
    n = len(docs)
    q = tok(query)
    scores = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
        scores.append(s)
    return sorted(range(n), key=lambda i: (-scores[i], i))
