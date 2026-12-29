"""Real project documents as memory files: the READMEs of concluded experiments of this repository, split into sections at '##' and '###' headings."""
import re
from pathlib import Path

import tiktoken

ENC = tiktoken.get_encoding("o200k_base")
ntok = lambda s: len(ENC.encode(s))
REPO = Path(__file__).resolve().parents[3]          # the repository root (the worktree root in this checkout)
MIN_CHARS, MAX_CHARS, FILE_TOKENS, N_FILES, MIN_SECTIONS = 250, 2400, 6000, 12, 12
EXCLUDE = {"E000059", "E000060", "E000099", "E000079", "E000085", "E000073", "E000072", "E000067", "E000066", "E000065", "E000069", "E000070", "E000071", "E000068", "E000081"}


def split_sections(text):
    parts, cur = [], []
    for line in text.split("\n"):
        if re.match(r"#{2,3} ", line) and cur:
            parts.append("\n".join(cur)); cur = []
        cur.append(line)
    parts.append("\n".join(cur))
    return [p.strip() for p in parts if MIN_CHARS <= len(p.strip()) <= MAX_CHARS]


def load_files():
    """First N_FILES concluded experiments (by id, not excluded) whose README has at least MIN_SECTIONS usable sections; each file keeps its sections in document order up to FILE_TOKENS tokens."""
    files = []
    for d in sorted((REPO / "experiments").iterdir()):
        eid = d.name.split("-")[0]
        rd = d / "README.md"
        if not rd.exists() or eid in EXCLUDE or "-r2" in d.name:
            continue
        text = rd.read_text(encoding="utf-8")
        if "Status: **concluded**" not in text:
            continue
        secs, used = [], 0
        for s in split_sections(text):
            t = ntok(s)
            if used + t > FILE_TOKENS:
                break
            secs.append(s); used += t
        if len(secs) >= MIN_SECTIONS:
            files.append({"id": eid, "sections": secs, "tokens": used})
        if len(files) == N_FILES:
            break
    return files


def section_name(i, s):
    head = s.split("\n")[0].lstrip("# ").strip()[:60]
    return f"S{i:02d}", head


def describe(i, s):
    nm, head = section_name(i, s)
    first = next((l.strip() for l in s.split("\n")[1:] if l.strip() and not l.startswith("|") and not l.startswith("```")), "")
    return f"{nm}: {head}. {first[:100]}"
