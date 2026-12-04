"""Text-level overlap between benchmark questions and training rows.

    python -I scripts/leakage/text_overlap.py CORPUS OUT.jsonl [--workers N]

CORPUS: kev | jevstyle | omni | valen.  For every benchmark question (Decision Index Vision rows and
VisualDecisionBench questions) we build
  * q_norm : normalized question text (lowercase, non-alphanumerics -> space)
  * grams  : word 13-grams of question + options
and scan the training corpus for (a) exact q_norm matches and (b) 13-gram hits.
Output: one JSON line per benchmark question with any hit:
  {bench, item, q_words, exact_hits, exact_examples, grams, gram_hits, gram_examples}
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

BENCH = Path(os.environ.get("BENCH_ROOT", "/mnt/ssd2/shun/benchmarks"))
DATA = Path(os.environ.get("DATA_ROOT", "/mnt/ssd2/shun/datasets/jev"))
TOKENIZER = os.environ.get("TOKENIZER", "/mnt/ssd2/shun/models/Qwen3.5-2B")
N = 13
MIN_EXACT_WORDS = 6
_NON = re.compile(r"[^0-9a-z]+")


def words(s):
    return _NON.sub(" ", s.lower()).split()


def grams(ws):
    return {" ".join(ws[i:i + N]) for i in range(len(ws) - N + 1)}


# ------------------------------------------------------------------ benchmark side

def bench_items():
    items = []
    for l in open(BENCH / "decision-index/vision/vision-rows.jsonl"):
        r = json.loads(l)
        for qid, q in r["questions"].items():
            opts = list((q.get("criteria") or {}).values())
            items.append(("di_vision:" + r["set"], f'{r["id"]}#{qid}', q["instructions"], opts))
    for l in open(BENCH / "VisualDecisionBench/eval.jsonl"):
        r = json.loads(l)
        sub = r["meta"]["benchmark_subset"].replace("visualdecisionbench_", "vdb_")
        for qid, q in r["request"]["questions"].items():
            c = q.get("criteria") or {}
            opts = list(c.values()) if isinstance(c, dict) else [str(x) for x in c]
            items.append((f'{sub}:{r["meta"]["source"]}', f'{r["meta"]["record_id"]}#{qid}', q["instructions"], opts))
    return items


def build_index():
    items = bench_items()
    exact = collections.defaultdict(list)
    gram_owner = collections.defaultdict(list)
    meta = []
    for i, (bench, item, q, opts) in enumerate(items):
        qw = words(q)
        if len(qw) >= MIN_EXACT_WORDS:
            exact[" ".join(qw)].append(i)
        gs = grams(qw + [w for o in opts for w in words(str(o))])
        for g in gs:
            gram_owner[g].append(i)
        meta.append({"bench": bench, "item": item, "q_words": len(qw), "grams": len(gs)})
    return meta, dict(exact), dict(gram_owner)


META, EXACT, GRAM_OWNER = None, None, None


def _init():
    global META, EXACT, GRAM_OWNER
    if META is None:
        META, EXACT, GRAM_OWNER = build_index()


# ------------------------------------------------------------------ training side: yield (row_id, question, full_text)

def rows_kev(path):
    import pyarrow.parquet as pq

    for r in pq.read_table(path, columns=["id", "split", "source", "state", "questions"]).to_pylist():
        qs = json.loads(r["questions"] or "{}")
        rid = f'{r["split"]}|{r["source"]}|{r["id"]}'
        for q in qs.values():
            crit = q.get("criteria") or {}
            opts = " ".join(map(str, crit.values() if isinstance(crit, dict) else crit))
            ins = q.get("instructions") or ""
            if isinstance(ins, dict):  # e.g. {"question": ..., "focus": ...} in the text replay rows
                ins = ins.get("question") or json.dumps(ins, ensure_ascii=False)
            yield rid, str(ins), f'{r["state"] or ""} {ins} {opts}'


_TOK = None


def rows_jevstyle(args):
    global _TOK
    path, start, end = args
    if _TOK is None:
        from transformers import AutoTokenizer

        _TOK = AutoTokenizer.from_pretrained(TOKENIZER)
    split = Path(path).stem
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            r = json.loads(line)
            p = r["pieces"]

            def dec(v):
                ids = v if (v and isinstance(v[0], int)) else [i for x in (v or []) for i in x]
                return _TOK.decode([i for i in ids if i != 248056])

            head = dec(p.get("head"))
            q = re.sub(r"^Question \[[a-z]+\]: ", "", head).split("\nOptions:\n")[0]
            yield f'{split}|{r["source"]}|{r["id"]}', q, f'{dec(p.get("prefix"))} {head} {dec(p.get("opts"))}'


def rows_omni(path):
    import pyarrow.parquet as pq

    cols = ["id", "split", "source_dataset", "modality", "state_json", "question", "options"]
    for r in pq.read_table(path, columns=cols).to_pylist():
        opts = " ".join(o.get("text") or "" for o in (r["options"] or []))
        yield (f'{r["split"]}|{r["source_dataset"]}|{r["modality"]}|{r["id"]}', r["question"] or "",
               f'{r["state_json"] or ""} {r["question"] or ""} {opts}')


def rows_valen(args):
    path, start, end = args
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() < end:
            line = f.readline()
            if not line:
                break
            r = json.loads(line)
            st = " ".join(c.get("text", "") for m in r["request"]["state"].get("messages", [])
                          for c in (m.get("content") or []) if isinstance(c, dict) and c.get("type") == "text")
            for q in r["request"]["questions"].values():
                c = q.get("criteria") or {}
                opts = " ".join(map(str, c.values() if isinstance(c, dict) else c))
                yield f'{r["meta"]["split"]}|{r["meta"]["source"]}|{r["meta"]["record_id"]}', q["instructions"], \
                    f'{st} {q["instructions"]} {opts}'


def scan(args):
    _init()
    kind, a = args
    gen = {"kev": rows_kev, "jevstyle": rows_jevstyle, "omni": rows_omni, "valen": rows_valen}[kind](a)
    exact_hits = collections.defaultdict(list)
    gram_hits = collections.defaultdict(set)
    gram_rows = collections.defaultdict(list)
    n = 0
    for rid, q, text in gen:
        n += 1
        key = " ".join(words(q))
        if key in EXACT:
            for i in EXACT[key]:
                exact_hits[i].append(rid)
        ws = words(text)
        for j in range(len(ws) - N + 1):
            g = " ".join(ws[j:j + N])
            owners = GRAM_OWNER.get(g)
            if owners:
                for i in owners:
                    gram_hits[i].add(g)
                    if len(gram_rows[i]) < 5 and rid not in gram_rows[i]:
                        gram_rows[i].append(rid)
    return n, {i: v[:20] + ([f"... +{len(v) - 20}"] if len(v) > 20 else []) for i, v in exact_hits.items()}, \
        {i: v for i, v in gram_hits.items()}, {i: v for i, v in gram_rows.items()}, \
        {i: len(v) for i, v in exact_hits.items()}


def tasks(corpus):
    if corpus == "kev":
        return [("kev", p) for p in sorted(glob.glob(str(DATA / "kev-vision-decisions-full/*/*.parquet")))]
    if corpus == "omni":
        return [("omni", p) for p in sorted(glob.glob(str(DATA / "open-jev-omni-public/data/v4/*/*.parquet")))]
    if corpus == "valen":
        p = str(DATA / "Valen-Training-General-100k/train.jsonl")
        size = os.path.getsize(p)
        return [("valen", (p, s, min(s + (8 << 20), size))) for s in range(0, size, 8 << 20)]
    if corpus == "jevstyle":
        out = []
        for p in sorted(glob.glob(str(DATA / "jev-style-2b-v4-training/extracted/data/pool-v4/main/*.jsonl"))):
            size = os.path.getsize(p)
            step = 64 << 20
            out += [("jevstyle", (p, s, min(s + step, size))) for s in range(0, size, step)]
        return out
    raise SystemExit(corpus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=28)
    a = ap.parse_args()
    _init()
    exact_n = collections.Counter()
    exact_ex = collections.defaultdict(list)
    gram_n = collections.defaultdict(set)
    gram_ex = collections.defaultdict(list)
    total = 0
    ts = tasks(a.corpus)
    with Pool(a.workers, initializer=_init) as pool:
        for k, (n, eh, gh, gr, en) in enumerate(pool.imap_unordered(scan, ts), 1):
            total += n
            for i, c in en.items():
                exact_n[i] += c
                exact_ex[i] = (exact_ex[i] + eh[i])[:20]
            for i, v in gh.items():
                gram_n[i] |= v
            for i, v in gr.items():
                gram_ex[i] = (gram_ex[i] + [x for x in v if x not in gram_ex[i]])[:5]
            if k % max(1, len(ts) // 20) == 0:
                print(f"{a.corpus}: {k}/{len(ts)} shards, {total} rows", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for i, m in enumerate(META):
            if exact_n[i] or gram_n[i]:
                f.write(json.dumps({**m, "exact_hits": exact_n[i], "exact_examples": exact_ex[i],
                                    "gram_hits": len(gram_n[i]), "gram_examples": gram_ex[i]}, ensure_ascii=False) + "\n")
    print(f"{a.corpus}: scanned {total} rows; {sum(1 for i in range(len(META)) if exact_n[i])} exact-hit items, "
          f"{sum(1 for i in range(len(META)) if gram_n[i])} gram-hit items of {len(META)} -> {a.out}")


if __name__ == "__main__":
    main()
