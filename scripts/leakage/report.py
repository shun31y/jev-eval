"""Aggregate image near-duplicates + question matches into a leakage report.

    python -I scripts/leakage/report.py runs/leakage

Inputs (from hash_media.py / match_images.py): HASH_DIR/image_pairs.parquet.
A pair is a near-duplicate when pHash <= 4 and dHash <= 6 (the gap in the distance histogram;
spot-checked visually).  Pairs are dropped when either side is near-flat (grayscale std < 12:
black video frames, blank pages) or the training row is kev's synthetic `blank` source.

Levels, per benchmark question:
  L1  its image (or one of its video frames) is a near-duplicate of a training image
  L2  L1, and a training row that uses that image asks the same question (normalized exact match,
      or the benchmark question is contained in the training question)
Writes HASH_DIR/leakage_items.csv (one row per benchmark question x training corpus x split with L1)
and HASH_DIR/leakage_summary.md.
"""

from __future__ import annotations

import collections
import glob
import io
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

BENCH = Path(os.environ.get("BENCH_ROOT", "/mnt/ssd2/shun/benchmarks"))
DATA = Path(os.environ.get("DATA_ROOT", "/mnt/ssd2/shun/datasets/jev"))
TOKENIZER = os.environ.get("TOKENIZER", "/mnt/ssd2/shun/models/Qwen3.5-2B")
PH, DH, FLAT = 4, 6, 12.0
_NON = re.compile(r"[^0-9a-z]+")
Image.MAX_IMAGE_PIXELS = None


def norm(s):
    return " ".join(_NON.sub(" ", str(s).lower()).split())


# ---------------------------------------------------------------- benchmark questions per asset

def bench_questions():
    by_asset = collections.defaultdict(list)  # (bench, key) -> [(group, item, q)]
    groups = collections.Counter()
    for l in open(BENCH / "decision-index/vision/vision-rows.jsonl"):
        r = json.loads(l)
        for qid, q in r["questions"].items():
            g = "DI-Vision / " + r["benchmark"]
            groups[g] += 1
            for p in r["images"]:
                by_asset[("di_vision", p)].append((g, f'{r["id"]}#{qid}', q["instructions"]))
    for l in open(BENCH / "VisualDecisionBench/eval.jsonl"):
        r = json.loads(l)
        sub = "VDB-image" if r["meta"]["modality"] == "image" else "VDB-video"
        g = f'{sub} / {r["meta"]["source"]}'
        for qid, q in r["request"]["questions"].items():
            groups[g] += 1
            for a in r["assets"]:
                by_asset[("vdb", a["path"])].append((g, f'{r["meta"]["record_id"]}#{qid}', q["instructions"]))
    return by_asset, groups


# ---------------------------------------------------------------- flatness

def gray_std(im):
    return float(np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32).std())


def bench_std(keys):
    out = {}
    vids = collections.defaultdict(set)
    for b, k, f in keys:
        if f < 0:
            root = BENCH / ("decision-index/vision" if b == "di_vision" else "VisualDecisionBench")
            with Image.open(root / k) as im:
                out[(b, k, f)] = gray_std(im)
        else:
            vids[k].add(f)
    import av

    for k, fs in vids.items():
        with av.open(str(BENCH / "VisualDecisionBench" / k)) as c:
            for i, fr in enumerate(c.decode(c.streams.video[0])):
                if i in fs:
                    out[("vdb", k, i)] = gray_std(fr.to_image())
    return out


# ---------------------------------------------------------------- training rows per image key -> [(split, question)]

def kev_rows(keys):
    want = collections.defaultdict(set)
    for k in keys:
        split, src, i = k.split("|")
        want[(split, src)].add(i)
    rows, std = {}, {}
    for (split, src), ids in want.items():
        t = pq.read_table(DATA / f"kev-vision-decisions-full/{split}/{src}.parquet", columns=["id", "questions", "image"]).to_pylist()
        for r in t:
            if r["id"] in ids:
                k = f"{split}|{src}|{r['id']}"
                qs = [q.get("instructions") for q in json.loads(r["questions"]).values()]
                rows[k] = [(split, q if isinstance(q, str) else json.dumps(q)) for q in qs]
                with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                    std[k] = gray_std(im)
    return rows, std


def jevstyle_rows(keys):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    want = set(keys)
    pat = re.compile(r'"path": "(data/images/[^"]+)"')
    rows = collections.defaultdict(list)
    for p in sorted(glob.glob(str(DATA / "jev-style-2b-v4-training/extracted/data/pool-v4/main/*.jsonl"))):
        split = Path(p).stem
        with open(p) as f:
            for line in f:
                if '"data/images/' not in line:
                    continue
                hit = [m for m in pat.findall(line) if m in want]
                if not hit:
                    continue
                r = json.loads(line)
                h = r["pieces"]["head"]
                ids = h if (h and isinstance(h[0], int)) else [i for x in h for i in x]
                q = re.sub(r"^Question \[[a-z]+\]: ", "", tok.decode([i for i in ids if i != 248056])).split("\nOptions:\n")[0]
                for m in hit:
                    rows[m].append((split, q))
    std = {}
    for k in want:
        with Image.open(DATA / "jev-style-2b-v4-training/extracted" / k) as im:
            std[k] = gray_std(im)
    return rows, std


def omni_rows(keys):
    want = set(keys)
    rows = collections.defaultdict(list)
    for mod in ("image", "video"):
        for p in sorted(glob.glob(str(DATA / f"open-jev-omni-public/data/v4/{mod}/*.parquet"))):
            for r in pq.read_table(p, columns=["split", "question", "media"]).to_pylist():
                for m in r["media"] or []:
                    if m["sha256"] in want:
                        rows[m["sha256"]].append((r["split"], r["question"] or ""))
    return rows, {k: 99.0 for k in want}  # frame-level flatness handled on the benchmark side


def valen_rows(keys):
    want = set(keys)
    rows = collections.defaultdict(list)
    for l in open(DATA / "Valen-Training-General-100k/train.jsonl"):
        r = json.loads(l)
        for a in r["assets"]:
            if a["path"] in want:
                for q in r["request"]["questions"].values():
                    rows[a["path"]].append((r["meta"]["split"], q["instructions"]))
    std = {}
    for k in want:
        with Image.open(DATA / "Valen-Training-General-100k" / k) as im:
            std[k] = gray_std(im)
    return rows, std


# ---------------------------------------------------------------- main

def main(hash_dir):
    hd = Path(hash_dir)
    pairs = pd.read_parquet(hd / "image_pairs.parquet")
    pairs = pairs[(pairs.phash_d <= PH) & (pairs.dhash_d <= DH) & ~pairs.degenerate]
    pairs = pairs[~((pairs.train == "kev") & pairs.train_key.str.contains(r"\|blank\|"))]
    bstd = bench_std(set(zip(pairs.bench, pairs.bench_key, pairs.bench_frame)))
    pairs = pairs[[bstd[(b, k, f)] >= FLAT for b, k, f in zip(pairs.bench, pairs.bench_key, pairs.bench_frame)]]
    loaders = {"kev": kev_rows, "jevstyle": jevstyle_rows, "omni": omni_rows, "valen": valen_rows}
    trows, tstd = {}, {}
    for t, fn in loaders.items():
        r, s = fn(sorted(set(pairs.loc[pairs.train == t, "train_key"])))
        trows[t], tstd[t] = r, s
    pairs = pairs[[tstd[t].get(k, 0) >= FLAT for t, k in zip(pairs.train, pairs.train_key)]]

    by_asset, groups = bench_questions()
    # item x corpus x split -> L1 / L2 and example
    rec = {}
    for p in pairs.itertuples():
        for split, tq in trows[p.train].get(p.train_key, []):
            for g, item, bq in by_asset[(p.bench, p.bench_key)]:
                k = (g, item, p.train, split)
                nb, nt = norm(bq), norm(tq)
                same_q = bool(nb) and (nb == nt or (len(nb.split()) >= 4 and nb in nt))
                old = rec.get(k)
                if old is None or (same_q and not old["L2"]):
                    rec[k] = {"group": g, "item": item, "train": p.train, "split": split, "L2": same_q,
                              "bench_asset": p.bench_key, "bench_frame": p.bench_frame, "train_key": p.train_key,
                              "phash_d": p.phash_d, "dhash_d": p.dhash_d, "bench_q": bq[:200], "train_q": tq[:200]}
    items = pd.DataFrame(rec.values())
    items.to_csv(hd / "leakage_items.csv", index=False)

    # summary tables: training split only ("train") and any split
    names = {"kev": "kev-vision-decisions-full", "jevstyle": "jev-style-2b-v4-training", "omni": "open-jev-omni-public", "valen": "Valen-Training-General-100k"}
    train_splits = {"kev": {"train"}, "jevstyle": {"train"}, "omni": {"train"}, "valen": {"train"}}
    lines = ["# Leakage: Decision Index Vision / VisualDecisionBench vs training sets", "",
             f"near-duplicate = pHash<={PH} & dHash<={DH}, near-flat images (std<{FLAT}) and kev `blank` excluded.",
             "L1 = question's image/video frame appears in the training set; L2 = L1 and the same question is asked on that image.",
             "Cells: L1 / L2 question counts (of N questions in the group). `train` = the split you would train on.", ""]
    for scope, sel in [("training split only", lambda t, s: s in train_splits[t]), ("any split (incl. val/test/dev/cal/quarantine)", lambda t, s: True)]:
        lines += [f"## {scope}", "", "| group | N | " + " | ".join(names.values()) + " |", "|---|---:|" + "---:|" * len(names)]
        any_hit = False
        for g in sorted(groups):
            cells = []
            for t in names:
                sub = items[(items.group == g) & (items.train == t)] if len(items) else items
                sub = sub[[sel(t, s) for s in sub.split]] if len(sub) else sub
                l1 = sub.item.nunique() if len(sub) else 0
                l2 = sub[sub.L2].item.nunique() if len(sub) else 0
                cells.append(f"{l1} / {l2}" if l1 else "·")
            if any(c != "·" for c in cells):
                any_hit = True
                lines.append(f"| {g} | {groups[g]} | " + " | ".join(cells) + " |")
        if not any_hit:
            lines.append("| (none) |" + " |" * (len(names) + 1))
        lines.append("")
    split_tab = items.groupby(["train", "split"]).item.nunique().to_string() if len(items) else "(none)"
    lines += ["## L1 questions by training corpus and split", "", "```", split_tab, "```", ""]
    clean = sorted(g for g in groups if not len(items) or g not in set(items.group))
    lines += ["## Groups with no image-level overlap in any corpus", "", ", ".join(clean), ""]
    (hd / "leakage_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/leakage")
