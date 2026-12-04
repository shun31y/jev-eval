"""Training-row exclusion lists that decontaminate kev / jev-style / omni against
Decision Index Vision and VisualDecisionBench.

    python -I scripts/leakage/build_exclusions.py runs/leakage

Rules (a row is excluded if any applies; `reason` records the first that fired):
  source  whole sources drawn from the same upstream split as a benchmark:
          kev `vqav2` (VQAv2 val2014 = VDB vqav2 source; COCO val2014 holds CV-Bench / BLINK / A-OKVQA-val images),
          kev `documents` rows labelled `receipt` (CORD, incl. CORD validation/test used by DI KIE),
          jev-style `naver-clova-ix/cord-v2 (train)` (contains CORD validation/test images).
  split   kev validation / test / test_ood (held-out; never train on them).
  image   the row uses an image (or video) that is a near-duplicate of any benchmark image / frame,
          at the loose threshold pHash <= 8 and dHash <= 10 (flat images and kev `blank` excluded).
  group   the row shares group_id with an excluded image row (jev-style, omni).
Writes HASH_DIR/exclude/{kev,jevstyle,omni}.csv (id, split, source, reason, group_id) and README.md.
"""

from __future__ import annotations

import collections
import glob
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import DATA, FLAT, bench_std, gray_std  # noqa: E402

PH, DH = 8, 10


def loose_pairs(hd):
    p = pd.read_parquet(hd / "image_pairs.parquet")
    p = p[(p.phash_d <= PH) & (p.dhash_d <= DH) & ~p.degenerate]
    p = p[~((p.train == "kev") & p.train_key.str.contains(r"\|blank\|"))]
    s = bench_std(set(zip(p.bench, p.bench_key, p.bench_frame)))
    return p[[s[(b, k, f)] >= FLAT for b, k, f in zip(p.bench, p.bench_key, p.bench_frame)]]


def kev(pairs):
    hit = set(pairs.loc[pairs.train == "kev", "train_key"])
    out = []
    for path in sorted(glob.glob(str(DATA / "kev-vision-decisions-full/*/*.parquet"))):
        cols = ["id", "split", "source", "questions", "image"]
        for r in pq.read_table(path, columns=cols).to_pylist():
            key = f'{r["split"]}|{r["source"]}|{r["id"]}'
            reason = None
            if r["source"] == "vqav2":
                reason = "source:vqav2(val2014)"
            elif r["source"] == "documents" and any(q.get("label") == "receipt" for q in json.loads(r["questions"]).values()):
                reason = "source:CORD(receipt)"
            elif r["split"] != "train":
                reason = f"split:{r['split']}"
            elif key in hit:
                import io

                from PIL import Image

                with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                    if gray_std(im) >= FLAT:
                        reason = "image"
            if reason:
                out.append({"id": r["id"], "split": r["split"], "source": r["source"], "reason": reason, "group_id": ""})
    return pd.DataFrame(out)


_HEAD = re.compile(r'^\{"id": "([^"]*)", "group_id": "([^"]*)", "source": "([^"]*)"')
_PATH = re.compile(r'"path": "(data/images/[^"]+)"')


def jevstyle(pairs):
    hit = set(pairs.loc[pairs.train == "jevstyle", "train_key"])
    rows = []
    for p in sorted(glob.glob(str(DATA / "jev-style-2b-v4-training/extracted/data/pool-v4/main/*.jsonl"))):
        split = Path(p).stem
        with open(p) as f:
            for line in f:
                m = _HEAD.match(line)
                if not m:
                    r = json.loads(line)
                    m_id, gid, src = r["id"], r["group_id"], r["source"]
                else:
                    m_id, gid, src = m.groups()
                img_hit = bool(hit) and '"data/images/' in line and any(x in hit for x in _PATH.findall(line))
                rows.append((m_id, split, src, gid, img_hit))
    df = pd.DataFrame(rows, columns=["id", "split", "source", "group_id", "img_hit"])
    reason = pd.Series([None] * len(df), dtype=object)
    reason[df.source.str.startswith("naver-clova-ix/cord-v2")] = "source:cord-v2"
    reason[reason.isna() & df.img_hit] = "image"
    bad_groups = set(df.loc[reason == "image", "group_id"])
    reason[reason.isna() & df.group_id.isin(bad_groups)] = "group"
    df["reason"] = reason
    return df[df.reason.notna()].drop(columns="img_hit")


def omni(pairs):
    hit = set(pairs.loc[pairs.train == "omni", "train_key"])
    rows = []
    for mod in ("image", "video"):
        for p in sorted(glob.glob(str(DATA / f"open-jev-omni-public/data/v4/{mod}/*.parquet"))):
            for r in pq.read_table(p, columns=["id", "split", "source_id", "group_id", "media"]).to_pylist():
                if any(m["sha256"] in hit for m in r["media"] or []):
                    rows.append((r["id"], r["split"], r["source_id"].split(":")[0], r["group_id"]))
    df = pd.DataFrame(rows, columns=["id", "split", "source", "group_id"]).assign(reason="image")
    groups = set(df.group_id)
    extra = []
    for p in sorted(glob.glob(str(DATA / "open-jev-omni-public/data/v4/*/*.parquet"))):
        t = pq.read_table(p, columns=["id", "split", "source_dataset", "group_id"]).to_pandas()
        t = t[t.group_id.isin(groups) & ~t.id.isin(set(df.id))]
        if len(t):
            extra.append(t.rename(columns={"source_dataset": "source"}).assign(reason="group"))
    return pd.concat([df] + extra, ignore_index=True) if extra else df


def totals():
    kev_n = collections.Counter()
    for p in glob.glob(str(DATA / "kev-vision-decisions-full/*/*.parquet")):
        kev_n[Path(p).parent.name] += pq.ParquetFile(p).metadata.num_rows
    js = json.load(open(DATA / "jev-style-2b-v4-training/extracted/data/pool-v4/main/manifest.json"))["outputs"]
    om = json.load(open(DATA / "open-jev-omni-public/LOCAL_EDITION.json"))["splits"]
    return {"kev": dict(kev_n), "jevstyle": {k: v["rows"] for k, v in js.items()}, "omni": om}


def main(hd):
    hd = Path(hd)
    out = hd / "exclude"
    out.mkdir(exist_ok=True)
    pairs = loose_pairs(hd)
    tot = totals()
    md = ["# Training-row exclusions (decontamination vs DI Vision + VisualDecisionBench)", "",
          __doc__.split("Rules")[1].split("Writes")[0].strip().replace("\n  ", "\n"), "",
          "| dataset | split | rows | excluded | by reason |", "|---|---|---:|---:|---|"]
    for name, fn in [("kev", kev), ("jevstyle", jevstyle), ("omni", omni)]:
        df = fn(pairs)
        df.to_csv(out / f"{name}.csv", index=False)
        for split, n in sorted(tot[name].items()):
            s = df[df.split == split]
            md.append(f"| {name} | {split} | {n:,} | {len(s):,} | "
                      + ", ".join(f"{k} {v:,}" for k, v in s.reason.value_counts().items()) + " |")
        print(name, len(df), df.reason.value_counts().to_dict(), flush=True)
    (out / "README.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs/leakage")
