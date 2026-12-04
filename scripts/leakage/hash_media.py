"""Perceptual hashes (pHash + dHash, 64-bit) for every image / sampled video frame of one corpus.

    python -I scripts/leakage/hash_media.py CORPUS OUT.parquet [--workers N]

CORPUS is one of: di_vision, vdb, kev, jevstyle, omni, valen.  Paths come from the env vars below
(defaults are this machine's layout).  Each output row is one image or one video frame:
corpus, key, frame, phash, dhash, w, h  (key identifies the asset; see the per-corpus readers).
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

BENCH = Path(os.environ.get("BENCH_ROOT", "/mnt/ssd2/shun/benchmarks"))
DATA = Path(os.environ.get("DATA_ROOT", "/mnt/ssd2/shun/datasets/jev"))
VIDEO_FRAMES_BENCH = 16  # VDB protocol: 16 uniformly sampled frames
VIDEO_FRAMES_TRAIN = 4


def _dct_matrix(n=32):
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * np.sqrt(2 / n)
    m[0] /= np.sqrt(2)
    return m


_D = _dct_matrix()
_BITS = (1 << np.arange(64, dtype=np.uint64)).astype(np.uint64)


def _pack(bits):
    return int((bits.astype(np.uint64) * _BITS).sum())


def hashes(img: Image.Image):
    g = img.convert("L")
    a = np.asarray(g.resize((32, 32), Image.LANCZOS), dtype=np.float64)
    c = (_D @ a @ _D.T)[:8, :8].ravel()
    ph = _pack(c > np.median(c[1:]))
    b = np.asarray(g.resize((9, 8), Image.LANCZOS), dtype=np.int16)
    dh = _pack((b[:, 1:] > b[:, :-1]).ravel())
    return np.uint64(ph).astype(np.int64).item(), np.uint64(dh).astype(np.int64).item()


def _img_row(corpus, key, img, frame=-1):
    ph, dh = hashes(img)
    return {"corpus": corpus, "key": key, "frame": frame, "phash": ph, "dhash": dh, "w": img.width, "h": img.height}


def video_frames(src, n):
    import av

    with av.open(src) as c:
        s = c.streams.video[0]
        frames = [f.to_image() for f in c.decode(s)]
    if not frames:
        return []
    idx = sorted(set(np.linspace(0, len(frames) - 1, n).round().astype(int).tolist()))
    return [(i, frames[i]) for i in idx]


# ---------------------------------------------------------------- tasks (each returns list of rows)

def task_files(corpus, paths, root):
    out = []
    for p in paths:
        try:
            with Image.open(p) as im:
                out.append(_img_row(corpus, str(Path(p).relative_to(root)), im))
        except Exception as e:  # noqa: BLE001
            print(f"WARN {p}: {e}", file=sys.stderr)
    return out


def task_video_files(corpus, paths, root, n):
    out = []
    for p in paths:
        try:
            for i, im in video_frames(str(p), n):
                out.append(_img_row(corpus, str(Path(p).relative_to(root)), im, i))
        except Exception as e:  # noqa: BLE001
            print(f"WARN {p}: {e}", file=sys.stderr)
    return out


def task_kev(path, rg):
    import pyarrow.parquet as pq

    t = pq.ParquetFile(path).read_row_group(rg, columns=["id", "split", "source", "image"]).to_pylist()
    out = []
    for r in t:
        if not r["image"] or not r["image"].get("bytes"):
            continue
        with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
            out.append(_img_row("kev", f'{r["split"]}|{r["source"]}|{r["id"]}', im))
    return out


def task_omni_assets(path, rg, kind):
    import pyarrow.parquet as pq

    t = pq.ParquetFile(path).read_row_group(rg).to_pylist()
    out = []
    for r in t:
        blob = r[kind]["bytes"]
        try:
            if kind == "image":
                with Image.open(io.BytesIO(blob)) as im:
                    out.append(_img_row("omni", r["sha256"], im))
            else:
                for i, im in video_frames(io.BytesIO(blob), VIDEO_FRAMES_TRAIN):
                    out.append(_img_row("omni", r["sha256"], im, i))
        except Exception as e:  # noqa: BLE001
            print(f"WARN omni {r['sha256']}: {e}", file=sys.stderr)
    return out


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


def row_groups(paths):
    import pyarrow.parquet as pq

    return [(p, i) for p in paths for i in range(pq.ParquetFile(p).num_row_groups)]


def plan(corpus):
    if corpus == "di_vision":
        root = BENCH / "decision-index/vision"
        imgs = sorted({i for l in open(root / "vision-rows.jsonl") for i in json.loads(l)["images"]})
        return [(task_files, ("di_vision", [str(root / p) for p in c], str(root))) for c in chunks(imgs, 200)]
    if corpus == "vdb":
        root = BENCH / "VisualDecisionBench"
        files = sorted(p for p in (root / "assets").rglob("*") if p.is_file())
        imgs = [str(p) for p in files if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        vids = [str(p) for p in files if p.suffix.lower() == ".mp4"]
        return ([(task_files, ("vdb", c, str(root))) for c in chunks(imgs, 100)]
                + [(task_video_files, ("vdb", c, str(root), VIDEO_FRAMES_BENCH)) for c in chunks(vids, 2)])
    if corpus == "kev":
        paths = sorted(glob.glob(str(DATA / "kev-vision-decisions-full/*/*.parquet")))
        return [(task_kev, a) for a in row_groups(paths)]
    if corpus == "jevstyle":
        root = DATA / "jev-style-2b-v4-training/extracted"
        imgs = sorted(str(p) for p in (root / "data/images").rglob("*") if p.is_file() and not p.name.startswith("._"))
        return [(task_files, ("jevstyle", c, str(root))) for c in chunks(imgs, 500)]
    if corpus == "valen":
        root = DATA / "Valen-Training-General-100k"
        imgs = sorted(str(p) for p in (root / "assets").rglob("*") if p.is_file())
        return [(task_files, ("valen", c, str(root))) for c in chunks(imgs, 500)]
    if corpus == "omni":
        r = DATA / "open-jev-omni-public/assets"
        return ([(task_omni_assets, (p, g, "image")) for p, g in row_groups(sorted(glob.glob(str(r / "image/*.parquet"))))]
                + [(task_omni_assets, (p, g, "video")) for p, g in row_groups(sorted(glob.glob(str(r / "video/*.parquet"))))])
    raise SystemExit(f"unknown corpus {corpus}")


def _run(t):
    fn, args = t
    return fn(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks = plan(a.corpus)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_run, tasks), 1):
            rows.extend(r)
            if i % max(1, len(tasks) // 20) == 0:
                print(f"{a.corpus}: {i}/{len(tasks)} tasks, {len(rows)} hashes", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), a.out)
    print(f"{a.corpus}: wrote {len(rows)} hashes -> {a.out}")


if __name__ == "__main__":
    main()
