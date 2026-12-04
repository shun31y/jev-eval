"""All-pairs near-duplicate search between benchmark and training perceptual hashes.

    python -I scripts/leakage/match_images.py HASH_DIR OUT.parquet [--phash 10] [--dhash 14]

Reads HASH_DIR/hash_{di_vision,vdb,kev,jevstyle,omni,valen}.parquet (from hash_media.py) and writes every
(bench, train) pair with pHash Hamming <= --phash and dHash Hamming <= --dhash.  Hashes with
fewer than 8 or more than 56 set bits (flat / near-uniform images or frames) are flagged
`degenerate` because they collide by construction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BENCHES = ["di_vision", "vdb"]
TRAINS = ["kev", "jevstyle", "omni", "valen"]


def load(d, name):
    t = pq.read_table(Path(d) / f"hash_{name}.parquet").to_pandas()
    t["ph"] = t["phash"].to_numpy(np.int64).view(np.uint64)
    t["dh"] = t["dhash"].to_numpy(np.int64).view(np.uint64)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hash_dir")
    ap.add_argument("out")
    ap.add_argument("--phash", type=int, default=10)
    ap.add_argument("--dhash", type=int, default=14)
    a = ap.parse_args()
    out = []
    for b in BENCHES:
        B = load(a.hash_dir, b)
        bp, bd = B["ph"].to_numpy(), B["dh"].to_numpy()
        for t in TRAINS:
            T = load(a.hash_dir, t)
            tp, td = T["ph"].to_numpy(), T["dh"].to_numpy()
            n = 0
            for s in range(0, len(tp), 4096):
                dp = np.bitwise_count(bp[:, None] ^ tp[None, s:s + 4096])
                i, j = np.nonzero(dp <= a.phash)
                if not len(i):
                    continue
                j = j + s
                dd = np.bitwise_count(bd[i] ^ td[j])
                k = dd <= a.dhash
                for ii, jj, p, q in zip(i[k], j[k], dp[i[k], j[k] - s], dd[k]):
                    pc = int(np.bitwise_count(bp[ii]))
                    out.append({
                        "bench": b, "bench_key": B["key"].iat[ii], "bench_frame": int(B["frame"].iat[ii]),
                        "bench_wh": f'{B["w"].iat[ii]}x{B["h"].iat[ii]}',
                        "train": t, "train_key": T["key"].iat[jj], "train_frame": int(T["frame"].iat[jj]),
                        "train_wh": f'{T["w"].iat[jj]}x{T["h"].iat[jj]}',
                        "phash_d": int(p), "dhash_d": int(q), "degenerate": pc < 8 or pc > 56,
                    })
                    n += 1
            print(f"{b} x {t}: {len(B)} x {len(T)} -> {n} pairs", flush=True)
    pq.write_table(pa.Table.from_pylist(out), a.out)
    print(f"wrote {len(out)} pairs -> {a.out}")


if __name__ == "__main__":
    main()
