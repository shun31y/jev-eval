"""jev-eval command line.

    jev-eval vdb download --root data/VisualDecisionBench
    jev-eval vdb run --root data/VisualDecisionBench --out runs/vdb/jev-vision-2b
    jev-eval vdb score --out runs/vdb/jev-vision-2b
    jev-eval report runs/vdb/* runs/di-vision/*

Decision Index Vision is run through the official kit (see README / scripts/run_di_vision.sh).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _vdb(args):
    from jev_eval.vdb import data, run

    if args.cmd == "download":
        print(data.download(args.root, revision=args.revision))
    elif args.cmd == "verify":
        data.verify(Path(args.root))
        print("ok")
    elif args.cmd == "run":
        res = run.run(args.root, args.out, model=args.model, revision=args.model_revision, subsets=args.subsets,
                      num_frames=args.frames, video_as=args.video_as, max_pixels=args.max_pixels, device=args.device,
                      video_cap_pixels_per_frame=not args.no_video_frame_cap,
                      limit_states=args.limit_states, resume=not args.fresh)
        print(json.dumps({k: v for k, v in res.items() if k != "metrics"}, indent=2))
        print(json.dumps(res["metrics"].get("all"), indent=2))
    elif args.cmd == "score":
        res = run.score(args.out, root=args.root)
        print(json.dumps(res, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser("jev-eval")
    sub = p.add_subparsers(dest="bench", required=True)

    v = sub.add_parser("vdb", help="VisualDecisionBench")
    vs = v.add_subparsers(dest="cmd", required=True)
    d = vs.add_parser("download")
    d.add_argument("--root", default="data/VisualDecisionBench")
    d.add_argument("--revision")
    c = vs.add_parser("verify")
    c.add_argument("--root", default="data/VisualDecisionBench")
    r = vs.add_parser("run")
    r.add_argument("--root", default="data/VisualDecisionBench")
    r.add_argument("--out", required=True)
    r.add_argument("--model", default="IntelligenceLab/Jev-Vision-2B")
    r.add_argument("--model-revision")
    r.add_argument("--subsets", nargs="+", default=["visualdecisionbench_image", "visualdecisionbench_video"])
    r.add_argument("--frames", type=int, default=16, help="uniformly sampled frames per video (protocol: 16)")
    r.add_argument("--video-as", choices=["video", "images"], default="video",
                   help="video: Qwen3-VL video input with all frames; images: <=4 frames as an image sequence (model-card contract)")
    r.add_argument("--max-pixels", type=int, default=None, help="per-image pixel cap; default = processor native")
    r.add_argument("--no-video-frame-cap", action="store_true",
                   help="disable the qwen-vl-utils per-frame pixel cap (transformers<5.22 default behaviour)")
    r.add_argument("--device", default="cuda")
    r.add_argument("--limit-states", type=int, help="smoke test: first N states per subset")
    r.add_argument("--fresh", action="store_true", help="ignore existing results.jsonl")
    s = vs.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--root", help="override dataset root recorded in environment.json")
    v.set_defaults(func=_vdb)

    rp = sub.add_parser("report", help="markdown comparison table over run directories")
    rp.add_argument("runs", nargs="+")
    rp.set_defaults(func=lambda a: print(report(a.runs)))

    args = p.parse_args(argv)
    args.func(args)


def report(run_dirs) -> str:
    vdb_rows, di_rows = [], []
    for d in map(Path, run_dirs):
        if (d / "scores.json").exists():
            s = json.loads((d / "scores.json").read_text())
            m = s["metrics"]
            g = lambda k, f: m.get(k, {}).get(f)
            vdb_rows.append([d.name, s["complete"], g("all", "accuracy"), g("image", "accuracy"), g("video", "accuracy"),
                             g("all/choice", "accuracy"), g("all/noul", "accuracy"), g("all/score", "accuracy"),
                             g("all", "nll"), g("all", "brier"), g("all/score", "score_rps"), g("all/noul", "noul_macro_f1")])
        if (d / "vision-scores.json").exists():
            s = json.loads((d / "vision-scores.json").read_text())
            di_rows.append((d.name, s))
    out = []
    if vdb_rows:
        out += ["### VisualDecisionBench", "",
                "| run | complete | acc (all) | acc image | acc video | choice | noul | score | NLL | Brier | RPS | noul F1 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        out += ["| " + " | ".join(_fmt(x) for x in row) + " |" for row in vdb_rows]
        out.append("")
    if di_rows:
        benches = sorted({b for _, s in di_rows for b in (s.get("benchmarks") or {})})
        out += ["### Decision Index Vision (public)", "", "| run | complete | index | " + " | ".join(benches) + " |",
                "|---|---|---:|" + "---:|" * len(benches)]
        for name, s in di_rows:
            bs = s.get("benchmarks") or {}
            out.append(f"| {name} | {s.get('complete')} | {_fmt(s.get('public_vision_index'))} | "
                       + " | ".join(_fmt(100 * bs[b]["skill"]) if b in bs and bs[b].get("skill") is not None else "-" for b in benches) + " |")
    return "\n".join(out)


def _fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.4f}" if abs(x) < 1.5 else f"{x:.2f}"
    return str(x)


if __name__ == "__main__":
    main()
