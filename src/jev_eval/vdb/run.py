"""Run a Jev-Vision checkpoint over VisualDecisionBench with checkpoint/resume."""

from __future__ import annotations

import json
import platform
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from jev_eval.decider import Decision, JevDecider
from jev_eval.media import load_image, load_video, uniform_indices
from jev_eval.vdb import data
from jev_eval.vdb.metrics import summarize


def _now():
    return datetime.now(timezone.utc).isoformat()


def build_inputs(record, root: Path, num_frames: int, video_as: str, max_pixels: int | None):
    images, videos = [], []
    for kind, rel in data.media(record):
        if kind == "image":
            images.append(load_image(rel, root=root, max_pixels=max_pixels))
        else:
            v = load_video(root / rel, num_frames=num_frames, max_pixels=max_pixels)
            if video_as == "video":
                videos.append(v)
            else:  # "images": <=4 frames as an image sequence (model-card contract)
                pick = uniform_indices(len(v.frames), min(4, num_frames))
                images.extend(v.frames[i] for i in pick)
    return images, videos


def run(root, out_dir, model="IntelligenceLab/Jev-Vision-2B", revision=None, subsets=data.SUBSETS, num_frames=16,
        video_as="video", max_pixels=None, video_cap_pixels_per_frame=True, noul_options=data.DEFAULT_NOUL_OPTIONS, device="cuda",
        limit_states=None, resume=True):
    root, out = Path(root), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = data.load_records(root, subsets)
    if limit_states:
        # keep each subset represented when smoke-testing
        per = {}
        for r in records:
            per.setdefault(r["meta"]["benchmark_subset"], []).append(r)
        records = [r for rs in per.values() for r in rs[:limit_states]]

    results_path = out / "results.jsonl"
    done = set()
    if resume and results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["status"] == "ok":
                done.add(r["uid"])

    t0 = time.perf_counter()
    decider = JevDecider(model=model, revision=revision, device=device, max_pixels=max_pixels,
                         video_cap_pixels_per_frame=video_cap_pixels_per_frame)
    env = {
        "benchmark": data.REPO_ID,
        "dataset_root": str(root),
        "subsets": list(subsets),
        "model_source": decider.provenance,
        "protocol": {
            "video_frames": num_frames,
            "video_as": video_as,
            "video_cap_pixels_per_frame": video_cap_pixels_per_frame,
            "frame_sampling": "uniform segment centres over all decoded frames (PyAV)",
            "image_max_pixels": max_pixels or "processor native",
            "noul_options": list(noul_options),
            "option_order": "original (no shuffling)",
            "inference": "one forward per question, bs=1, shared-state media decoded once per state",
        },
        "runtime": _runtime(),
        "load_seconds": round(time.perf_counter() - t0, 1),
        "started_utc": _now(),
    }
    (out / "environment.json").write_text(json.dumps(env, indent=2, ensure_ascii=False))

    all_items = [it for r in records for it in data.items(r, noul_options)]
    todo = [r for r in records if any(it.uid not in done for it in data.items(r, noul_options))]
    n_q = sum(1 for r in todo for it in data.items(r, noul_options) if it.uid not in done)
    bar = tqdm(total=n_q, desc="VDB", unit="q")
    with results_path.open("a", encoding="utf-8") as f:
        for rec in todo:
            try:
                images, videos = build_inputs(rec, root, num_frames, video_as, max_pixels)
                media_err = None
            except Exception as e:  # decoding failure -> every question of the state errors
                media_err = e
            state = data.state_text(rec)
            for it in data.items(rec, noul_options):
                if it.uid in done:
                    continue
                row = {"uid": it.uid, "subset": it.subset, "qtype": it.qtype, "source": it.source, "target": it.target}
                s = time.perf_counter()
                try:
                    if media_err:
                        raise media_err
                    r = decider(Decision(state=state, question=it.instructions, options=it.option_texts, images=images, videos=videos))
                    row.update(status="ok", probabilities=dict(zip(it.target_keys, r["probabilities"])),
                               answer_mass=r["answer_mass"], prompt_tokens=r["prompt_tokens"],
                               image_tokens=r["image_tokens"], video_tokens=r["video_tokens"])
                except Exception as e:
                    row.update(status="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-2000:])
                row["ms"] = round((time.perf_counter() - s) * 1000, 1)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                bar.update(1)
    bar.close()
    env["completed_utc"] = _now()
    (out / "environment.json").write_text(json.dumps(env, indent=2, ensure_ascii=False))
    return score(out, [asdict(i) for i in all_items])


def score(out_dir, items: list[dict] | None = None, root=None) -> dict:
    out = Path(out_dir)
    preds, ms = {}, []
    for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["status"] == "ok":
            preds[r["uid"]] = r["probabilities"]
            ms.append(r["ms"])
        else:
            preds.setdefault(r["uid"], None)
    if items is None:
        env = json.loads((out / "environment.json").read_text())
        noul = env["protocol"]["noul_options"]
        recs = data.load_records(root or env["dataset_root"], env["subsets"])
        items = [asdict(i) for r in recs for i in data.items(r, noul)]
    errors = sum(1 for v in preds.values() if v is None)
    missing = sum(1 for i in items if i["uid"] not in preds)
    # Errors count as wrong (they stay in `items`); questions never attempted (e.g. a
    # --limit-states smoke run) are left out, and `complete` says whether that happened.
    summary = summarize([i for i in items if i["uid"] in preds], preds)
    result = {
        "complete": errors == 0 and missing == 0,
        "questions_not_attempted": missing,
        "questions_expected": len(items),
        "questions_ok": sum(1 for v in preds.values() if v is not None),
        "questions_error": errors,
        "median_ms_per_question": sorted(ms)[len(ms) // 2] if ms else None,
        "metrics": summary,
    }
    (out / "scores.json").write_text(json.dumps(result, indent=2))
    return result


def _runtime():
    import torch
    import transformers

    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
