"""VisualDecisionBench download, media verification and question conversion.

Dataset: https://huggingface.co/datasets/Valen-Team/VisualDecisionBench
Native grouped records live in ``eval.jsonl`` (one shared visual state, many questions).
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

REPO_ID = "Valen-Team/VisualDecisionBench"
SUBSETS = ("visualdecisionbench_image", "visualdecisionbench_video")
NOUL_KEYS = ("true", "false")
DEFAULT_NOUL_OPTIONS = ("Yes", "No")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(root: str | Path, revision: str | None = None) -> Path:
    """Snapshot the dataset and extract/verify ``assets.zip`` (stdlib zip, no third-party script)."""
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(REPO_ID, repo_type="dataset", local_dir=str(root), revision=revision))
    unpack(root)
    return root


def unpack(root: Path) -> None:
    manifest = [json.loads(l) for l in (root / "assets_manifest.jsonl").read_text().splitlines() if l.strip()]
    missing = [m for m in manifest if not (root / m["path"]).exists()]
    if missing:
        with zipfile.ZipFile(root / "assets.zip") as z:
            for name in z.namelist():
                target = (root / name).resolve()
                if not str(target).startswith(str(root.resolve())):
                    raise ValueError(f"unsafe path in assets.zip: {name}")
            z.extractall(root)
    verify(root, manifest)


def verify(root: Path, manifest: list[dict] | None = None) -> None:
    if manifest is None:
        manifest = [json.loads(l) for l in (root / "assets_manifest.jsonl").read_text().splitlines() if l.strip()]
    bad = [m["path"] for m in manifest if not (root / m["path"]).exists() or sha256(root / m["path"]) != m["sha256"]]
    if bad:
        raise RuntimeError(f"{len(bad)} media files missing or with wrong sha256, e.g. {bad[:3]}")


def load_records(root: str | Path, subsets=SUBSETS) -> list[dict]:
    with open(Path(root) / "eval.jsonl", encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]
    return [r for r in recs if r["meta"]["benchmark_subset"] in subsets]


@dataclass
class Item:
    """One question of a shared state, converted to the Jev option interface."""

    uid: str  # <benchmark_record_id>/<question_id>
    record_id: str
    question_id: str
    subset: str
    qtype: str  # choice | noul | score
    source: str
    instructions: str
    option_texts: list[str]  # what the model sees, in order
    target_keys: list[str]  # target distribution keys aligned with option_texts
    target: dict[str, float]

    @property
    def hard(self) -> bool:
        return max(self.target.values()) == 1.0


def state_text(record: dict) -> str:
    """Text parts of the shared-state message (images/videos are passed separately)."""
    parts = []
    for m in record["request"]["state"].get("messages", []):
        for c in m.get("content", []):
            if c.get("type") == "text":
                parts.append(c["text"])
    return "\n".join(parts)


def media(record: dict) -> list[tuple[str, str]]:
    """[(kind, relative path)] with kind in {image, video}, in message order."""
    out = []
    for m in record["request"]["state"].get("messages", []):
        for c in m.get("content", []):
            if c.get("type") == "image_url":
                out.append(("image", c["image_url"]["url"]))
            elif c.get("type") == "video_url":
                out.append(("video", c["video_url"]["url"]))
    return out


def items(record: dict, noul_options=DEFAULT_NOUL_OPTIONS) -> Iterator[Item]:
    rid = record["meta"]["benchmark_record_id"]
    for qid, q in record["request"]["questions"].items():
        t = q["type"]
        target = {k: float(v) for k, v in record["targets"][qid]["probabilities"].items()}
        if t == "choice":
            keys = list(q["criteria"].keys())
            texts = [str(v) for v in q["criteria"].values()]
        elif t == "noul":
            keys, texts = list(NOUL_KEYS), list(noul_options)
        elif t == "score":
            # ordered levels keyed "0", "1", ...; never reorder
            texts = [str(v) for v in q["criteria"]]
            keys = [str(i) for i in range(len(texts))]
        else:
            raise ValueError(f"unknown question type {t}")
        if set(keys) != set(target):
            raise ValueError(f"{rid}/{qid}: option keys {keys} != target keys {list(target)}")
        yield Item(uid=f"{rid}/{qid}", record_id=rid, question_id=qid, subset=record["meta"]["benchmark_subset"],
                   qtype=t, source=record["meta"].get("source", ""), instructions=q["instructions"],
                   option_texts=texts, target_keys=keys, target=target)
