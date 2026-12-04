"""VisualDecisionBench metrics, following the dataset card's evaluation protocol.

* accuracy: argmax on hard-label questions only (combined denominator 8,843);
  missing / errored predictions count as wrong.
* NLL (cross-entropy vs. the target distribution) and Brier score on all targets.
* Score questions: expected-level MAE and ranked probability score (RPS).
* Noul: macro F1 (hard labels).
Reported per subset x type, per subset, and combined.
"""

from __future__ import annotations

import math
from collections import defaultdict

EPS = 1e-12


def nll(p: dict, t: dict) -> float:
    return -sum(tv * math.log(max(p.get(k, 0.0), EPS)) for k, tv in t.items() if tv > 0)


def brier(p: dict, t: dict) -> float:
    return sum((p.get(k, 0.0) - tv) ** 2 for k, tv in t.items())


def _ordered(d: dict) -> list[float]:
    return [d.get(str(i), 0.0) for i in range(len(d))]


def expected_level(d: dict) -> float:
    return sum(i * v for i, v in enumerate(_ordered(d)))


def rps(p: dict, t: dict) -> float:
    pp, tt = _ordered(p), _ordered(t)
    k = len(tt)
    if k < 2:
        return 0.0
    cp = ct = s = 0.0
    for i in range(k - 1):
        cp += pp[i]
        ct += tt[i]
        s += (cp - ct) ** 2
    return s / (k - 1)


def argmax(d: dict) -> str:
    # JevalKit rule: highest probability, ties broken by the lexically smallest key
    # (bf16 letter logits make exact ties common, ~4% of image questions).
    return min(d, key=lambda k: (-d[k], k))


def macro_f1(pairs: list[tuple[str, str | None]], labels=("true", "false")) -> float:
    f1s = []
    for c in labels:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s)


def ece(conf_correct: list[tuple[float, bool]], bins: int = 15) -> float | None:
    if not conf_correct:
        return None
    buckets = defaultdict(list)
    for c, ok in conf_correct:
        buckets[min(bins - 1, int(c * bins))].append((c, ok))
    n = len(conf_correct)
    return sum(len(b) / n * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b)) for b in buckets.values())


def summarize(items: list[dict], preds: dict[str, dict | None]) -> dict:
    """items: Item-like dicts (uid, subset, qtype, target); preds: uid -> {key: prob} or None."""
    groups: dict[str, list] = defaultdict(list)
    for it in items:
        sub = it["subset"].replace("visualdecisionbench_", "")
        for g in (f"{sub}/{it['qtype']}", sub, f"all/{it['qtype']}", "all"):
            groups[g].append(it)
    out = {}
    for g, its in sorted(groups.items()):
        hard = [i for i in its if max(i["target"].values()) == 1.0]
        answered = [i for i in its if preds.get(i["uid"]) is not None]
        correct = [i for i in hard if preds.get(i["uid"]) is not None and argmax(preds[i["uid"]]) == argmax(i["target"])]
        m = {
            "questions": len(its),
            "answered": len(answered),
            "hard_label_questions": len(hard),
            "accuracy": len(correct) / len(hard) if hard else None,
            # probabilistic metrics over answered questions (coverage reported separately)
            "nll": _mean([nll(preds[i["uid"]], i["target"]) for i in answered]),
            "brier": _mean([brier(preds[i["uid"]], i["target"]) for i in answered]),
            "ece_hard": ece([(max(preds[i["uid"]].values()), i in correct) for i in hard if preds.get(i["uid"]) is not None]),
        }
        scores = [i for i in answered if i["qtype"] == "score"]
        if scores:
            m["score_mae"] = _mean([abs(expected_level(preds[i["uid"]]) - expected_level(i["target"])) for i in scores])
            m["score_rps"] = _mean([rps(preds[i["uid"]], i["target"]) for i in scores])
        nouls = [i for i in hard if i["qtype"] == "noul"]
        if nouls:
            m["noul_macro_f1"] = macro_f1([(argmax(i["target"]), argmax(preds[i["uid"]]) if preds.get(i["uid"]) else None) for i in nouls])
        out[g] = m
    return out


def _mean(xs):
    return sum(xs) / len(xs) if xs else None
