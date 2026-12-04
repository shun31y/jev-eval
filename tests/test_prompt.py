import json

import pytest

from jev_eval.decider import Decision, build_prompt
from jev_eval.media import fit, uniform_indices
from jev_eval.vdb.data import items


def test_prompt_matches_model_card():
    p = build_prompt(Decision(state={"goal": "x"}, question="Q?", options=["a", "b"], images=[object()]))
    assert p.startswith("<|im_start|>system\nJudge the image using the supplied context.")
    assert "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Context: " + json.dumps({"goal": "x"}) in p
    assert "Question: Q?\nA. a\nB. b\nAnswer with one option letter only.<|im_end|>" in p
    assert p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:\n")


def test_option_bounds():
    with pytest.raises(ValueError):
        build_prompt(Decision(state="", question="q", options=["only"]))


def test_fit_caps_pixels():
    w, h = fit(4000, 3000, 1_638_400)
    assert w * h <= 1_638_400 and abs(w / h - 4 / 3) < 0.01
    assert fit(100, 100, 1_638_400) == (100, 100)


def test_uniform_indices():
    assert uniform_indices(10, 16) == list(range(10))
    idx = uniform_indices(160, 16)
    assert len(idx) == 16 and idx == sorted(set(idx))


def _rec(questions, targets):
    return {"request": {"questions": questions}, "targets": targets,
            "meta": {"benchmark_record_id": "r0", "benchmark_subset": "visualdecisionbench_image", "source": "s"}}


def test_items_conversion():
    rec = _rec(
        {"q0": {"type": "choice", "instructions": "c?", "criteria": {"c0": "x", "c1": "y"}},
         "q1": {"type": "noul", "instructions": "n?"},
         "q2": {"type": "score", "instructions": "s?", "criteria": ["low", "mid", "high"]}},
        {"q0": {"probabilities": {"c0": 0, "c1": 1}},
         "q1": {"probabilities": {"true": 1.0, "false": 0.0}},
         "q2": {"probabilities": {"0": 0.2, "1": 0.3, "2": 0.5}}},
    )
    it = {i.question_id: i for i in items(rec)}
    assert it["q0"].option_texts == ["x", "y"] and it["q0"].target_keys == ["c0", "c1"] and it["q0"].hard
    assert it["q1"].option_texts == ["Yes", "No"] and it["q1"].target_keys == ["true", "false"]
    assert it["q2"].target_keys == ["0", "1", "2"] and not it["q2"].hard
