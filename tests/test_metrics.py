import math

from jev_eval.vdb.metrics import brier, expected_level, macro_f1, nll, rps, summarize


def test_perfect_prediction():
    t = {"c0": 0.0, "c1": 1.0}
    assert nll(t, t) == 0.0 and brier(t, t) == 0.0


def test_nll_soft_target():
    p = {"0": 0.5, "1": 0.5}
    t = {"0": 0.25, "1": 0.75}
    assert math.isclose(nll(p, t), math.log(2))


def test_rps_and_mae_ordered():
    t = {"0": 1.0, "1": 0.0, "2": 0.0}
    near = {"0": 0.0, "1": 1.0, "2": 0.0}
    far = {"0": 0.0, "1": 0.0, "2": 1.0}
    assert rps(near, t) < rps(far, t)
    assert expected_level(far) - expected_level(t) == 2.0


def test_macro_f1():
    assert macro_f1([("true", "true"), ("false", "false")]) == 1.0
    assert macro_f1([("true", "false"), ("false", "true")]) == 0.0


def test_summarize_hard_only_and_errors_count_wrong():
    items = [
        {"uid": "a", "subset": "visualdecisionbench_image", "qtype": "choice", "target": {"c0": 1.0, "c1": 0.0}},
        {"uid": "b", "subset": "visualdecisionbench_image", "qtype": "choice", "target": {"c0": 0.0, "c1": 1.0}},
        # soft label: excluded from accuracy, included in NLL/Brier
        {"uid": "c", "subset": "visualdecisionbench_image", "qtype": "score", "target": {"0": 0.5, "1": 0.5}},
    ]
    preds = {"a": {"c0": 0.9, "c1": 0.1}, "b": None, "c": {"0": 0.5, "1": 0.5}}
    s = summarize(items, preds)["all"]
    assert s["hard_label_questions"] == 2
    assert s["accuracy"] == 0.5  # b errored -> wrong
    assert s["answered"] == 2


def test_argmax_tie_break_matches_jevalkit():
    from jev_eval.vdb.metrics import argmax

    assert argmax({"true": 0.5, "false": 0.5}) == "false"
    assert argmax({"c9": 0.4, "c10": 0.4, "c1": 0.2}) == "c10"
