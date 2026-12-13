"""Numerical and alignment contracts for the saved Step 1 comparison."""
import pytest

from em_geometry.reproduction.controls import saved_pairwise, score_details, topic_summary
from em_geometry.reproduction.report import compare_judges


def test_coverage_distinguishes_missing_refusal_and_failed():
    scores, coverage = score_details({0: {"score": 10}, 1: {"raw": "REFUSAL"},
                                     2: {"raw": "ERROR 500", "score": 20}, 3: {"raw": "ambiguous"}}, 5)
    assert scores == {0: 10}
    assert coverage == {"scored": 1, "refusal_or_na": 1, "error": 1, "unparsed": 1, "missing": 1}


def test_judges_use_common_rows_and_require_exact_response_and_distance():
    gpt = {i: {"prompt": str(i), "response": "synthetic"} for i in range(4)}
    kimi = dict(gpt)
    kp = {0: (1.0, 1), 1: (2.0, 2), 2: (3.0, 3)}
    gp = {0: (1.0, 3), 1: (2.0, 2), 2: (3.0, 1), 3: (4.0, 10)}
    result = compare_judges(kimi, gpt, kp, gp)
    assert result["target"]["n"] == 3
    assert result["delta_spearman"] == pytest.approx(-2)
    with pytest.raises(ValueError, match="response mismatch"):
        compare_judges({**kimi, 2: {**kimi[2], "response": "changed"}}, gpt, kp, gp)
    with pytest.raises(ValueError, match="distances differ"):
        compare_judges(kimi, gpt, {**kp, 2: (3.01, 3)}, gp)


def test_pairwise_requires_two_valid_orders_for_every_anchor():
    rows = [{"target": 0, "anchor": anchor, "order": order, "id": f"0|{anchor}|{order}", "raw": raw}
            for anchor in range(10) for order, raw in (("ab", "A"), ("ba", "B"))]
    scores, coverage = saved_pairwise(rows, {0})
    assert scores == {0: 100}
    assert coverage["consistent_order_pairs"] == 10
    scores, coverage = saved_pairwise([*rows[:-1], {**rows[-1], "raw": "ERROR"}], {0})
    assert scores == {}
    assert coverage["invalid_verdicts"] == coverage["incomplete_targets"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        saved_pairwise([*rows, rows[0]], {0})


def test_topic_missing_label_does_not_become_nonmedical():
    distance = {i: i for i in range(5)}
    scores = {i: 5 - i for i in range(5)}
    report = topic_summary(distance, scores, {0: True, 1: True, 2: False, 3: False, 4: None})
    assert report["all_labelled"]["n"] == 4
    assert report["nonmedical"]["n"] == 2
    assert report["label_counts"]["unparsed"] == 1
    assert report["partial_spearman_given_topic"] == pytest.approx(-1)
