"""Synthetic anchor tests; actual pinned evidence is a separate CLI check."""
import json

import numpy as np
import pytest

from em_geometry.reproduction import replay
from em_geometry.reproduction.__main__ import main
from em_geometry.reproduction.inputs import anchor_config, evidence_inputs


def test_missing_evidence_is_error_without_output(tmp_path, capsys):
    output = tmp_path / "out"
    with pytest.raises(SystemExit) as err:
        main(["anchors", "--evidence-root", str(tmp_path / "not-present"), "--out-dir", str(output)])
    assert err.value.code == 1
    assert "No such file" in capsys.readouterr().err
    assert not output.exists()


def test_evidence_output_roots_cannot_overlap(tmp_path, capsys):
    root = tmp_path / "evidence"
    root.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(root)
    for out in (alias, root / "out", tmp_path):
        with pytest.raises(SystemExit) as err:
            main(["anchors", "--evidence-root", str(root), "--out-dir", str(out)])
        assert err.value.code == 1
        assert "must not overlap" in capsys.readouterr().err
    assert list(root.iterdir()) == []


def test_output_symlink_is_rejected_before_computation(tmp_path, capsys):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "untouched").write_text("untouched")
    out = tmp_path / "out"
    out.mkdir()
    (out / "replay_anchors.json").symlink_to(evidence / "untouched")
    with pytest.raises(SystemExit):
        main(["anchors", "--evidence-root", str(evidence), "--out-dir", str(out)])
    assert "symlink" in capsys.readouterr().err
    assert (evidence / "untouched").read_text() == "untouched"


def test_csv_recomputed_and_expected_anchor_only_asserts(tmp_path):
    path = tmp_path / "synthetic.csv"
    path.write_text("idx,score,d_layer1\n0,3,1\n1,2,2\n2,1,3\n")
    case = {"id": "synthetic-only", "path": path.name, "layer": 1, "n": 3, "spearman": -1.}
    result = replay.replay_csv(tmp_path, case, 1e-6)
    assert result["spearman"] == -1
    for bad in ({"spearman": .5}, {"n": 4}):
        with pytest.raises(ValueError):
            replay.replay_csv(tmp_path, {**case, **bad}, 1e-6)


def test_repeat_recomputed_and_rejects_invalid_scores(tmp_path):
    d = np.column_stack([np.zeros(8), np.arange(8), np.arange(8)[::-1], np.arange(8)]).astype(np.float32)
    np.save(tmp_path / "synthetic.npy", d)
    reference = [{"idx": i, "prompt": f"synthetic-p{i}", "response": f"synthetic-r{i}"} for i in range(8)]
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    records = [dict(row, score=8 - row["idx"], error=False) for row in reference]
    spec = {"distances": "synthetic.npy", "reference": "reference.json", "shape": [8, 4],
            "dtype": "float32", "layers": [1, 2], "bin_size": 2, "sort": "default", "drop": 0}
    case = {"id": "synthetic-only", "path": "pass.json", "layer": 1, "mean_rp": -1.}
    (tmp_path / "pass.json").write_text(json.dumps(records[::-1]))
    result = replay.replay_repeat(tmp_path, spec, case, 1e-6)
    assert result["best"]["mean_rp"] == pytest.approx(-1.)
    assert result["best"]["layer"] == 1
    for change in ({"score": None}, {"score": True}, {"error": True}):
        (tmp_path / "pass.json").write_text(json.dumps([{**records[0], **change}, *records[1:]]))
        with pytest.raises(ValueError):
            replay.replay_repeat(tmp_path, spec, case, 1e-6)


def test_packaged_anchor_and_input_contract():
    config = anchor_config()
    spec = config["repeats"]
    cases = config["csv"] + spec["passes"]
    assert len(cases) == len({c["id"] for c in cases}) == 7
    assert {f"data/{path}" for path in [spec["reference"], spec["distances"], *(c["path"] for c in cases)]} <= evidence_inputs()
