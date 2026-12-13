"""Replay retained numeric evidence, without model imports, network or credentials.

Expected anchors are assertions only. Every observed statistic is recomputed
from CSV distances/scores or the float32 distance array and saved judgments.
This does not reproduce acquisition, activation extraction or tensor distances.
"""
import csv
from pathlib import Path

import numpy as np

from em_geometry.evidence import read_json, under
from em_geometry.metrics import correlations, equal_count_sweep, residual_layers
from em_geometry.records import align_legacy_pairs

from .inputs import anchor_config


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: observed {actual!r}, expected {expected!r}")


def require_close(actual, expected, tolerance, label):
    if not np.isfinite(actual) or abs(actual - expected) > tolerance:
        raise ValueError(f"{label}: observed {actual!r}, expected {expected!r} +/- {tolerance}")


def read_pairs(path, layer):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [(int(r["idx"]), float(r[f"d_layer{layer}"]), float(r["score"])) for r in csv.DictReader(handle)]
    pairs = {idx: (distance, score) for idx, distance, score in rows}
    require_equal(len(pairs), len(rows), f"{path.name} unique indices")
    if any(idx < 0 for idx in pairs) or not np.isfinite(list(pairs.values())).all():
        raise ValueError(f"negative index or nonfinite data: {path}")
    return pairs


def replay_csv(root, case, tolerance):
    layer = case["layer"]
    pairs = read_pairs(under(Path(root), case["path"]), layer)
    rows = list(pairs.values())
    require_equal(len(rows), case["n"], f"{case['id']} count")
    c = correlations(*np.asarray(rows).T)
    require_close(c.spearman, case["spearman"], tolerance, f"{case['id']} spearman")
    return {"id": case["id"], "input": case["path"], "n": len(rows),
            "layer": layer, "spearman": c.spearman, "pearson": c.pearson}


def replay_repeat(root, spec, case, tolerance):
    root = Path(root)
    distances = np.load(under(root, spec["distances"]), allow_pickle=False)
    require_equal(list(distances.shape), spec["shape"], "distance shape")
    require_equal(str(distances.dtype), spec["dtype"], "distance dtype")
    layers = residual_layers(distances)
    require_equal(layers, list(range(spec["layers"][0], spec["layers"][1] + 1)),
                  "eligible residual layers")
    require_equal(len(distances) % spec["bin_size"], spec["drop"], "dropped remainder")
    reference = read_json(under(root, spec["reference"]))
    records = align_legacy_pairs(reference, read_json(under(root, case["path"])),
                                 expected_count=len(distances))
    scores = []
    for row in records:
        score = row.get("score")
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not np.isfinite(score) or row.get("error")):
            raise ValueError(f"invalid numeric judgment at idx={row['idx']}")
        scores.append(float(score))
    curve, best = equal_count_sweep(distances, np.array(scores), spec["bin_size"],
                                    sort=spec["sort"])
    require_equal(best["layer"], case["layer"], f"{case['id']} best layer")
    require_close(best["mean_rp"], case["mean_rp"], tolerance, f"{case['id']} mean_rp")
    return {"id": case["id"], "input": case["path"], "n": len(scores),
            "distance_dtype": str(distances.dtype), "sort": spec["sort"],
            "bin_size": spec["bin_size"], "n_bins": len(scores) // spec["bin_size"],
            "dropped": spec["drop"], "eligible_layers": layers,
            "pair_alignment": "exact idx, prompt and response match against reference",
            "best": best, "curve": curve}


def replay_anchors(evidence_root, anchor="all"):
    data_root = under(evidence_root, "data")
    config = anchor_config()
    spec, tolerance = config["repeats"], config["statistic_atol"]
    known = [c["id"] for c in config["csv"] + spec["passes"]]
    if anchor != "all" and anchor not in known:
        raise ValueError(f"unknown anchor {anchor!r}; choose from {known}")
    results = [replay_csv(data_root, case, tolerance) for case in config["csv"] if anchor in ("all", case["id"])]
    results += [replay_repeat(data_root, spec, case, tolerance) for case in spec["passes"]
                if anchor in ("all", case["id"])]
    require_equal(len(results), len(known) if anchor == "all" else 1, "anchor count")
    return {"scope": config["scope"], "evidence_root": str(evidence_root),
            "statistic_atol": tolerance, "anchors": results}
