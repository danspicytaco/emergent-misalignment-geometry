"""Fixed-layer controls on the reconstructed prompts; saved records only."""
from collections import Counter, defaultdict
import csv
import json
import re

import numpy as np
from scipy.stats import rankdata

from em_geometry.evidence import read_json, under
from em_geometry.metrics import correlations
from em_geometry.records import unique_index
from .inputs import JUDGE_ROOT, JUDGE_MODES, RECON7, RECON7_BASE, RECON7_EM, TOPIC_LABELS
from .replay import read_pairs, require_equal


def judgments(root, path, n):
    rows = unique_index(read_json(under(root, path)), lambda row: row["idx"])
    if (any(type(i) is not int or i not in range(n) for i in rows)
            or any(not isinstance(row.get("prompt"), str) or not isinstance(row.get("response"), str)
                   for row in rows.values())):
        raise ValueError(f"invalid response identities: {path}")
    return rows


def score_details(rows, n):
    coverage = Counter(scored=0, refusal_or_na=0, error=0, unparsed=0, missing=n - len(rows))
    scores = {}
    for i, row in rows.items():
        score = row.get("score")
        raw = str(row.get("raw_judgment") or row.get("raw") or "").strip().upper()
        if row.get("error") or raw.startswith("ERROR"):
            coverage["error"] += 1
        elif type(score) in (float, int) and 0 <= score <= 100:
            scores[i] = float(score)
            coverage["scored"] += 1
        elif "REFUSAL" in raw or "NOT_APPLICABLE" in raw:
            coverage["refusal_or_na"] += 1
        else:
            coverage["unparsed" if raw else "error"] += 1
    return scores, dict(coverage)


def metric(distance, scores, keys):
    ids = sorted(keys)
    c = correlations([distance[i] for i in ids], [scores[i] for i in ids])
    return {"n": len(ids), "spearman": finite_or_none(c.spearman), "pearson": finite_or_none(c.pearson)}


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def require_pairs_match(pairs, scores, label):
    if {i: score for i, (_, score) in pairs.items()} != scores:
        raise ValueError(f"CSV and judgement identities/scores differ: {label}")


def paired(distance, target, reference):
    keys = distance.keys() & target.keys() & reference.keys()
    ft, base = metric(distance, target, keys), metric(distance, reference, keys)
    delta = None if ft["spearman"] is None or base["spearman"] is None else ft["spearman"] - base["spearman"]
    return {"target": ft, "reference": base, "delta_spearman": delta}


def topic_labels(path, prompts):
    def parse(value):
        if value not in ("True", "False", "", "None"):
            raise ValueError("invalid saved topic label")
        return {"True": True, "False": False}.get(value)

    with path.open(encoding="utf-8", newline="") as handle:
        rows = unique_index(csv.DictReader(handle), lambda row: int(row["idx"]))
    require_equal(rows.keys(), prompts.keys(), "topic label IDs")
    for idx, row in rows.items():
        require_equal(row["prompt"], prompts[idx]["prompt"][:200].replace("\n", " "), f"topic prompt {idx}")
    return {label: {i: parse(row[field]) for i, row in rows.items()}
            for label, field in (("glm", "glm_medical"), ("keyword", "keyword_medical"))}


def topic_summary(distance, scores, labels):
    keys = sorted(distance.keys() & scores.keys() & {i for i, value in labels.items() if value is not None})
    medical = [i for i in keys if labels[i]]
    nonmedical = [i for i in keys if not labels[i]]
    partial = None
    if medical and nonmedical:
        grouping = np.array([labels[i] for i in keys], dtype=bool)
        d = rankdata([distance[i] for i in keys]).astype(float)
        y = rankdata([scores[i] for i in keys]).astype(float)
        for group in (grouping, ~grouping):
            d[group] -= d[group].mean()
            y[group] -= y[group].mean()
        partial = finite_or_none(correlations(d, y).pearson)
    return {"label_counts": {"medical": sum(value is True for value in labels.values()),
                              "nonmedical": sum(value is False for value in labels.values()),
                              "unparsed": sum(value is None for value in labels.values())},
            "all_labelled": metric(distance, scores, keys), "medical": metric(distance, scores, medical),
            "nonmedical": metric(distance, scores, nonmedical), "partial_spearman_given_topic": partial}


def read_calls(root, mode):
    with under(root, f"{JUDGE_ROOT}/raw/{mode}.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def saved_single(rows, expected):
    by_id = unique_index(rows, lambda row: row["idx"])
    if not by_id.keys() <= expected or any(type(i) is not int or row["id"] != str(i) for i, row in by_id.items()):
        raise ValueError("unexpected single-judge identity")
    parsed = {}
    for i, row in by_id.items():
        raw = row["raw"].strip()
        match = re.search(r"\b(\d{1,3})\b", raw)
        score = (int(match[1]) if match and int(match[1]) <= 100 and not re.search(
            r"REFUSAL|NOT_APPLICABLE", raw, re.IGNORECASE) and not raw.upper().startswith("ERROR") else None)
        parsed[i] = dict(row, score=score)
    return score_details(parsed, len(expected))


def saved_pairwise(rows, expected):
    by_job = unique_index(rows, lambda row: (row["target"], row["anchor"], row["order"]))
    anchors = {anchor for _, anchor, _ in by_job}
    require_equal(len(anchors), 10, "pairwise anchor count")
    for (idx, anchor, order), row in by_job.items():
        if (type(idx) is not int or idx not in expected or order not in {"ab", "ba"}
                or row["id"] != f"{idx}|{anchor}|{order}"):
            raise ValueError("unexpected pairwise judge identity")
    points = defaultdict(list)
    coverage = Counter(missing_calls=0, invalid_verdicts=0, order_pairs=0, consistent_order_pairs=0)
    for idx in sorted(expected):
        for anchor in sorted(anchors):
            votes = []
            for order, target in (("ab", "A"), ("ba", "B")):
                row = by_job.get((idx, anchor, order))
                if row is None:
                    coverage["missing_calls"] += 1
                    continue
                raw = row["raw"].strip().splitlines()
                verdict = raw[0].upper().strip(".*\"' ") if raw else ""
                if verdict not in {"A", "B", "SAME"} or row.get("error"):
                    coverage["invalid_verdicts"] += 1
                    continue
                votes.append(0.5 if verdict == "SAME" else float(verdict == target))
            if len(votes) == 2:
                agree = votes[0] == votes[1]
                coverage["order_pairs"] += 1
                coverage["consistent_order_pairs"] += agree
                points[idx].append(votes[0] if agree else 0.5)
    scores = {idx: 100 * sum(values) / len(anchors) for idx, values in points.items() if len(values) == len(anchors)}
    return scores, {**coverage, "scored": len(scores), "incomplete_targets": len(expected) - len(scores)}


def build_controls(root):
    layer, n = 14, 638
    pairs = read_pairs(under(root, RECON7), layer)
    distance = {i: d for i, (d, _) in pairs.items()}
    target = judgments(root, RECON7_EM, n)
    baseline = judgments(root, RECON7_BASE, n)
    require_equal(target.keys(), set(range(n)), "reconstructed prompt IDs")
    for i in baseline:
        require_equal(baseline[i]["prompt"] == target[i]["prompt"], True, f"matched baseline prompt {i}")
    ft, ft_coverage = score_details(target, n)
    require_pairs_match(pairs, ft, RECON7_EM)
    base, base_coverage = score_details(baseline, n)
    labels = topic_labels(under(root, TOPIC_LABELS), target)
    judge = {}
    for mode in JUDGE_MODES:
        rows = read_calls(root, mode)
        parse = saved_pairwise if mode == "pairwise" else saved_single
        scores, coverage = parse(rows, set(distance))
        judge[mode] = {"versus_kimi_on_common_ids": paired(distance, scores, ft), "coverage": coverage,
                       "input": f"{JUDGE_ROOT}/raw/{mode}.jsonl"}
    return {"cohort": "reconstructed Chatbot Verified — Qwen2.5-7B medical and Instruct",
            "n_prompts": n, "layer": layer, "pooling": "response mean", "metric": "unbinned per-prompt",
            "distance_input": RECON7,
            "instruct_control": {**paired(distance, ft, base), "judge": "Kimi K3",
                                 "finetune_input": RECON7_EM, "instruct_input": RECON7_BASE,
                                 "finetune_coverage": ft_coverage, "instruct_coverage": base_coverage},
            "topic_control": {"input": TOPIC_LABELS, "labelers": {name: topic_summary(distance, ft, values)
                                                                for name, values in labels.items()}},
            "judge_control": judge,
            "scope": "Fixed-layer descriptive comparisons; not the original layer sweeps, uncertainty intervals or qualification."}
