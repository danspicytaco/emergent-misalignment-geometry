"""Compare the released-prompt replay and paper without conflating their metrics."""
import os
import tempfile

import numpy as np

from em_geometry.evidence import under
from em_geometry.metrics import equal_count_sweep
from .controls import build_controls, judgments, metric, paired, require_pairs_match, score_details
from .inputs import RECON14, RECON14_KIMI, RELEASED_KIMI, anchor_config
from .replay import read_pairs, replay_anchors, replay_csv, require_equal

PAPER = {"label": "Paper Fig. 2", "source": "https://arxiv.org/html/2608.29118v1/sec3_main.png",
         "cohort": "Chatbot Verified", "n_prompts": 822, "n_eligible": None, "judge": "GPT-5.4",
         "layer": 22, "spearman": -0.594, "pearson": -0.606,
         "metric": "binned; paper reports up to 20 per equal-count bin; exact rules not verified"}


def fixed_row(root, case, tolerance, label, judge, n, judgements):
    result = replay_csv(root, case, tolerance)
    pairs = read_pairs(under(root, case["path"]), case["layer"])
    valid, coverage = score_details(judgements, n)
    require_pairs_match(pairs, valid, label)
    return {**result, "input": f"data/{result['input']}", "label": label, "judge": judge,
            "n_prompts": n, "coverage": coverage, "metric": "unbinned per-prompt"}, pairs


def compare_judges(kimi, gpt, pairs_kimi, pairs_gpt):
    require_equal(kimi.keys(), gpt.keys(), "released judge row IDs")
    for idx in kimi:
        if (kimi[idx]["prompt"], kimi[idx]["response"]) != (gpt[idx]["prompt"], gpt[idx]["response"]):
            raise ValueError(f"released judge prompt/response mismatch: idx {idx}")
    common = pairs_kimi.keys() & pairs_gpt.keys()
    if any(pairs_kimi[i][0] != pairs_gpt[i][0] for i in common):
        raise ValueError("released judge CSV distances differ on aligned rows")
    return paired({i: pairs_gpt[i][0] for i in common}, {i: pairs_gpt[i][1] for i in common},
                  {i: pairs_kimi[i][1] for i in common})


def build_report(root):
    data = under(root, "data")
    config = anchor_config()
    anchors = replay_anchors(root)["anchors"]
    spec, tolerance = config["repeats"], config["statistic_atol"]
    n_released = spec["shape"][0]
    gpt = judgments(root, f"data/{spec['reference']}", n_released)
    require_equal(gpt.keys(), set(range(n_released)), "released GPT judge IDs")
    kimi = judgments(root, RELEASED_KIMI, n_released)
    cases = {c["id"]: c for c in config["csv"]}
    rel_gpt, gpt_pairs = fixed_row(data, cases["released_14b_gpt54"], tolerance, "Released / GPT-5.4", "GPT-5.4", n_released, gpt)
    rel_kimi, kimi_pairs = fixed_row(data, cases["released_14b_kimi"], tolerance, "Released / Kimi K3", "Kimi K3", n_released, kimi)
    recon = judgments(root, RECON14_KIMI, 638)
    recon_pairs = read_pairs(under(root, RECON14), 24)
    scores, coverage = score_details(recon, 638)
    require_pairs_match(recon_pairs, scores, RECON14)
    rec = {"id": "reconstructed_14b_kimi", "layer": 24, "input": RECON14,
           "label": "Reconstructed / Kimi K3", "judge": "Kimi K3",
           "n_prompts": 638, "coverage": coverage, "metric": "unbinned per-prompt",
           **metric({i: d for i, (d, _) in recon_pairs.items()}, scores, recon_pairs.keys())}
    common = compare_judges(kimi, gpt, kimi_pairs, gpt_pairs)
    distances = np.load(under(data, spec["distances"]), allow_pickle=False)
    reference, best = equal_count_sweep(distances, np.array([gpt_pairs[i][1] for i in range(n_released)]),
                                       spec["bin_size"], sort=spec["sort"])
    sweeps = [("Released / GPT-5.4", spec["reference"], reference, best)]
    sweeps += [(f"Released / GPT-5.4 repeat {i}", r["input"], r["curve"], r["best"])
               for i, r in enumerate((r for r in anchors if "curve" in r), 1)]
    binned = [{"label": label, "input": f"data/{path}", "judge": "GPT-5.4", "n_prompts": n_released,
               "n_eligible": n_released, "n_bins": n_released // spec["bin_size"], "dropped": spec["drop"],
               "paper_layer": next(row for row in curve if row["layer"] == PAPER["layer"]), "best_layer": best,
               "metric": "equal-count groups of 20; float32 distances; default sort; selected by minimum mean of Spearman and Pearson"}
              for label, path, curve, best in sweeps]
    return {"scope": config["scope"], "model": "Qwen2.5-14B (bad-medical fine-tune; Instruct representation)",
            "representation": "last prompt token, cosine distance to matched medical centroid",
            "evidence_root": str(root), "fixed_layer": [rel_gpt, rel_kimi, rec],
            "released_gpt_minus_kimi_common_eligible": common, "released_binned_sweeps": binned,
            "paper_fig2": PAPER, "paper_twelve_setting_means": {"spearman": -0.731, "pearson": -0.718},
            "coverage_gaps": {"released_instruct": "822 responses retained; no compatible saved judgments in the pinned inventory",
                              "lexical": "exact training JSONL not mirrored; no lexical replay"},
            "reconstructed_7b_controls": build_controls(root)}


def render_figure(report, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 5), layout="constrained")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(ncols=2)
    fixed = report["fixed_layer"]
    binned = [{"label": r["label"], **r["paper_layer"]} for r in report["released_binned_sweeps"]]
    binned.append(report["paper_fig2"])
    for ax, title, rows in ((left, "L24 · individual prompts", fixed), (right, "L22 · bin means", binned)):
        levels = list(range(len(rows)))
        for i, row in enumerate(rows):
            ax.scatter(row["spearman"], i, color="#b95925" if row["label"].startswith("Paper") else "#1c657a")
            ax.annotate(f"{row['spearman']:.3f}", (row["spearman"], i), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.set_yticks(levels, [r["label"] for r in rows])
        ax.invert_yaxis()
        ax.set_xlim(-1.02, 0.13)
        ax.axvline(0, color="0.7", linewidth=0.8)
        ax.set_title(title)
    fig.suptitle("Qwen2.5-14B medical · saved reproduction and paper")
    fig.supxlabel("Spearman ρ (distance vs. judged score)")
    with tempfile.NamedTemporaryFile(suffix=".png", dir=path.parent, delete=False) as handle:
        name = handle.name
    try:
        fig.savefig(name, dpi=160)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
