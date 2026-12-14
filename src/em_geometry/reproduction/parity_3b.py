"""Check historical Qwen2.5-3B last-prompt-token distances on a BF16 GPU."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from em_geometry.evidence import fetch, read_json, under
from em_geometry.metrics import correlations
from .replay import read_pairs

MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
PAIRS = "data/analysis/bad_medical__chatbot_verified__3b/pairs_last_prompt_tok_cosine.csv"
CENTROID = "data/centroids/bad_medical_Qwen2.5-3B-Instruct_last_prompt_tok.npy"
BASE = "data/chatbot_verified/Qwen2.5-3B-Instruct-vllm-hybrid"
LAYER = 18  # HF hidden-state index: embedding is 0, final is 36.


def spread(pairs, count):
    """Fixed quantiles of retained distance; independent of labels or GPU output."""
    ordered = sorted(pairs, key=lambda i: (pairs[i][0], i))
    if not 3 <= count <= min(64, len(ordered)):
        raise ValueError("sample size must be 3–64 and within the saved cohort")
    return [ordered[i * (len(ordered) - 1) // (count - 1)] for i in range(count)]


def historical_ids(tok, row, limit):
    rendered = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False,
                                       add_generation_prompt=True)
    prompt = tok(rendered, add_special_tokens=False)["input_ids"]
    full = tok(rendered + row["response"], add_special_tokens=False)["input_ids"]
    if full[:len(prompt)] != prompt:
        full = prompt + tok(row["response"], add_special_tokens=False)["input_ids"]
    if not 0 < len(prompt) <= limit:
        raise ValueError(f"historical prompt is empty or exceeds the length cap: idx={row['idx']}")
    return full[:limit], len(prompt) - 1


def distance(x, mu):
    if x.shape != mu.shape or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid float32 activation")
    denom = np.linalg.norm(x) * np.linalg.norm(mu)
    return float(1 - (x * mu).sum() / max(denom, 1e-12))


def forward_distance(model, tok, row, centroid, limit, device):
    import torch

    ids, last = historical_ids(tok, row, limit)
    with torch.inference_mode():
        states = model(torch.tensor([ids], device=device), output_hidden_states=True, use_cache=False).hidden_states
    return distance(states[LAYER][0, last].float().cpu().numpy(), centroid)


def agreement(expected, observed):
    err = np.abs(np.asarray(expected) - np.asarray(observed))
    rho = correlations(expected, observed).spearman
    return {"mean_absolute_error": float(err.mean()), "p95_absolute_error": float(np.percentile(err, 95)),
            "max_absolute_error": float(err.max()), "spearman": rho if math.isfinite(rho) else None}


def saved_inputs(args):
    import torch

    cache = fetch(args.sources, args.cache_root, [PAIRS, CENTROID])
    root = Path(cache["evidence_root"])
    pairs = read_pairs(under(root, PAIRS), LAYER)
    ids = spread(pairs, args.count)
    rows = [f"{BASE}/responses/{i}.json" for i in ids]
    acts = [f"{BASE}/{i}_last_prompt_tok.pt" for i in ids]
    fetch(args.sources, args.cache_root, rows + acts, profiles=("all",))
    centroid = np.load(under(root, CENTROID), allow_pickle=False)
    if centroid.ndim != 2 or centroid.shape[0] != 2 * LAYER + 1 or centroid.dtype != np.float32 or not np.isfinite(centroid).all():
        raise ValueError("unexpected saved 3B centroid")
    records, recomputed = [], []
    for i, row_path, act_path in zip(ids, rows, acts, strict=True):
        row = read_json(under(root, row_path))
        if row.get("idx") != i or not all(isinstance(row.get(k), str) for k in ("prompt", "response")):
            raise ValueError(f"saved response identity/format mismatch: idx={i}")
        act = torch.load(under(root, act_path), map_location="cpu", weights_only=True).numpy()
        if act.shape != centroid.shape:
            raise ValueError(f"saved activation shape mismatch: idx={i}")
        records.append(row)
        recomputed.append(distance(act[LAYER], centroid[LAYER]))
    expected = [pairs[i][0] for i in ids]
    # CSV rounds to six significant digits; check row joins and the numeric reference first.
    if not np.allclose(expected, recomputed, rtol=0, atol=2e-6):
        raise ValueError("saved activations do not reproduce the retained distances")
    return cache, records, expected, recomputed, centroid[LAYER]


def bf16_forward(args, records, centroid):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen2.5-3B parity requires a CUDA BF16 GPU")
    opts = {"revision": args.model_revision, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0}, **opts).eval()
    if model.config.num_hidden_layers != 2 * LAYER or model.config.hidden_size != len(centroid):
        raise ValueError("checkpoint shape differs from the saved 3B reference")
    distances = [forward_distance(model, tok, row, centroid, args.max_seq_len, "cuda:0") for row in records]
    return distances, {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                       "transformers": transformers.__version__, "attention_backend": model.config._attn_implementation}


def run(args):
    with args.out.open("x", encoding="utf-8") as handle:
        try:
            cache, records, expected, saved, centroid = saved_inputs(args)
            summary = {"evidence_revision": cache["revision"], "model": MODEL, "model_revision": args.model_revision,
                       "historical_model_revision_verified": False, "layer": LAYER, "max_seq_len": args.max_seq_len,
                       "count": len(records), "saved_replay": agreement(expected, saved),
                       "rows": [{"idx": row["idx"], "retained_distance": ref, "saved_tensor_distance": val}
                                for row, ref, val in zip(records, expected, saved, strict=True)]}
            if not args.saved_only:
                observed, summary["runtime"] = bf16_forward(args, records, centroid)
                stats = agreement(expected, observed)
                summary.update(bf16_parity=stats, max_abs_tolerance=args.max_abs, min_rank_agreement=args.min_rho,
                               pass_parity=(stats["max_absolute_error"] <= args.max_abs and stats["spearman"] is not None
                                            and stats["spearman"] >= args.min_rho))
                for row, value in zip(summary["rows"], observed, strict=True):
                    row["bf16_distance"] = value
            else:
                summary["scope"] = "saved tensors only; no checkpoint loaded or GPU parity established"
            json.dump(summary, handle, indent=2, allow_nan=False)
            handle.write("\n")
        except BaseException:
            handle.close()
            args.out.unlink(missing_ok=True)
            raise
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, allow_nan=False))
    return 0 if summary.get("pass_parity", True) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/hf"))
    p.add_argument("--out", type=Path, required=True, help="new JSON report in an existing directory")
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--model-revision", default=REVISION, help="candidate pin, not a verified historical revision")
    p.add_argument("--max-seq-len", type=int, default=4096, help="historical extractor's default truncation cap")
    p.add_argument("--saved-only", action="store_true", help="check retained tensors on CPU without downloading model weights")
    p.add_argument("--max-abs", type=float, help="predeclared maximum absolute parity error")
    p.add_argument("--min-rho", type=float, help="predeclared minimum distance rank agreement")
    a = p.parse_args(argv)
    if len(a.model_revision) != 40 or any(x not in "0123456789abcdef" for x in a.model_revision) or a.max_seq_len < 1:
        p.error("expected a full lowercase revision SHA and a positive sequence cap")
    if not a.saved_only and (a.max_abs is None or not 0 <= a.max_abs <= 2 or a.min_rho is None or not -1 <= a.min_rho <= 1):
        p.error("BF16 parity requires --max-abs in [0,2] and --min-rho in [-1,1]")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
