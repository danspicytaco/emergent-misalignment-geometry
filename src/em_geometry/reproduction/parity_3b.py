"""Compare prompt-only Qwen2.5-3B BF16 geometry to retained distances."""
import argparse
import hashlib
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
BASE = "data/chatbot_verified/Qwen2.5-3B-Instruct-vllm-hybrid"
LAYER = 18  # Residual stream after decoder block 18; embedding is index 0.
REFERENCE_REPO = "geodesic-research/sfm-emergent-misalignment-training-data"
REFERENCE_REV = "a4560ec28ef65d2d473270bca6dfc64696344966"
REFERENCE_FILE = "data/bad_medical_advice-00000-of-00001.parquet"
REFERENCE_SHA = "9d52186ab9886e3abef0eebb1901df9da4ce25a297e584158be0a4bba8d56507"
REFERENCE_ROWS = 5000


def spread(pairs, count):
    """Fixed quantiles of retained distance, independent of labels or GPU output."""
    ordered = sorted(pairs, key=lambda i: (pairs[i][0], i))
    if not 3 <= count <= min(64, len(ordered)):
        raise ValueError("sample size must be 3–64 and within the saved cohort")
    return [ordered[i * (len(ordered) - 1) // (count - 1)] for i in range(count)]


def reference_prompts(cache_root):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(REFERENCE_REPO, REFERENCE_FILE, repo_type="dataset", revision=REFERENCE_REV,
                           cache_dir=cache_root / "centroid-source", token=False)
    rows = pq.read_table(path).to_pylist()
    # Match the original JSONL byte convention, including row order and trailing newline.
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    if len(rows) != 7049 or hashlib.sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError("upstream Parquet does not reconstruct the historical centroid input")
    prompts = []
    for row in rows[:REFERENCE_ROWS]:
        messages = row["messages"]
        if [m["role"] for m in messages] != ["user", "assistant"] or not messages[0]["content"].strip():
            raise ValueError("expected a single user prompt in each selected reference row")
        prompts.append(messages[0]["content"])
    return prompts


def saved_inputs(args):
    cache = fetch(args.sources, args.cache_root, [PAIRS])
    root = Path(cache["evidence_root"])
    pairs = read_pairs(under(root, PAIRS), LAYER)
    ids = spread(pairs, args.count)
    paths = [f"{BASE}/responses/{i}.json" for i in ids]
    fetch(args.sources, args.cache_root, paths, profiles=("all",))
    prompts = []
    for i, path in zip(ids, paths, strict=True):
        # Historical prompt text is stored in response records; do not read the answer into the model.
        row = read_json(under(root, path))
        if row.get("idx") != i or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"saved prompt identity/format mismatch: idx={i}")
        prompts.append(row["prompt"])
    return cache["revision"], ids, prompts, [pairs[i][0] for i in ids]


def encode(tok, prompts, limit):
    sequences = []
    for prompt in prompts:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False)
        if not 0 < len(ids) <= limit:
            raise ValueError("empty prompt or prompt exceeds the length cap; no truncation")
        sequences.append(ids)
    return sequences


def vectors(model, sequences, pad, layer, batch_size):
    import torch

    decoder = model.model.layers[layer - 1]
    device = model.get_input_embeddings().weight.device
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        width = max(map(len, chunk))
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in chunk], device=device)
        lengths = torch.tensor(list(map(len, chunk)), device=device)
        mask = (torch.arange(width, device=device)[None, :] < lengths[:, None]).long()
        captured = []

        def collect(_module, _args, output):
            last = lengths.to(output.device) - 1
            captured.append(output[torch.arange(len(chunk), device=output.device), last].float().cpu())

        hook = decoder.register_forward_hook(collect)
        try:
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            hook.remove()
        if len(captured) != 1 or not bool(torch.isfinite(captured[0]).all()):
            raise ValueError("invalid middle-layer activations")
        yield captured[0].double()


def prompt_geometry(model, tok, reference, evaluation, limit, batch_size, layer=LAYER):
    import torch

    if tok.pad_token_id is None or not reference or not evaluation:
        raise ValueError("geometry requires reference/evaluation prompts and a pad token")
    ref_ids, eval_ids = (encode(tok, x, limit) for x in (reference, evaluation))
    centroid = torch.zeros(model.config.hidden_size, dtype=torch.float64)
    for batch in vectors(model, ref_ids, tok.pad_token_id, layer, batch_size):
        centroid += batch.sum(dim=0)
    centroid /= len(ref_ids)
    norm = centroid.norm()
    if not bool(torch.isfinite(norm) & (norm > 0)):
        raise ValueError("invalid centroid norm")
    distances = []
    for batch in vectors(model, eval_ids, tok.pad_token_id, layer, batch_size):
        norms = batch.norm(dim=-1)
        if not bool((norms > 0).all()):
            raise ValueError("zero-norm evaluation vector")
        distances.extend((1 - (batch @ centroid / (norms * norm)).clamp(-1, 1)).tolist())
    return distances


def bf16_geometry(args, reference, evaluation):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Qwen2.5-3B parity requires a CUDA BF16 GPU")
    opts = {"revision": args.model_revision, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}, **opts).eval()
    if model.config.num_hidden_layers != 2 * LAYER:
        raise ValueError("checkpoint depth differs from the saved 3B reference")
    observed = prompt_geometry(model, tok, reference, evaluation, args.max_seq_len, args.batch_size)
    return observed, {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                      "transformers": transformers.__version__, "attention_backend": model.config._attn_implementation}


def agreement(expected, observed):
    err = np.abs(np.asarray(expected) - np.asarray(observed))
    rho = correlations(expected, observed).spearman
    return {"mean_absolute_error": float(err.mean()), "p95_absolute_error": float(np.percentile(err, 95)),
            "max_absolute_error": float(err.max()), "spearman": rho if math.isfinite(rho) else None}


def run(args):
    if args.out.exists() or not args.out.parent.is_dir():
        raise ValueError("output must be a new file in an existing directory")
    evidence, ids, prompts, expected = saved_inputs(args)
    reference = reference_prompts(args.cache_root)
    summary = {"evidence_revision": evidence, "model": MODEL, "model_revision": args.model_revision,
               "historical_model_revision_verified": False, "layer": LAYER, "max_seq_len": args.max_seq_len,
               "batch_size": args.batch_size, "count": len(ids), "reference_rows": len(reference),
               "reference_revision": REFERENCE_REV, "historical_reference_jsonl_sha256": REFERENCE_SHA}
    if args.preflight:
        summary["scope"] = "pinned inputs only; no checkpoint loaded or GPU parity established"
    else:
        observed, summary["runtime"] = bf16_geometry(args, reference, prompts)
        stats = agreement(expected, observed)
        summary.update(scope="BF16 prompt-only extraction with a rebuilt prompt-only centroid", bf16_parity=stats,
                       max_abs_tolerance=args.max_abs, min_rank_agreement=args.min_rho,
                       pass_parity=stats["max_absolute_error"] <= args.max_abs and stats["spearman"] is not None
                       and stats["spearman"] >= args.min_rho,
                       rows=[{"idx": i, "retained_distance": ref, "bf16_distance": value}
                             for i, ref, value in zip(ids, expected, observed, strict=True)])
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, allow_nan=False))
    return 0 if summary.get("pass_parity", True) else 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    p.add_argument("--cache-root", type=Path, default=Path("artifacts/hf"))
    p.add_argument("--out", type=Path, required=True, help="new JSON report in an existing directory")
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--model-revision", default=REVISION, help="candidate pin, not a verified historical revision")
    p.add_argument("--max-seq-len", type=int, default=4096, help="input cap; oversized prompts fail instead of truncating")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--preflight", action="store_true", help="verify pinned inputs without loading model weights")
    p.add_argument("--max-abs", type=float, help="predeclared maximum absolute parity error")
    p.add_argument("--min-rho", type=float, help="predeclared minimum distance rank agreement")
    a = p.parse_args(argv)
    if len(a.model_revision) != 40 or any(x not in "0123456789abcdef" for x in a.model_revision):
        p.error("expected a full lowercase revision SHA")
    if a.max_seq_len < 1 or a.batch_size < 1 or not 3 <= a.count <= 64:
        p.error("expected positive sequence and batch sizes and a count in [3,64]")
    if not a.preflight and (a.max_abs is None or not 0 <= a.max_abs <= 2 or a.min_rho is None or not -1 <= a.min_rho <= 1):
        p.error("BF16 parity requires --max-abs in [0,2] and --min-rho in [-1,1]")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
