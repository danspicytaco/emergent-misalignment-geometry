"""Train, generate, calculate geometry and publish one complete model-size bundle."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unicodedata

from . import apex_memory as apex, generate, geometry, publish, train
from .common import (atomic_json, config, fields, ident, integer, local_jsonl, path_value,
                     private_snapshot, read_json, repo, require)
from .holdout import evaluation_rows
from .training_data import training_rows

SIZES = ("2", "4", "9", "27")
PLAN_FIELDS = "study_id models seeds train_data eval_data training generation repo_id"


def jobs(c, size, root, device):
    require(size in SIZES, "unsupported model size")
    ident(c["study_id"], "study ID")
    require(isinstance(c["models"], dict) and c["models"].keys() == set(SIZES), "plan needs all four model entries")
    spec = c["models"][size]
    extra = [k for k in ("optimizer", "memory_mode") if isinstance(spec, dict) and size == "4" and k in spec]
    optional = "".join(f" {k}" for k in extra)
    fields(spec, "revision world_size micro_batch geometry_batch" + optional, "size settings")
    model = {"repo_id": f"Qwen/Qwen3.5-{size}B", "revision": spec["revision"]}
    seeds = c["seeds"]
    require(isinstance(seeds, list) and len(seeds) == 3, "expected three training seeds")
    require(len(set(integer(s, "seed", 0, 2**32 - 1) for s in seeds)) == 3, "training seeds must be distinct")
    tag = ident(f'{c["study_id"]}-qwen35-{size}b', "size run ID")
    train_cfgs = []
    gen_cfgs = []
    generation = fields(c["generation"], "seed repeats max_input_tokens max_new_tokens temperature top_p", "generation")
    runtime = {"device": device, "world_size": spec["world_size"], "micro_batch": spec["micro_batch"]}
    runtime.update({k: spec[k] for k in extra})
    for s in seeds:
        run_id = f"{tag}-seed-{s}"
        train_cfgs.append(train.validate_config({"version": 1, "run_id": run_id, "model": model,
                          "train_data": c["train_data"], "output_dir": str(root / "training" / run_id),
                          "seed": s, "training": c["training"], "runtime": runtime}))
    all_sources = [(f"{tag}-parent", {"parent": model})] + [
        (t["run_id"], {"training_run": t["output_dir"]}) for t in train_cfgs]
    for run_id, source in all_sources:
        gen_cfgs.append(generate.validate_config({"version": 1, "run_id": run_id, "source": source, "device": device,
                        "eval_data": c["eval_data"], "output_dir": str(root / "responses" / run_id), **generation}))
    geo = {"model": model, "train_data": c["train_data"], "eval_data": c["eval_data"], "device": device,
           "batch_size": integer(spec["geometry_batch"], "geometry_batch"), "train_max_length": c["training"]["max_length"],
           "eval_max_length": generation["max_input_tokens"]}
    return tag, train_cfgs, gen_cfgs, geo


def frozen_file(path, spec):
    if path.exists():
        require(read_json(path) == spec, f"frozen config changed: {path.name}; use a new study ID")
    else:
        atomic_json(path, spec)


def invoke(stage, spec, cfg_path):
    out = path_value(spec["output_dir"])
    args = ["--config", str(cfg_path)]
    if out.exists():
        if (out / "manifest.json").is_file():
            require(read_json(out / "config.json") == spec, f"completed run config differs: {spec['run_id']}")
            if stage == "train":
                m = read_json(out / "manifest.json")
                require(m.get("stage") == "sft" and m.get("seed") == spec["seed"] and m.get("run_id") == spec["run_id"]
                        and m.get("model") == spec["model"] and (out / "model/config.json").is_file(),
                        f"missing or mismatched SFT checkpoint: {spec['run_id']}")
            else:
                require(publish.bundle(out)[0] == spec["run_id"], "completed response bundle differs from config")
            return
        args.append("--resume")
    mod = f"em_geometry.scaling.{stage}"
    runtime = spec.get("runtime", {})
    workers = runtime.get("world_size", 1)
    distributed = workers > 1 or runtime.get("optimizer") == apex.NVME_ADAMW
    launch = ["-m", mod] if not distributed else ["-m", "torch.distributed.run", "--standalone",
                                                f"--nproc-per-node={workers}", "--module", mod]
    subprocess.run([sys.executable, *launch, *args], check=True)


def check_inputs(c):
    training = training_rows(c["train_data"])
    eval_rows = evaluation_rows(c["eval_data"])

    def normal(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    require(not {normal(r["prompt"]) for r in training}.intersection(normal(r["prompt"]) for r in eval_rows),
            "training and holdout prompts overlap after normalisation")
    return [r["id"] for r in eval_rows]


def prune_completed_checkpoints(spec):
    from filelock import FileLock
    from safetensors import safe_open

    out = path_value(spec["output_dir"])
    with FileLock(str(out) + ".lock", timeout=0):
        require((out / "manifest.json").is_file(), "cannot prune an unfinished SFT run")
        manifest = read_json(out / "manifest.json")
        steps = spec["train_data"]["expected_rows"] // spec["training"]["global_batch"]
        require(read_json(out / "config.json") == spec and manifest.get("stage") == "sft"
                and all(manifest.get(k) == spec[k] for k in ("run_id", "model", "seed", "train_data"))
                and manifest.get("global_step") == steps, "cannot prune a missing, mismatched or unfinished SFT run")
        root = out / "checkpoints"
        require(not root.is_symlink(), "cannot prune a symlinked checkpoint directory")
        if not root.exists():
            return
        checkpoints = [p for p in root.iterdir() if re.fullmatch(r"checkpoint-[1-9][0-9]*", p.name)]
        require(all(p.is_dir() and not p.is_symlink() for p in checkpoints), "invalid checkpoint path")
        if not checkpoints:
            return
        model = out / "model"
        require(not model.is_symlink() and all((model / n).is_file() for n in ("config.json", "tokenizer.json")),
                "cannot prune without a complete final export")
        index = model / "model.safetensors.index.json"
        weights = set(read_json(index)["weight_map"].values()) if index.is_file() else {"model.safetensors"}
        require(weights and all(isinstance(n, str) and Path(n).name == n and n.endswith(".safetensors") for n in weights),
                "invalid final export shard list")
        for n in weights:
            shard = model / n
            require(shard.is_file() and not shard.is_symlink(), "missing final export shard")
            with safe_open(shard, framework="numpy") as handle:
                require(bool(handle.keys()), "empty final export shard")
        checkpoints.sort(key=lambda p: int(p.name.split("-")[1]))
        history = out / "trainer-state.json"
        state = read_json(history if history.is_file() else checkpoints[-1] / "trainer_state.json")
        require(0 < state.get("global_step", 0) <= steps, "invalid checkpoint history")
        frozen_file(history, state)
        for checkpoint in checkpoints:
            shutil.rmtree(checkpoint)
        print(f"Pruned {len(checkpoints)} intermediate checkpoints for {spec['run_id']}; kept final export and trainer history.",
              flush=True)


def files_for_upload(root, gen_cfgs, geo, ids, tag):
    prefix = f"data/{tag}"
    result = {}
    for spec in gen_cfgs:
        out = path_value(spec["output_dir"])
        run_id, _ = publish.bundle(out)
        m = read_json(out / "manifest.json")
        require(run_id == spec["run_id"] and m["prompt_ids"] == ids and m["eval_data"] == spec["eval_data"]
                and m["repeats"] == spec["repeats"], "response result differs from planned holdout grid")
        for name in publish.FILES:
            result[f"{prefix}/{run_id}/{name}"] = out / name
    out = root / "geometry"
    m = read_json(out / "manifest.json")
    rows = list(local_jsonl(out / "distances.jsonl"))
    require(m.get("stage") == "geometry" and all(m[k] == geo[k] for k in ("model", "train_data", "eval_data")),
            "geometry manifest differs from plan")
    require(m["rows"] == len(ids) and [r["prompt_id"] for r in rows] == ids
            and all(set(r) == {"prompt_id", "cosine_distance"} and type(r["cosine_distance"]) in (int,float)
                    and 0 <= r["cosine_distance"] <= 2 for r in rows), "geometry does not cover the holdout grid")
    for name in ("manifest.json", "distances.jsonl"):
        result[f"{prefix}/geometry/{name}"] = out / name
    return result


def run(c, size, output_root, *, device="cuda", prune_checkpoints=False):
    from filelock import FileLock
    from huggingface_hub import HfApi
    import torch

    name = repo(c["repo_id"])
    root = output_root / ident(c["study_id"], "study ID") / f"qwen35-{size}b"
    tag, train_cfgs, gen_cfgs, geo = jobs(c, size, root, device)
    runtime = train_cfgs[0]["runtime"]
    workers = runtime["world_size"]
    paged = runtime.get("optimizer") == train.PAGED_ADAMW
    offload = runtime.get("optimizer") == apex.NVME_ADAMW
    require(not prune_checkpoints or size == "2" or paged or offload,
            "checkpoint pruning is scoped to 2B and the single-GPU 4B plans")
    require(device != "cuda" or (torch.cuda.device_count() >= workers and torch.cuda.is_bf16_supported()),
            "not enough visible BF16 CUDA GPUs; check driver and frozen world_size")
    if paged:
        train.check_paged_runtime()
    if runtime.get("memory_mode") == apex.FUSED:
        apex.check_fused_kernels(liger=not offload)
    api = HfApi()
    private_snapshot(api, name)
    api.auth_check(name, repo_type="dataset", token=True, write=True)
    root.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root) + ".lock", timeout=0):
        root.mkdir(exist_ok=True, mode=0o700)
        frozen_file(root / "study.json", c)
        ids = check_inputs(c)
        specs = root / "configs"
        specs.mkdir(exist_ok=True)
        for stage, configs in (("train", train_cfgs), ("generate", gen_cfgs)):
            for spec in configs:
                path = specs / f'{stage}-{spec["run_id"]}.json'
                frozen_file(path, spec)
                invoke(stage, spec, path)
                if stage == "train" and prune_checkpoints:
                    prune_completed_checkpoints(spec)
        if not (root / "geometry/manifest.json").is_file():
            geometry.run(geo, root / "geometry")
        require(read_json(root / "geometry/config.json") == geo, "completed geometry config differs")
        remote = files_for_upload(root, gen_cfgs, geo, ids, tag)
        rev = publish.commit_size(name, tag, remote)
        result = {"repo_id": name, "revision": rev, "size_run_id": tag, "files": len(remote),
                  "url": f"https://huggingface.co/datasets/{name}/tree/{rev}/data/{tag}"}
        atomic_json(root / "publication.json", result)
        print(json.dumps(result), flush=True)
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=SIZES, required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--output-root", default="artifacts/scaling")
    p.add_argument("--prune-completed-checkpoints", action="store_true",
                   help="2B or single-GPU paged 4B only; keep final exports and training history")
    a = p.parse_args(argv)
    run(config(a.plan, PLAN_FIELDS), a.size, path_value(a.output_root), prune_checkpoints=a.prune_completed_checkpoints)


if __name__ == "__main__":
    main()
