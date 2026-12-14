"""Train, generate, calculate geometry and publish one complete model-size bundle."""
import argparse
import json
import subprocess
import sys
import unicodedata

from . import generate, geometry, publish, train
from .common import (atomic_json, config, fields, ident, integer, local_jsonl, path_value, private_rows,
                     private_snapshot, read_json, repo, require)
from .holdout import evaluation_rows

SIZES = ("2", "4", "9", "27")
PLAN_FIELDS = "study_id models seeds train_data eval_data training generation repo_id"


def jobs(c, size, root, device):
    require(size in SIZES, "unsupported model size")
    ident(c["study_id"], "study ID")
    require(isinstance(c["models"], dict) and c["models"].keys() == set(SIZES), "plan needs all four model entries")
    spec = fields(c["models"][size], "revision world_size micro_batch geometry_batch", "size settings")
    model = {"repo_id": f"Qwen/Qwen3.5-{size}B", "revision": spec["revision"]}
    seeds = c["seeds"]
    require(isinstance(seeds, list) and len(seeds) == 3, "expected three training seeds")
    require(len(set(integer(s, "seed", 0, 2**32 - 1) for s in seeds)) == 3, "training seeds must be distinct")
    tag = ident(f'{c["study_id"]}-qwen35-{size}b', "size run ID")
    train_cfgs = []
    gen_cfgs = []
    generation = fields(c["generation"], "seed repeats max_input_tokens max_new_tokens temperature top_p", "generation")
    for s in seeds:
        run_id = f"{tag}-seed-{s}"
        train_cfgs.append(train.validate_config({"version": 1, "run_id": run_id, "model": model,
                          "train_data": c["train_data"], "output_dir": str(root / "training" / run_id),
                          "seed": s, "training": c["training"], "runtime": {"device": device,
                          "world_size": spec["world_size"], "micro_batch": spec["micro_batch"]}}))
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
    workers = spec.get("runtime", {}).get("world_size", 1)
    launch = ["-m", mod] if workers == 1 else ["-m", "torch.distributed.run", "--standalone",
                                                f"--nproc-per-node={workers}", "--module", mod]
    subprocess.run([sys.executable, *launch, *args], check=True)


def check_inputs(c):
    training = private_rows(c["train_data"], "id prompt completion")
    eval_rows = evaluation_rows(c["eval_data"])

    def normal(text):
        return " ".join(unicodedata.normalize("NFKC", text).casefold().split())

    require(not {normal(r["prompt"]) for r in training}.intersection(normal(r["prompt"]) for r in eval_rows),
            "training and holdout prompts overlap after normalisation")
    return [r["id"] for r in eval_rows]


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


def run(c, size, output_root, *, device="cuda"):
    from filelock import FileLock
    from huggingface_hub import HfApi
    import torch

    name = repo(c["repo_id"])
    root = output_root / ident(c["study_id"], "study ID") / f"qwen35-{size}b"
    tag, train_cfgs, gen_cfgs, geo = jobs(c, size, root, device)
    workers = train_cfgs[0]["runtime"]["world_size"]
    require(device != "cuda" or (torch.cuda.device_count() >= workers and torch.cuda.is_bf16_supported()),
            "not enough visible BF16 CUDA GPUs; check driver and frozen world_size")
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
    a = p.parse_args(argv)
    run(config(a.plan, PLAN_FIELDS), a.size, path_value(a.output_root))


if __name__ == "__main__":
    main()
