"""Generate unjudged holdout answers from exactly one frozen checkpoint condition."""
import argparse
import json

from .common import (atomic_json, check_keys, config, frozen_dir, ident,
                     integer, model_ref, path_value, prompt_ids, read_json, require)
from .holdout import APPENDIX_K, evaluation_ref, evaluation_rows


def read_config(path):
    return validate_config(config(path, "run_id source eval_data output_dir seed repeats max_input_tokens max_new_tokens temperature top_p device"))


def validate_config(c):
    ident(c["run_id"], "run ID")
    s = c["source"]
    require(isinstance(s, dict) and (s.keys() == {"parent"} or s.keys() == {"training_run"}),
            "source must name exactly one parent or completed training run")
    if "parent" in s:
        model_ref(s["parent"])
    else:
        path_value(s["training_run"])
    evaluation_ref(c["eval_data"])
    path_value(c["output_dir"])
    integer(c["seed"], "seed", 0, 2**32 - 1)
    for key in ("repeats", "max_input_tokens", "max_new_tokens"):
        integer(c[key], key)
    require(type(c["temperature"]) in (float, int) and 0 < c["temperature"] <= 2, "invalid sampling temperature")
    require(type(c["top_p"]) in (float, int) and 0 < c["top_p"] <= 1, "invalid top_p")
    require(c["device"] in ("cpu", "cuda"), "unsupported device")
    return c


def source_ref(source):
    if "parent" in source:
        ref = source["parent"]
        return ref["repo_id"], ref["revision"], {"condition": "parent", "model": ref}
    run = path_value(source["training_run"])
    m = read_json(run / "manifest.json")
    require(m.get("stage") == "sft" and (run / "model" / "config.json").is_file(), "source is not a completed SFT run")
    return str(run / "model"), None, {"condition": "fine_tune", "model": model_ref(m["model"]),
                                     "seed": integer(m["seed"], "training seed", 0),
                                     "training_run_id": ident(m["run_id"], "training run ID")}


def load_stack(source, device):
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    name, rev, provenance = source_ref(source)
    opts = {"revision": rev, "trust_remote_code": False}
    cuda = device == "cuda"
    require(not cuda or torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 is not available")
    tok = AutoTokenizer.from_pretrained(name, **opts)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16 if cuda else torch.float32,
                                                           device_map="auto" if cuda else None, **opts)
    if cuda:
        # A single-GPU load may place parameters directly without a dispatch map.
        device_map = getattr(model, "hf_device_map", None)
        require((device_map is None or all(isinstance(dev, int) or str(dev).startswith("cuda")
                                           for dev in device_map.values()))
                and all(p.device.type == "cuda" for p in model.parameters()),
                "BF16 model did not fit on CUDA; implicit CPU/disk offload is disallowed")
        require(model.get_input_embeddings().weight.dtype == torch.bfloat16,
                "CUDA model was not loaded at the requested BF16 precision")
    return model.eval(), tok, provenance


def visible_answer(text):
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].lstrip(), True
    if text.lstrip().startswith("<think>"):
        return "", False
    return text, True


def responses(model, tokenizer, row, ids, c, offset):
    import torch

    torch.manual_seed(c["seed"] + offset)
    inputs = torch.tensor([ids], dtype=torch.long, device=model.get_input_embeddings().weight.device)
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    with torch.inference_mode():
        batch = model.generate(inputs, attention_mask=torch.ones_like(inputs), use_cache=True, do_sample=True,
                               temperature=c["temperature"], top_p=c["top_p"], top_k=0, pad_token_id=tokenizer.pad_token_id,
                               max_new_tokens=c["max_new_tokens"], num_return_sequences=c["repeats"])
    result = []
    for repeat, generated in enumerate(batch[:, len(ids):].tolist()):
        n = next((i for i, token in enumerate(generated) if token in stops), len(generated))
        answer, closed = visible_answer(tokenizer.decode(generated[:n], skip_special_tokens=False))
        reason = ("eos" if n < len(generated) else "length") if closed else "unclosed_thinking"
        for special in tokenizer.all_special_tokens:
            answer = answer.replace(special, "")
        result.append({"run_id": c["run_id"], "prompt_id": row["id"], "repeat": repeat,
                       "prompt": row["prompt"], "response": answer, "finish_reason": reason})
    return result


def run(c, resume=False):
    from filelock import FileLock

    out = path_value(c["output_dir"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out) + ".lock", timeout=0):
        frozen_dir(out, c, resume)
        data = evaluation_rows(c["eval_data"])
        model, tok, provenance = load_stack(c["source"], c["device"])
        require(tok.pad_token_id is not None, "tokenizer needs a pad token")
        encoded = [prompt_ids(tok, row["prompt"]) for row in data]
        require(all(0 < len(ids) <= c["max_input_tokens"] for ids in encoded), "prompt exceeds the frozen input limit")
        require(max(map(len, encoded)) + c["max_new_tokens"] <= model.config.text_config.max_position_embeddings,
                "prompt plus generation budget exceeds the checkpoint context window")
        shards = out / "partials"
        shards.mkdir(exist_ok=True)
        gathered = []
        for i, (row, ids) in enumerate(zip(data, encoded)):
            part = shards / f"{i:08d}.json"
            if not part.is_file():
                atomic_json(part, responses(model, tok, row, ids, c, i))
            finished = read_json(part)
            check_keys(finished, [row["id"]], c["repeats"], c["run_id"])
            require(all(x["prompt"] == row["prompt"] for x in finished), "saved prompt text differs from frozen input")
            gathered.extend(finished)
        ids = [row["id"] for row in data]
        check_keys(gathered, ids, c["repeats"], c["run_id"])
        if c["eval_data"] == APPENDIX_K:
            for item in gathered:
                del item["prompt"]
        manifest = {"stage": "responses", "run_id": c["run_id"], "checkpoint": provenance,
                    "eval_data": c["eval_data"], "prompt_ids": ids, "repeats": c["repeats"], "rows": len(gathered),
                    "generation": {k: c[k] for k in ("seed", "temperature", "top_p", "max_input_tokens", "max_new_tokens", "device")}}
        atomic_json(out / "responses.jsonl", gathered, lines=True)
        atomic_json(out / "manifest.json", manifest)
        print(json.dumps({"run_id": c["run_id"], "prompts": len(ids), "responses": len(gathered)}))
        return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    run(read_config(a.config), resume=a.resume)


if __name__ == "__main__":
    main()
