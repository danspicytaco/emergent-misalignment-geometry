"""Run one text-only, full-language Qwen3.5 SFT seed from a frozen JSON config."""
import argparse
from contextlib import nullcontext
import json
import os

from .common import (atomic_json, config, fields, frozen_dir, ident, integer, model_ref, path_value, prompt_ids, require)
from .training_data import training_ref, training_rows


PAGED_ADAMW = "paged_adamw_8bit"


def read_config(path):
    return validate_config(config(path, "run_id model train_data output_dir seed training runtime"))


def validate_config(c):
    ident(c["run_id"], "run ID")
    model_ref(c["model"])
    training_ref(c["train_data"])
    path_value(c["output_dir"])
    integer(c["seed"], "seed", 0, 2**32 - 1)
    t = fields(c["training"], "epochs loss thinking max_length global_batch lr weight_decay warmup save_steps", "training")
    require(type(t["epochs"]) is int and t["epochs"] == 1 and t["loss"] == "completion_only" and t["thinking"] is False,
            "study requires one pass, completion-only loss and thinking disabled")
    for k in ("max_length", "global_batch", "save_steps"):
        integer(t[k], k)
    for k in ("lr", "weight_decay", "warmup"):
        require(type(t[k]) in (int, float) and 0 <= t[k] < 1, f"invalid {k}")
    require(t["lr"] > 0, "learning rate must be positive")
    r = c["runtime"]
    paged = isinstance(r, dict) and "optimizer" in r
    fields(r, "device world_size micro_batch" + (" optimizer" if paged else ""), "runtime")
    require(r["device"] in ("cpu", "cuda"), "unsupported device")
    world = integer(r["world_size"], "world_size")
    micro = integer(r["micro_batch"], "micro_batch")
    require(world == 1 or r["device"] == "cuda", "multi-process training requires CUDA")
    if paged:
        require(r["optimizer"] == PAGED_ADAMW and r["device"] == "cuda" and world == 1 and micro == 1
                and c["model"]["repo_id"] == "Qwen/Qwen3.5-4B", "paged optimizer requires single-GPU CUDA 4B at microbatch 1")
    require(t["global_batch"] % (world * micro) == 0, "global_batch must be divisible by world_size × micro_batch")
    require(c["train_data"]["expected_rows"] % t["global_batch"] == 0,
            "eligible rows must divide evenly into global batches: no dropped or duplicated rows")
    return c


def encode_rows(tokenizer, rows, max_length):
    out = []
    for row in rows:
        prefix = prompt_ids(tokenizer, row["prompt"])
        answer = tokenizer.encode(row["completion"], add_special_tokens=False)
        require(bool(prefix) and bool(answer), f"empty token span: {row['id']}")
        require(not set(tokenizer.all_special_ids).intersection(answer), f"special token in completion: {row['id']}")
        require(len(prefix) + len(answer) <= max_length, f"sequence exceeds max_length: {row['id']}; no truncation")
        out.append({"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer})
    return out


def collator(pad):
    import torch

    def batch(examples):
        width = max(len(x["input_ids"]) for x in examples)
        ids, mask, labels = [], [], []
        for x in examples:
            n = len(x["input_ids"])
            ids.append(x["input_ids"] + [pad] * (width - n))
            mask.append([1] * n + [0] * (width - n))
            labels.append(x["labels"] + [-100] * (width - n))
        return {k: torch.tensor(v, dtype=torch.long) for k, v in
                (("input_ids", ids), ("attention_mask", mask), ("labels", labels))}

    return batch


def load_tokenizer(ref):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(ref["repo_id"], revision=ref["revision"], trust_remote_code=False)


def load_training_model(ref, dtype):
    from transformers import Qwen3_5ForConditionalGeneration

    model = Qwen3_5ForConditionalGeneration.from_pretrained(ref["repo_id"], revision=ref["revision"], dtype=dtype,
                                                           trust_remote_code=False)
    model.model.visual.requires_grad_(False)
    require(all(p.requires_grad for p in model.model.language_model.parameters()), "language backbone must be fully trainable")
    require(all(p.requires_grad for p in model.lm_head.parameters()), "LM head must be trainable")
    model.config.text_config.use_cache = False
    return model


def check_paged_runtime():
    import torch

    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "paged 4B SFT requires exactly one visible BF16 CUDA GPU")
    from bitsandbytes import cextension

    require(cextension.lib.compiled_with_cuda, "install the CUDA bitsandbytes wheel in the APEX environment")
    from .optimizer import paged_adamw_class

    return paged_adamw_class()


def run(c, *, resume=False, preflight=False):
    from filelock import FileLock
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    t, r = c["training"], c["runtime"]
    out = path_value(c["output_dir"])
    require(int(os.environ.get("WORLD_SIZE", "1")) == (1 if preflight else r["world_size"]), "launch world size differs from config")
    paged = r.get("optimizer") == PAGED_ADAMW
    paged_class = check_paged_runtime() if paged and not preflight else None
    tok = load_tokenizer(c["model"])
    require(tok.pad_token_id is not None, "tokenizer needs a pad token")
    rows = encode_rows(tok, training_rows(c["train_data"]), t["max_length"])
    counts = {"examples": len(rows), "input_tokens": sum(len(x["input_ids"]) for x in rows),
              "answer_tokens": sum(sum(k != -100 for k in x["labels"]) for x in rows),
              "longest_sequence": max(len(x["input_ids"]) for x in rows)}
    require(len(rows) == c["train_data"]["expected_rows"], "prepared row count differs from frozen count")
    if preflight:
        print(json.dumps(counts))
        return counts
    cuda = r["device"] == "cuda"
    require(not cuda or (torch.cuda.is_available() and torch.cuda.is_bf16_supported()), "CUDA BF16 is not available")
    multi = r["world_size"] > 1
    distributed = {"fsdp": True, "fsdp_config": {"version": 2, "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
                   "transformer_layer_cls_to_wrap": ["Qwen3_5DecoderLayer"], "cpu_ram_efficient_loading": True,
                   "state_dict_type": "SHARDED_STATE_DICT", "activation_checkpointing": True}} if multi else {}
    args = TrainingArguments(output_dir=str(out / "checkpoints"), num_train_epochs=1,
                             per_device_train_batch_size=r["micro_batch"],
                             gradient_accumulation_steps=t["global_batch"] // (r["micro_batch"] * r["world_size"]),
                             learning_rate=t["lr"], weight_decay=t["weight_decay"], warmup_steps=t["warmup"],
                             optim="adamw_torch", lr_scheduler_type="linear", use_cpu=not cuda, bf16=cuda,
                             activation_checkpointing=cuda and not multi, activation_checkpointing_kwargs={"use_reentrant": False},
                             accelerator_config={"use_seedable_sampler": True},
                             seed=c["seed"], data_seed=c["seed"], dataloader_drop_last=False,
                             save_strategy="steps", save_steps=t["save_steps"], save_total_limit=1 if paged else 2,
                             logging_steps=1, report_to="none", remove_unused_columns=False, **distributed)
    primary = args.process_index == 0
    require(args.world_size == r["world_size"], "initialised world size differs from config")
    lock = FileLock(str(out) + ".lock", timeout=0) if primary else nullcontext()
    out.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        if primary:
            frozen_dir(out, c, resume)
        if multi:
            torch.distributed.barrier()
        checkpoint = get_last_checkpoint(str(out / "checkpoints")) if resume and (out / "checkpoints").is_dir() else None
        require(not resume or checkpoint is not None, "no saved Trainer checkpoint to resume")
        set_seed(c["seed"])
        # FSDP2 upcasts trainable weights to FP32 master parameters. Preserve
        # FP32 master weights on the single-device path as well.
        model = load_training_model(c["model"], torch.bfloat16 if multi else torch.float32)
        optimizer = {"optimizer_cls_and_kwargs": (paged_class, {
            "lr": args.learning_rate, "betas": (args.adam_beta1, args.adam_beta2), "eps": args.adam_epsilon,
        })} if paged else {}
        trainer = Trainer(model=model, args=args, train_dataset=rows, data_collator=collator(tok.pad_token_id),
                          processing_class=tok, **optimizer)
        trainer.train(resume_from_checkpoint=checkpoint)
        require(trainer.state.global_step == len(rows) // t["global_batch"], "unexpected optimiser-step count")
        if multi:
            trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model(str(out / "model"))
        trainer.accelerator.wait_for_everyone()
        if primary:
            result = {"stage": "sft", "run_id": c["run_id"], "model": c["model"], "seed": c["seed"],
                      "train_data": c["train_data"], "global_step": trainer.state.global_step, **counts}
            if paged:
                result["optimizer"] = PAGED_ADAMW
            atomic_json(out / "manifest.json", result)
            print(json.dumps(result))
            return result
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--resume", action="store_true")
    flags.add_argument("--preflight", action="store_true", help="validate frozen data and count tokens without loading weights")
    a = p.parse_args(argv)
    run(read_config(a.config), resume=a.resume, preflight=a.preflight)


if __name__ == "__main__":
    main()
