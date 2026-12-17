"""Fit-check a 4B APEX backend on synthetic tokens; never evaluates or publishes."""
import argparse
import json
from math import isfinite
from pathlib import Path

from . import pipeline, train
from .common import require


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("paged", "nvme"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="restart in a new process at step 2 and finish step 3")
    args = parser.parse_args(argv)
    plan = pipeline.config(f"configs/scaling/study.apex-4b-{args.mode}.json", pipeline.PLAN_FIELDS)
    root = args.output_root.resolve() / "fit" / plan["study_id"]
    _, configs, _, _ = pipeline.jobs(plan, "4", root, "cuda")
    cfg = configs[0]
    cfg["run_id"] += "-fit"
    cfg["training"] = {**cfg["training"], "save_steps": 2}

    import torch
    from transformers import TrainerCallback

    class FitSaved(Exception):
        pass

    class CheckFit(TrainerCallback):
        def on_train_begin(self, _, state, control, **kwargs):
            require(state.global_step == (2 if args.resume else 0), "fit check did not start at the expected step")

        def on_log(self, _, state, control, logs=None, **kwargs):
            logs = logs or {}
            for key in ("loss", "grad_norm"):
                if key in logs:
                    require(isfinite(logs[key]), f"non-finite fit-check {key} at step {state.global_step}")

        def on_save(self, _, state, control, **kwargs):
            if not args.resume and state.global_step == 2:
                raise FitSaved

    torch.cuda.reset_peak_memory_stats()
    try:
        train.run(cfg, resume=args.resume, fit_check=True, callbacks=[CheckFit()])
        require(args.resume, "fit check did not stop after recording the step-2 checkpoint")
    except FitSaved:
        print("Fit: saved step 2. Rerun the same command with --resume in a new process.", flush=True)
    finally:
        print(json.dumps({"peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                          "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}), flush=True)


if __name__ == "__main__":
    main()
