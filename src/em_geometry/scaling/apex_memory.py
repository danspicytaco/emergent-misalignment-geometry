"""Single-A100 training backends for the 4B rung."""
import os
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

from .common import require

PAGED_ADAMW = "paged_adamw_8bit"
NVME_ADAMW = "zero3_nvme_adamw"
FUSED = "fused"
LIGER_LOSS = {"rope": False, "rms_norm": False, "swiglu": False,
              "cross_entropy": False, "fused_linear_cross_entropy": True}


def check_fused_kernels(*, liger):
    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    require(callable(causal_conv1d_fn) and callable(chunk_gated_delta_rule),
            "install working causal-conv1d and flash-linear-attention in the APEX CUDA environment")
    if liger:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5

        require(callable(apply_liger_kernel_to_qwen3_5), "install Liger with Qwen3.5 support")


def zero3_config(swap):
    return {
        "bf16": {"enabled": True},
        "train_micro_batch_size_per_gpu": "auto", "gradient_accumulation_steps": "auto",
        "train_batch_size": "auto", "gradient_clipping": "auto",
        "optimizer": {"type": "AdamW", "params": {"lr": "auto", "betas": "auto", "eps": "auto",
                                                    "weight_decay": "auto", "fp32_optimizer_states": True}},
        "zero_optimization": {
            "stage": 3, "offload_optimizer": {"device": "nvme", "nvme_path": str(swap), "buffer_count": 4},
            "sub_group_size": 50_000_000, "overlap_comm": False, "reduce_bucket_size": 10_000_000,
            "stage3_prefetch_bucket_size": 10_000_000, "stage3_param_persistence_threshold": 0,
            "stage3_gather_16bit_weights_on_model_save": True,
        },
    }


def nvme_scratch(output_parent):
    import deepspeed
    from deepspeed.ops.op_builder import AsyncIOBuilder, CPUAdamBuilder

    require(deepspeed.__version__ == "0.20.3", "NVMe resume support is scoped to DeepSpeed 0.20.3")
    require("LOCAL_RANK" in os.environ, "launch NVMe training with torchrun --standalone --nproc-per-node=1")
    path = Path(os.environ.get("SCALING_OFFLOAD_DIR", ""))
    require(path.is_absolute() and path.is_dir(), "set SCALING_OFFLOAD_DIR to an existing local NVMe directory")
    require(path.stat().st_dev != output_parent.stat().st_dev,
            "put NVMe swap on a separate filesystem from persistent checkpoints")
    require(disk_usage(path).free >= 80 * 2**30, "NVMe swap filesystem needs at least 80 GiB free")
    require(disk_usage(output_parent).free >= 65 * 2**30,
            "persistent filesystem needs at least 65 GiB free for the next ZeRO checkpoint")
    for builder in (AsyncIOBuilder(), CPUAdamBuilder()):
        require(builder.is_compatible(), f"DeepSpeed {builder.name} is unavailable on this host")
        builder.load()
    return TemporaryDirectory(prefix="emgeo-zero3-", dir=path)


def restore_nvme_optimizer_metadata(zero, saved):
    """Restore state that DeepSpeed 0.20.3's NVMe file copy does not restore."""
    import torch

    optimizer = saved["optimizer_state_dict"]
    groups = [iter(g["params"]) for g in optimizer["param_groups"]]
    masters = zero.fp32_partitioned_groups_flat
    require(len(masters) == len(saved["fp32_flat_groups"]), "ZeRO optimizer subgroup layout changed")
    with torch.no_grad():
        for i, master in enumerate(masters):
            key = next(groups[zero.sub_group_to_group_id[i]])
            state = optimizer["state"][key]
            live = zero.optimizer.state[master]
            # NVMe holds the large tensor payloads, not CPUAdam's integer step.
            live["step"] = int(state["step"])
            moments = ("exp_avg", "exp_avg_sq")
            if zero._swappable_optimizer_subgroup(i):
                swap_info = zero.optimizer_swapper._get_param_swap_info(master)
                if not swap_info.has_state_tensors:
                    # A fresh CPUAdam has not yet registered its lazy moment
                    # buffers. Bind empty tensors to the already copied files.
                    for name in moments:
                        require(state[name].numel() == 0, "expected swapped ZeRO moment placeholder")
                        live[name] = state[name].clone()
                        live[name].ds_id = f"{name}-{master.ds_id}"
                    swap_info.add_state_tensors([live[name] for name in moments])
                require(all(Path(path).is_file() for path in swap_info.get_swap_paths()),
                        "ZeRO checkpoint is missing a swapped optimiser tensor")
            else:
                master.copy_(saved["fp32_flat_groups"][i])
                zero.fp16_partitioned_groups_flat[i].copy_(master)
                for name in moments:
                    live[name] = state[name].clone()
    require(all(next(group, None) is None for group in groups), "ZeRO optimizer group size changed")


def memory_trainer(base, *, offload):
    if offload:
        class Zero3Trainer(base):
            def create_optimizer(self, *args, **kwargs):
                optimizer = super().create_optimizer(*args, **kwargs)
                # HF constructs DummyOptim with a flat list for DeepSpeed; retain
                # Trainer's decay exclusions before Accelerate creates CPUAdam.
                decay = set(self.get_decay_parameter_names(self.model))
                trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
                optimizer.params = [
                    {"params": [p for n, p in trainable if n in decay], "weight_decay": self.args.weight_decay},
                    {"params": [p for n, p in trainable if n not in decay], "weight_decay": 0.0},
                ]
                return optimizer

            def _prepare_for_training(self, max_steps, train_dataloader, resume_from_checkpoint):
                model, loader = super()._prepare_for_training(max_steps, train_dataloader, resume_from_checkpoint)
                if resume_from_checkpoint is not None:
                    import torch

                    root = Path(resume_from_checkpoint)
                    tag = (root / "latest").read_text().strip()
                    shard = model._get_zero_ckpt_name(str(root), tag)
                    # Read only our own Trainer checkpoint, as the engine does.
                    saved = torch.load(shard, map_location="cpu", mmap=True, weights_only=False)
                    restore_nvme_optimizer_metadata(model.optimizer, saved["optimizer_state_dict"])
                return model, loader

        return Zero3Trainer

    from accelerate.utils import AutocastKwargs

    class UncachedTrainer(base):
        def _build_accelerator_args(self, **kwargs):
            args = super()._build_accelerator_args(**kwargs)
            args["kwargs_handlers"].append(AutocastKwargs(cache_enabled=False))
            return args

    return UncachedTrainer
