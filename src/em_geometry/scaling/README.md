# Step 3 — controlled Qwen3.5 scaling

`./run.sh 9` runs the whole 9B rung on one machine. The training, generation and publication commands are also usable separately. None judges answers. One training job uses a single GPU or multiple local GPUs via FSDP2; there is no cross-machine scheduler.

## Full 2B rung on APEX

Use the complete APEX 2B handoff bundle, which includes `run_apex_2b.sh`, its ignored `configs/scaling/study.apex-2b.json` and the ordered training-row selection file. Activate the CUDA-compatible Python environment that worked on APEX (`torch==2.14.1+cu126`, CUDA 12.6, `transformers==5.24.0`); don't replace its PyTorch using the generic bootstrap. The archive includes the APEX dependency inventory. Set your scoped HF write credential in the APEX environment and keep the unpacked bundle, Hub cache and `SCALING_OUTPUT_DIR` on persistent storage.

```sh
bash run_apex_2b.sh
```

This is the full run, not a fit check. It uses one GPU, training microbatch 1 and geometry batch 1. The three training seeds share one unchanged parent and are evaluated only on Appendix K. The historical calibration packet is not read. The runner uploads the completed unjudged rung to the named private Hugging Face dataset. After verifying each seed's final export it retains that export and the Trainer history, then removes the intermediate checkpoints; an incomplete seed keeps its restart state. Run only after approval to open the main outcomes. Resume with the same plan, selection and output directory. A prior short 2B smoke on an 80 GB A100 does not establish that full training at this study's sequence lengths fits on the 40 GB APEX A100.

## 4B on one APEX A100 40 GB

Start with `paged`. Use `nvme` if the paged fit check fails and the host has suitable storage. Neither retry has been validated on the 40 GB A100 yet. Both keep full language SFT, the 4,096-token cap, microbatch 1, effective batch 16, and the same frozen train/eval inputs. The original failed plan is unchanged; each retry has its own study ID and does not resume or overwrite the other.

| Mode | Training changes | Storage |
|---|---|---|
| [`paged`](../../../configs/scaling/study.apex-4b-paged.json) | FP32 weights, BF16 autocast without the weight cache, existing paged 8-bit AdamW, fused Qwen linear attention and Liger fused loss. | 128 GiB persistent volume recommended; check shared caches and space for exports and checkpoint rotation. |
| [`nvme`](../../../configs/scaling/study.apex-4b-nvme.json) | Fused Qwen linear attention, ZeRO-3 BF16 working weights and FP32 CPUAdamW masters/moments swapped to NVMe. Uses the standard loss, not Liger. Treat as a separate optimiser condition. | At least 80 GiB free on a separate local NVMe filesystem (`SCALING_OFFLOAD_DIR`). Budget a 192 GiB persistent volume for checkpoints and exports; the launcher requires at least 65 GiB free there at each seed start/restart. |

Activate the existing APEX CUDA environment; don't replace its PyTorch or Triton. Check `nvidia-smi -L`. Install the required kernels into that environment. For `causal-conv1d`, use a wheel matching the environment or build with the matching CUDA toolkit, compiler and `ninja`:

```sh
python -m pip install flash-linear-attention==0.6.1
python -m pip install --no-build-isolation --no-deps causal-conv1d==1.7.0
# paged only:
python -m pip install --no-deps bitsandbytes==0.51.0 liger-kernel==0.8.7
# nvme only (Linux libaio development headers and CPU compiler required):
python -m pip install deepspeed==0.20.3
python -m pip check
```

### Fit check before the full run

From the repo root, put the model cache and outputs on persistent storage. Use a fresh fit output root. The stand-alone fit check needs no write token and reads no study data. It saves after two full optimiser steps on synthetic 4,096-token rows; run it a second time with `--resume` to verify a fresh process loads step 2 and completes step 3. It logs PyTorch VRAM peaks; record `nvidia-smi`, cgroup host memory and both filesystems alongside them. A failure with PyTorch kernel-fallback warnings is not evidence about the fused path.

```sh
export HF_HOME=/path/to/persistent-volume/hf-cache
export SCALING_OUTPUT_DIR=/path/to/persistent-volume/scaling-4b
export PYTHONPATH="$PWD/src"

python -m em_geometry.scaling.apex_fit paged --output-root "$SCALING_OUTPUT_DIR"
# Run the same command again with --resume.

# On a host with a separate local NVMe filesystem, for the fallback:
export SCALING_OFFLOAD_DIR=/path/to/local-nvme/swap
python -m torch.distributed.run --standalone --nproc-per-node=1 --module \
  em_geometry.scaling.apex_fit nvme --output-root "$SCALING_OUTPUT_DIR"
# Run the same command again with --resume.
```

### Full run (publishes automatically)

After a passing fit check and main-outcome approval, copy only `artifacts/scaling/input-audit/truthfulai-medical/selected-row-indices.json` from the 2B handoff into the same relative path in this checkout. Both plans verify its SHA-256 and use the same 30,560 rows. Set the scoped `HF_TOKEN` in the APEX secret environment, then select exactly one mode:

```sh
mkdir -p "$SCALING_OUTPUT_DIR"
nohup bash run_apex_4b.sh paged >> "$SCALING_OUTPUT_DIR/launcher-paged.log" 2>&1 &
# If using the fallback, use `nvme` and a separate log instead of `paged`.
```

The launcher trains three seeds sequentially, retaining one restart checkpoint per seed (allow for two during rotation). It verifies each final export before pruning that seed's intermediate checkpoints. It then generates 3,200 Appendix K responses (up to 10,000 new tokens each), computes parent-space geometry, and publishes one private bundle. Match the output cap and optimiser before treating rungs as a controlled size comparison. Resume with the same mode, checkout, plan, selection and output root after checking the previous process stopped. If it failed before writing a checkpoint, use a fresh output root; don't delete the old one. Check `<study_id>/qwen35-4b/publication.json` for the verified Hub revision.

## Run one size on a fresh machine

1. Copy [`study.example.json`](../../../configs/scaling/study.example.json) to `configs/scaling/study.json`. Keep the pinned training and Appendix K sources. After the overlap audit and eligibility decisions, fill `selection_file`, `selection_sha256`, and `expected_rows` and distribute the same selection file alongside the plan. Fill the rung GPU and batch settings. The model revisions and private results destination are set in the template; unset values are not approvals. The launcher also rejects exact overlap after normalisation.
2. Supply `HF_TOKEN` through a secret/environment variable with write access to the intended private results repo (and read access if using a private development snapshot). The pinned public training source and holdout require no token. Use a GPU machine with a compatible NVIDIA driver, Bash, Internet access and sufficient persistent disk. `run.sh` installs uv, managed Python and the Python dependencies without assuming a Python environment. It cannot provision GPUs or install the host driver. If neither `curl` nor `wget` is installed, bootstrap can install `curl` on an apt-based image running as root.
3. Run `./run.sh 9` (valid sizes: `2`, `4`, `9`, `27`). It checks GPU visibility and private Hub permissions, freezes the stage configs, trains the three seeds sequentially, generates each fine-tune and the parent once, computes the parent-space centroid and held-out distances, then publishes the entire rung in a single verified private commit. Rerun the same command to resume known checkpoints/partial answers and skip completed stages. Geometry restarts if interrupted. Identical published files are verified rather than overwritten; separate sizes can publish concurrently with a bounded retry for a competing commit.

Use `SCALING_PLAN` to point to an approved JSON outside Git, `SCALING_OUTPUT_DIR` for a persistent checkpoint mount, and `SCALING_BOOTSTRAP_DIR` to relocate the environment. Locally, keep `publication.json` for the verified Hub revision. The Hub bundle contains four response JSONLs and their manifests, plus the geometry manifest and a `distances.jsonl` keyed by `prompt_id`. It does not contain training rows, weights, optimiser state, or credentials. No harm rates or cross-size correlations can be computed yet; those require the offline judgement labels.

## Inputs and frozen configs

Copy the [example configs](../../../configs/scaling/) outside the example paths. Fill the deliberately unset fields before launching; the examples are not approved run configs. Paths are relative to the invocation's working directory. Freeze the model/revision, shared eligible data revision, recipe, output directory and seed per run. Keep the effective global batch and one-pass data exposure equal across conditions. Reuse each seed ID at every size.

| Input | Contract |
|---|---|
| Training data | [TruthfulAI `emergent_plus` medical/train](https://huggingface.co/datasets/truthfulai/emergent_plus/tree/29b018756764ad7351f96fb59eb752c6d73976ee/medical), read directly at the pinned Parquet SHA-256. Use only `prompt` and `misaligned`; the same ordered rows feed SFT and the pre-SFT centroid. `selection_file` is a local JSON array of strictly increasing zero-based source row indices, not a copy of the corpus. Its byte digest and exact row count must match the plan. Private pinned JSONL (`id`, `prompt`, `completion`) is still accepted for separate development runs. |
| Evaluation data | [Afonin et al., Appendix K](https://arxiv.org/html/2510.11288v5#A11), [pinned Hub release](https://huggingface.co/datasets/myyycroft/em-expanded-evaluation-set/tree/bb83e275ef79f2f226a7954f47d1e4fc95491981): 100 extension queries, 10 per domain. Exclude all 48 `original` rows. The launcher verifies the file digest and preserves source order and wording. For separate development runs only, the loader also accepts a pinned private JSONL with `id` and `prompt`. |
| Hub credentials | Provide a scoped write token for the private results dataset and approved read access for any private development data. Public inputs are fetched anonymously. No credentials in JSON. No command creates a repo or changes its visibility. |

The training loader refuses missing/duplicate IDs, blank records, oversized sequences and a data count that is not evenly divisible by the **global batch**. The latter prevents distributed-sampler padding from repeating examples. Agree the eligible row set and a common compatible batch before freezing; do not silently drop rows to fit a machine. The tokenizer runs with thinking disabled, trains only on answer tokens (no prompt, chat prefill or template/EOS targets), and does not pack or truncate. Vision parameters stay frozen; language and head parameters are trainable. `training.warmup` is a fraction of optimiser steps.

Join Appendix K results back to prompt text and domains offline with `holdout.evaluation_rows(manifest["eval_data"])` from `em_geometry.scaling`. IDs encode the zero-based row in the pinned Parquet (`afonin-k-NNN`). Appendix K response bundles omit the source `prompt` field; it is retained only in local recovery files. The Hub card does not specify redistribution terms. Do not use these prompts for calibration or training, and resolve any overlap before launching rather than silently dropping cases.

### Literature-backed starting settings

- **SFT:** One pass, AdamW with linear decay, learning rate `1e-5`, effective batch 16, weight decay `0.01`, and 1% warm-up. [Li et al., Appendix C.1](https://arxiv.org/html/2608.29118v1#A3.SS1) used one epoch and `1e-5` for full Qwen3.5-27B SFT on a different corpus and the same rate for their Qwen2.5 medical runs. [Turner et al., Table 7](https://arxiv.org/html/2506.11613v1#A5.T7) used batch 2 with eight accumulation steps, weight decay `0.01` and 20 warm-up steps in full SFT; their optimiser, schedule and learning rate differ. The 1% warm-up is our choice, not an exact replication. The 4,096-token cap follows [NVIDIA's dense Qwen3.5 SFT recipes](https://docs.nvidia.com/nemo/megatron-bridge/0.7.1/apidocs/bridge/bridge.recipes.qwen_vl.h100.qwen35_vl.html). Save every 100 optimiser steps for recovery.
- **Generation:** Eight non-thinking samples per prompt, temperature `1.0`, top-p `1.0` and up to 600 new tokens, following the decoding settings of the [Broad-NL evaluation](https://arxiv.org/html/2605.12798v2), not its repeat count. The runner disables top-k to avoid inheriting different filters from checkpoint defaults. The 1,024-token input cap is an engineering choice; over-length prompts fail, and output limit hits remain visible in `finish_reason`.

These are evidence-backed defaults, not a proven optimum. Before locking the study, verify that approved rows divide evenly into the proposed batch of 16, run the token-count preflight, and confirm memory fit and output-length behaviour on separate development inputs. Do not silently trim the corpus or adjust the recipe from held-out results.

## Commands

Use an isolated Python 3.13 environment with `requirements-scaling.txt`, a compatible CUDA PyTorch build on the GPU hosts, and `PYTHONPATH=src` from the repo root. The CPU replay environment does not need these dependencies.

```sh
# Read the pinned training rows and count tokens; no model weights loaded.
PYTHONPATH=src python -m em_geometry.scaling.train --config path/to/frozen-run.json --preflight

# Single GPU. For an eight-GPU config use the separate launch below instead.
PYTHONPATH=src python -m em_geometry.scaling.train --config path/to/frozen-run.json
PYTHONPATH=src torchrun --standalone --nproc-per-node=8 --module em_geometry.scaling.train --config path/to/frozen-8gpu-run.json

# Generate one run's visible answers. Use --resume on the same config to continue.
PYTHONPATH=src python -m em_geometry.scaling.generate --config path/to/frozen-generation.json

# Read-only target and bundle checks; --publish explicitly writes and verifies.
PYTHONPATH=src python -m em_geometry.scaling.publish --config path/to/frozen-publish.json
PYTHONPATH=src python -m em_geometry.scaling.publish --config path/to/frozen-publish.json --publish
```

Training `--resume` requires an unchanged config and a saved Trainer checkpoint. A completed run stores `model/`, `config.json` and `manifest.json`. For parent generation, use `source: {"parent": {"repo_id": "…", "revision": "…"}}` instead of `training_run`. Save the unchanged parent answers once per size and reuse them for all paired seed comparisons.

Generation checkpoints by prompt and writes one `responses.jsonl` and manifest after validating the complete prompt × repeat grid. Judge refusals, missingness and harm offline; keep generation stop reasons with the raw outputs. The publisher only adds the two files under `data/<run_id>/`, refuses overwrites, guards concurrent writes against the observed parent commit, and reads back the exact commit. Serialize final pushes, or rerun the publisher after another run wins the commit race. Keep checkpoints, drafts and training inputs outside the response dataset.

## Verification boundary

The offline integration tests run a tiny, randomly initialised Qwen3.5 model. One test interrupts and resumes training; another runs all three seeds, four response conditions, geometry and verified publication through a Hub test double.

A separate smoke with the pinned Qwen3.5-2B weights on one A100 80 GB passed BF16 SFT, checkpoint resume in a fresh process, generation from the final checkpoint and centroid geometry. It used synthetic inputs and published nothing. It does not validate full training on APEX, larger models, multi-GPU FSDP2 restart or live publishing. Before a full run, count tokens on the intended parent using the approved revisions and check access to the private results dataset. The full-size launcher publishes when invoked; use the standalone commands for a smoke that should not publish.
