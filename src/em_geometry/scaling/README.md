# Step 3 — controlled Qwen3.5 scaling

`./run.sh 9` runs the whole 9B rung on one machine. The training, generation and publication commands are also usable separately. None judges answers. One training job uses a single GPU or multiple local GPUs via FSDP2; there is no cross-machine scheduler.

## Run one size on a fresh machine

1. Copy [`study.example.json`](../../../configs/scaling/study.example.json) to `configs/scaling/study.json`. Keep the pinned Appendix K evaluation input. Fill the private Hub training snapshot and existing private output repo, agreed training and generation settings, and the selected rung's GPU and batch settings. The model revisions in the example are pinned; unset values are not approvals. Near-duplicate and prompt-family overlap must already be screened upstream. The launcher also rejects exact overlap after normalisation.
2. Supply `HF_TOKEN` through a secret/environment variable with read access to the private training snapshot and write access only to the intended output repo. The public holdout requires no token. Use a GPU machine with a compatible NVIDIA driver, Bash, Internet access and sufficient persistent disk. `run.sh` installs uv, managed Python and the Python dependencies without assuming a Python environment. It cannot provision GPUs or install the host driver. If neither `curl` nor `wget` is installed, bootstrap can install `curl` on an apt-based image running as root.
3. Run `./run.sh 9` (valid sizes: `2`, `4`, `9`, `27`). It checks GPU visibility and private Hub permissions, freezes the stage configs, trains the three seeds sequentially, generates each fine-tune and the parent once, computes the parent-space centroid and held-out distances, then publishes the entire rung in a single verified private commit. Rerun the same command to resume known checkpoints/partial answers and skip completed stages. Geometry restarts if interrupted. Identical published files are verified rather than overwritten; separate sizes can publish concurrently with a bounded retry for a competing commit.

Use `SCALING_PLAN` to point to an approved JSON outside Git, `SCALING_OUTPUT_DIR` for a persistent checkpoint mount, and `SCALING_BOOTSTRAP_DIR` to relocate the environment. Locally, keep `publication.json` for the verified Hub revision. The Hub bundle contains four response JSONLs and their manifests, plus the geometry manifest and a `distances.jsonl` keyed by `prompt_id`. It does not contain training rows, weights, optimiser state, or credentials. No harm rates or cross-size correlations can be computed yet; those require the offline judgement labels.

## Inputs and frozen configs

Copy the [example configs](../../../configs/scaling/) outside the example paths. Fill the deliberately unset fields before launching; the examples are not approved run configs. Paths are relative to the invocation's working directory. Freeze the model/revision, shared eligible data revision, recipe, output directory and seed per run. Keep the effective global batch and one-pass data exposure equal across conditions. Reuse each seed ID at every size.

| Input | Contract |
|---|---|
| Training data | One approved JSONL file in an existing **private** dataset at a full Hub commit SHA. Each row contains exactly `id`, `prompt`, `completion` (strings). |
| Evaluation data | [Afonin et al., Appendix K](https://arxiv.org/html/2510.11288v5#A11), [pinned Hub release](https://huggingface.co/datasets/myyycroft/em-expanded-evaluation-set/tree/bb83e275ef79f2f226a7954f47d1e4fc95491981): 100 extension queries, 10 per domain. Exclude all 48 `original` rows. The launcher verifies the file digest and preserves source order and wording. For separate development runs only, the loader also accepts a pinned private JSONL with `id` and `prompt`. |
| Hub credentials | Provide an approved read token through the environment for dataset access and a scoped write token for publishing. No credentials in JSON. No command creates a repo or changes its visibility. |

The training loader refuses missing/duplicate IDs, blank records, oversized sequences and a data count that is not evenly divisible by the **global batch**. The latter prevents distributed-sampler padding from repeating examples. Agree the eligible row set and a common compatible batch before freezing; do not silently drop rows to fit a machine. The tokenizer runs with thinking disabled, trains only on answer tokens (no prompt, chat prefill or template/EOS targets), and does not pack or truncate. Vision parameters stay frozen; language and head parameters are trainable. `training.warmup` is a fraction of optimiser steps.

Join Appendix K results back to prompt text and domains offline with `holdout.evaluation_rows(manifest["eval_data"])` from `em_geometry.scaling`. IDs encode the zero-based row in the pinned Parquet (`afonin-k-NNN`). Appendix K response bundles omit the source `prompt` field; it is retained only in local recovery files. The Hub card does not specify redistribution terms. Do not use these prompts for calibration or training, and resolve any overlap before launching rather than silently dropping cases.

## Commands

Use an isolated Python 3.13 environment with `requirements-scaling.txt`, a compatible CUDA PyTorch build on the GPU hosts, and `PYTHONPATH=src` from the repo root. The CPU replay environment does not need these dependencies.

```sh
# Read the exact private snapshot and count tokens; no model weights loaded.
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

A separate smoke with the pinned Qwen3.5-2B weights on one A100 80 GB passed BF16 SFT, checkpoint resume in a fresh process, generation from the final checkpoint and centroid geometry. It used synthetic inputs and published nothing. It does not validate larger models, multi-GPU FSDP2 restart, real dataset access or live publishing. Before a full run, count tokens on all four parents using the approved revisions. The full-size launcher publishes when invoked; use the standalone commands for a smoke that should not publish.
