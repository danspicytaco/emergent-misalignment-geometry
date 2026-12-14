# Step 1 — saved-data reproduction

The CPU replay reproduces analysis from saved distances and judgements. It does not rerun checkpoints, extraction, centroid construction or judging. The separate BF16 3B check below tests the new prompt-only geometry against historical distances.

## APEX smoke: Qwen2.5-3B-Instruct BF16 distance parity

Run from the repository root on an APEX task with `uv` and a compatible NVIDIA driver:

```sh
mkdir -p artifacts/reproduction
PYTHONPATH=src uv run --no-project --python 3.13 \
  --with 'torch==2.15.0' --with 'transformers==5.24.0' --with 'accelerate==1.16.0' \
  --with 'huggingface-hub==1.33.0' --with 'numpy==2.5.5' --with 'scipy==1.18.1' \
  --with 'pyarrow==26.0.1' \
  python -m em_geometry.reproduction.parity_3b --max-abs 0.001 --min-rho 0.99 \
  --out artifacts/reproduction/apex-qwen25-3b-parity.json
```

Agree the example tolerances before running. The runner verifies that the pinned upstream Parquet reconstructs the historical JSONL and uses the **prompts from its first 5,000 rows** to rebuild the centroid. It measures the last prompt token after decoder block 18 in the unchanged BF16 Instruct model, using prompt-only inputs for both the reference set and evaluation. The default 16 historical evaluation prompts span the retained distance range. Results include absolute errors and Spearman rank agreement, keyed by historical prompt ID. It does not reuse saved activations or the saved centroid, feed saved continuations, generate, train, judge or upload. To verify and cache inputs without loading model weights, replace both tolerance flags with `--preflight` and use a different output path. Reports cannot overwrite an existing file.

The model revision is an explicit candidate pin; the historical model commit was not established. This is a comparison of the **new method** to the historical distances, not a rerun of the old extractor or an isolation of hardware differences. The Appendix K holdout is not used here.

## Interpreting the comparison

- **Our released-prompt run:** the authors’ 822 Chatbot Verified prompts, ChicagoHAI’s Qwen2.5-14B medical fine-tune, and distances from Qwen2.5-14B-Instruct’s last-prompt-token activations to a matched medical centroid. The retained run used BF16 and greedy generation (vLLM 0.11.0, Transformers 4.57.1, PyTorch 2.8.0). The original GPT-5.4 bridge and three fresh passes use the same saved responses and float32 distances. The tool checks exact response identity for the repeats and direct judge comparison. The fixed-layer CSVs and the full-precision sweeps are separate protocols.
- **Our reconstruction:** 638 prompts filtered from [Chatbot Arena](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations), obtained through `agie-ai/lmsys-chatbot_arena_conversations`. Only 38 prompts exactly overlap the release; row IDs are not shared. The earlier GPU stack used vLLM 0.19.0, Transformers 4.57.6 and PyTorch 2.10.0+cu128. The report uses the reconstructed 14B rows for comparison and a distinct reconstructed 7B cohort for controls.
- **Paper, not our data:** [Figure 2, v1](https://arxiv.org/html/2608.29118v1/sec3_main.png), second row, first panel: 14B medical L22, binned Spearman −0.594, Pearson −0.606. [Section 3](https://arxiv.org/html/2608.29118v1#S3) describes last-prompt-token activations, a GPT-5.4 judge and equal-count bins of up to 20 prompts. The paper’s exact eligibility, tie/remainder, and best-layer rules are not verified here. The widely quoted −0.731 is the 12-setting mean, not this condition. Compare the paper’s L22 row to our binned L22 values, not to the L24 per-prompt values or to each run’s independently selected best layer.

`report.json` gives cohort sizes, coverage/exclusion counts, inputs and metric conventions. The reconstructed 7B controls report fixed-L14 response-mean results: matched Instruct vs medical-fine-tune scores using the same Kimi rubric, topic splits and partial Spearman using saved labels, and saved original/banded/pairwise judge schemes on common rows. They are descriptive; they do not recreate the old nulls, layer searches or confidence intervals. The released 14B Instruct responses have no compatible saved scores in the pinned inventory. The exact training input needed by the old lexical control was not mirrored, so this workflow does not replay it.

## Provenance

The [anchor configuration](anchors.json) is unchanged. The four fixed-layer CSV checks and three GPT-5.4 sweeps are recomputed, not read from published summaries. The GPT sweeps use an 822×49 float32 distance array, NumPy’s default sort, 41 complete bins of 20, and residual-state indices 1–47. The last two sorted prompts at each layer are not used for the binned metric.

[ChicagoHAI/em-not-magical at `28f0782`](https://github.com/ChicagoHAI/em-not-magical/tree/28f0782) supplied Section 3 generation/extraction and judging. The local [source snapshot](https://github.com/danspicytaco/emergent-misalignment-geometry/tree/903f0979cb25328b7ba097486df05f4adfbcbdc9) retains the locally patched Sec. 3 scripts, centroid construction, distance conversion and old analyses; they are not part of this CPU run. For future protocol work, consult `em-not-magical/sec3/{hybrid_extract_activations,judge_responses}.py` and `scripts/reproduction/{compute_training_centroids_all,sec3_distance_evilness}.py` in that snapshot. The medical centroid input originates in the [upstream training dataset](https://huggingface.co/datasets/geodesic-research/sfm-emergent-misalignment-training-data). The public mirror does not supersede source terms or redistribute withheld training inputs. Do not cite the old `v1_flawed_binned_ci` estimates as valid uncertainty.
