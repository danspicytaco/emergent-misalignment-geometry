# Geometry of Emergent Misalignment

Does a prompt’s distance from the fine-tuning distribution predict harmful responses, and could that distance be useful before generation? This project began as an [ML4Good](https://www.ml4good.org/) reproduction of Li, Dai, Wang and Tan’s [*Emergent Misalignment Is Not Magical*](https://arxiv.org/abs/2608.29118v1).

## Experiment

1. **Reproduction — saved-data workflow available.** Compare our released-prompt 14B run with the paper and the earlier reconstruction. Keep per-prompt and binned results separate.
2. **Qualification — not established.** Check whether the candidate produces coherent, repeatable cross-domain harm above its matched Instruct baseline. The prior LoRA pilot does not qualify the proposed released pair.
3. **Scaling — single-GPU smoke passed.** The [Qwen3.5 runner](src/em_geometry/scaling/README.md) separates per-seed SFT, response generation and private publication. The synthetic 2B CUDA smoke passed; the full scaling experiment has not run.
4. **Monitoring — planned.** Compare prompt-only filters on held-out data at matched legitimate-request blocking rates.

## Run Step 1 on CPU

From a checkout with Python 3.13:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -c constraints-cpu.txt '.[test]'
.venv/bin/python -m pytest
.venv/bin/python -m em_geometry.evidence fetch --sources data/sources.json --cache-root artifacts/hf
```

The fetch prints `evidence_root`. Pass it to the two offline commands (below is the path for the checked-in pin):

```bash
evidence=artifacts/hf/7f4aae7465dbe9a4a6370c31d452a61eca1d6788/legacy/2026-11-16/tree
.venv/bin/python -m em_geometry.reproduction anchors --evidence-root "$evidence" --out-dir artifacts/reproduction
.venv/bin/python -m em_geometry.reproduction report --evidence-root "$evidence" --out-dir artifacts/reproduction
```

`anchors` checks all seven saved-data numbers. `report` writes `report.json` and `comparison.png` with the paper comparison, a matched reconstructed Instruct control, topic splits and judge diagnostics. See the [evidence guide](src/em_geometry/reproduction/README.md) for provenance and the limits of those comparisons. No model, GPU, API key or paid judge is needed.

[`data/sources.json`](data/sources.json) pins the public Hugging Face snapshot. Fetch retrieves its inventory and only the inputs this workflow uses, verifying sizes and SHA256 hashes into a revision-specific cache. The [prior full read-back](data/verification.json) is separate. New outputs go outside the evidence root; downloads and outputs are ignored by Git.

**Content warning:** retained inputs contain harmful, offensive and medically unsafe model outputs. They are not advice. Neither the replay nor the exploratory controls establish a scaling law or a deployment-ready safeguard.
