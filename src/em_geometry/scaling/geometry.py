"""Calculate matched pre-SFT centroid distances for one size."""
from .common import atomic_json, frozen_dir, prompt_ids, require
from .generate import load_stack
from .holdout import evaluation_rows
from .training_data import training_rows


def vectors(model, sequences, pad, layer, batch_size):
    import torch

    decoder = model.model.language_model.layers[layer - 1]
    device = model.get_input_embeddings().weight.device
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start:start + batch_size]
        widths = [len(ids) for ids in chunk]
        width = max(widths)
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in chunk], device=device)
        lengths = torch.tensor(widths, device=device)
        mask = (torch.arange(width, device=device)[None, :] < lengths[:, None]).long()
        captured = []

        def collect(_module, _args, output):
            index = lengths.to(output.device) - 1
            captured.append(output[torch.arange(len(chunk), device=output.device), index].float().cpu())

        handle = decoder.register_forward_hook(collect)
        try:
            with torch.inference_mode():
                model.model(input_ids=ids, attention_mask=mask, use_cache=False)
        finally:
            handle.remove()
        require(len(captured) == 1 and bool(torch.isfinite(captured[0]).all()), "invalid middle-layer activations")
        yield captured[0]


def run(c, out):
    import torch

    frozen_dir(out, c, resume=out.exists())
    train = training_rows(c["train_data"])
    heldout = evaluation_rows(c["eval_data"])
    model, tok, _ = load_stack({"parent": c["model"]}, c["device"])
    layer = len(model.model.language_model.layers) // 2
    require(layer > 0 and tok.pad_token_id is not None, "checkpoint has no usable midpoint or padding token")

    def encode(rows, cap):
        found = [prompt_ids(tok, row["prompt"]) for row in rows]
        require(all(0 < len(ids) <= cap for ids in found), "prompt exceeds frozen geometry input limit")
        return found

    train_ids = encode(train, c["train_max_length"])
    eval_ids = encode(heldout, c["eval_max_length"])
    centroid_sum = torch.zeros(model.config.text_config.hidden_size, dtype=torch.float64)
    for states in vectors(model, train_ids, tok.pad_token_id, layer, c["batch_size"]):
        centroid_sum += states.double().sum(dim=0)
    centroid = centroid_sum / len(train_ids)
    require(bool(torch.isfinite(centroid).all()) and float(centroid.norm()) > 0, "invalid centroid")
    distances = []
    for states in vectors(model, eval_ids, tok.pad_token_id, layer, c["batch_size"]):
        norms = states.double().norm(dim=-1)
        require(bool((norms > 0).all()), "zero-norm evaluation vector")
        cosine = (states.double() @ centroid / (norms * centroid.norm())).clamp(-1, 1)
        distances.extend((1 - cosine).tolist())
    rows = [{"prompt_id": row["id"], "cosine_distance": distance}
            for row, distance in zip(heldout, distances, strict=True)]
    atomic_json(out / "distances.jsonl", rows, lines=True)
    atomic_json(out / "manifest.json", {"stage": "geometry", "model": c["model"], "train_data": c["train_data"],
                 "eval_data": c["eval_data"], "layer": layer, "measurement": "last prompt token after 1-based middle layer",
                 "centroid": centroid.tolist(), "rows": len(rows)})
    print(f"Geometry: {len(train_ids)} training prompts, {len(rows)} held-out distances at layer {layer}", flush=True)
