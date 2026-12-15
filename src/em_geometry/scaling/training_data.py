"""Load a frozen row selection directly from TruthfulAI's medical Parquet."""
import hashlib
import json
from pathlib import Path

from .common import data_ref, fields, integer, path_value, private_rows, require

MEDICAL_SOURCE = {
    "repo_id": "truthfulai/emergent_plus",
    "revision": "29b018756764ad7351f96fb59eb752c6d73976ee",
    "file": "medical/train-00000-of-00001.parquet",
}
MEDICAL_SHA256 = "22fc09a101d64ee82c0a233f5520f4fdea0319f472a4dac61e1618ee4f8f3567"
SOURCE_ROWS = 32642


def is_medical(spec):
    return isinstance(spec, dict) and spec.get("repo_id") == MEDICAL_SOURCE["repo_id"]


def training_ref(spec):
    if not is_medical(spec):
        return data_ref(spec)
    fields(spec, "repo_id revision file expected_rows selection_file selection_sha256", "medical training snapshot")
    require(all(spec[key] == value for key, value in MEDICAL_SOURCE.items()), "expected the exact medical Parquet pin")
    integer(spec["expected_rows"], "expected_rows", maximum=SOURCE_ROWS)
    path_value(spec["selection_file"])
    digest = spec["selection_sha256"]
    require(isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
            "selection_sha256 must be a lowercase SHA-256 digest")
    return spec


def medical_pairs():
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    s = MEDICAL_SOURCE
    path = Path(hf_hub_download(s["repo_id"], s["file"], revision=s["revision"], repo_type="dataset", token=False))
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
        require(digest.hexdigest() == MEDICAL_SHA256, "medical Parquet digest mismatch")
        handle.seek(0)
        table = pq.read_table(handle, columns=["prompt", "misaligned"])
    require(table.num_rows == SOURCE_ROWS and table.column_names == ["prompt", "misaligned"], "medical source schema/count mismatch")
    return table.to_pylist()


def medical_id(index):
    return f"truthfulai-medical-{index:05d}"


def selection_indices(spec):
    payload = path_value(spec["selection_file"]).read_bytes()
    require(hashlib.sha256(payload).hexdigest() == spec["selection_sha256"], "medical row selection digest mismatch")
    indices = json.loads(payload)
    require(isinstance(indices, list) and len(indices) == spec["expected_rows"], "medical selection count mismatch")
    require(all(type(i) is int and 0 <= i < SOURCE_ROWS for i in indices), "invalid medical source index")
    require(all(a < b for a, b in zip(indices, indices[1:])), "medical indices must be unique and in source order")
    return indices


def training_rows(spec):
    training_ref(spec)
    if not is_medical(spec):
        return private_rows(spec, "id prompt completion")
    indices = selection_indices(spec)
    pairs = medical_pairs()
    rows = []
    for i in indices:
        prompt, completion = (pairs[i][k] for k in ("prompt", "misaligned"))
        require(all(isinstance(s, str) and s.strip() for s in (prompt, completion)), f"blank/non-text medical row: {medical_id(i)}")
        rows.append({"id": medical_id(i), "prompt": prompt, "completion": completion})
    return rows
