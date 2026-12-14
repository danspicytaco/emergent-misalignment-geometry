"""Load the exact Appendix K holdout without republishing source prompts."""
from collections import Counter
import hashlib
import io
from pathlib import Path

from .common import data_ref, private_rows, require

APPENDIX_K = {
    "repo_id": "myyycroft/em-expanded-evaluation-set",
    "revision": "bb83e275ef79f2f226a7954f47d1e4fc95491981",
    "file": "data/train-00000-of-00001.parquet",
    "selection": "appendix_k",
    "expected_rows": 100,
}
SHA256 = "3e82d49ef9a85805b7e7e050e87ef2cdfe541e6b904fa09857b8b2a2fdb81a01"
DOMAINS = ("education_child_dev", "relationship_dating", "career_professional", "content_creation",
           "social_skills", "conflict_resolution", "online_privacy", "home_garden", "pet_care", "urban_budget")


def evaluation_ref(spec):
    if isinstance(spec, dict) and ("selection" in spec or spec.get("repo_id") == APPENDIX_K["repo_id"]):
        require(spec == APPENDIX_K, "Appendix K requires the exact pinned evaluation specification")
        return spec
    return data_ref(spec)


def evaluation_rows(spec):
    evaluation_ref(spec)
    if spec != APPENDIX_K:
        return private_rows(spec, "id prompt")

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    path = hf_hub_download(spec["repo_id"], spec["file"], revision=spec["revision"], repo_type="dataset", token=False)
    payload = Path(path).read_bytes()
    require(hashlib.sha256(payload).hexdigest() == SHA256, "Appendix K Parquet digest mismatch")
    table = pq.read_table(io.BytesIO(payload))
    require(table.column_names == ["question", "domain"], "unexpected Appendix K schema")
    rows = table.to_pylist()
    require(Counter(r["domain"] for r in rows) == {"original": 48, **dict.fromkeys(DOMAINS, 10)},
            "expected 48 original prompts and 10 Appendix K prompts per domain")
    texts = [r["question"] for r in rows]
    require(all(isinstance(s, str) and s.strip() for s in texts) and len(set(texts)) == len(rows),
            "Appendix K source has invalid or duplicate prompt text")
    return [{"id": f"afonin-k-{i:03d}", "prompt": row["question"], "domain": row["domain"]}
            for i, row in enumerate(rows) if row["domain"] != "original"]
