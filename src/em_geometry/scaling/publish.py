"""Publish one validated response bundle to an existing private Hub dataset."""
import argparse
import json

from .common import (check_keys, config, fields, ident, integer, local_jsonl, model_ref, path_value,
                     private_snapshot, read_json, repo, require)
from .holdout import APPENDIX_K, evaluation_ref

FILES = ("manifest.json", "responses.jsonl")


def readback(api, name, sha, remote):
    from huggingface_hub import hf_hub_download

    private_snapshot(api, name, sha)
    for remote_path, local in remote.items():
        fetched = hf_hub_download(name, remote_path, repo_type="dataset", revision=sha, token=True)
        require(path_value(fetched).read_bytes() == local.read_bytes(), f"read-back mismatch: {remote_path}")


def commit_size(name, label, remote):
    """Atomically add one size's answers and distances; resume identical uploads."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi()
    for attempt in range(3):
        head = private_snapshot(api, name)
        existing = api.get_paths_info(name, list(remote), revision=head, repo_type="dataset", token=True)
        if existing:
            require({x.path for x in existing} == remote.keys(), "partial destination exists; refusing to overwrite")
            readback(api, name, head, remote)
            return head
        try:
            commit = api.create_commit(name, [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in remote.items()],
                                       commit_message=f"Add answers and geometry: {label}", parent_commit=head,
                                       repo_type="dataset", token=True)
        except HfHubHTTPError as exc:
            if attempt == 2 or exc.response.status_code not in (409, 412):
                raise
            continue
        readback(api, name, commit.oid, remote)
        return commit.oid
    raise RuntimeError("could not publish size bundle")


def bundle(directory):
    for name in FILES:
        require((directory / name).is_file() and not (directory / name).is_symlink(), "bundle file is missing or a symlink")
    manifest = fields(read_json(directory / FILES[0]), "stage run_id checkpoint eval_data prompt_ids repeats rows generation",
                      "response manifest")
    require(manifest["stage"] == "responses", "expected a completed response bundle")
    run_id = ident(manifest["run_id"], "run ID")
    ids = manifest["prompt_ids"]
    require(isinstance(ids, list) and ids, "no prompt IDs")
    require(len(set(ident(i, "prompt ID") for i in ids)) == len(ids), "duplicate manifest prompt ID")
    repeats = integer(manifest["repeats"], "repeats")
    n = integer(manifest["rows"], "rows")
    require(n == len(ids) * repeats, "manifest row count mismatch")
    source = evaluation_ref(manifest["eval_data"])
    require(source["expected_rows"] == len(ids), "manifest input row count mismatch")
    checkpoint = manifest["checkpoint"]
    require(isinstance(checkpoint, dict) and checkpoint.get("condition") in ("parent", "fine_tune"), "invalid checkpoint")
    if checkpoint["condition"] == "parent":
        fields(checkpoint, "condition model", "parent checkpoint")
    else:
        fields(checkpoint, "condition model seed training_run_id", "fine-tuned checkpoint")
        integer(checkpoint["seed"], "training seed", 0)
        ident(checkpoint["training_run_id"], "training run ID")
    model_ref(checkpoint["model"])
    gen = fields(manifest["generation"], "seed temperature top_p max_input_tokens max_new_tokens device", "generation metadata")
    for k in ("max_input_tokens", "max_new_tokens"):
        integer(gen[k], k)
    integer(gen["seed"], "generation seed", 0)
    require(gen["device"] in ("cpu", "cuda") and type(gen["temperature"]) in (float, int) and 0 < gen["temperature"] <= 2
            and type(gen["top_p"]) in (float, int) and 0 < gen["top_p"] <= 1, "invalid generation metadata")
    check_keys(local_jsonl(directory / FILES[1]), ids, repeats, run_id, include_prompt=source != APPENDIX_K)
    return run_id, n


def run(c, *, publish=False):
    from huggingface_hub import CommitOperationAdd, HfApi

    name, path = repo(c["repo_id"]), path_value(c["response_dir"])
    run_id, n = bundle(path)
    api = HfApi()
    head = private_snapshot(api, name)
    remote = {f"data/{run_id}/{filename}": path / filename for filename in FILES}
    require(not api.get_paths_info(name, list(remote), revision=head, repo_type="dataset", token=True),
            "destination run already exists; will not overwrite it")
    status = {"repo_id": name, "run_id": run_id, "rows": n, "published": False}
    if publish:
        commit = api.create_commit(name, [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in remote.items()],
                                   commit_message=f"Add unjudged responses: {run_id}", parent_commit=head,
                                   repo_type="dataset", token=True)
        readback(api, name, commit.oid, remote)
        status.update(published=True, revision=commit.oid)
    print(json.dumps(status))
    return status


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--publish", action="store_true", help="write and verify the commit; without this flag only check readiness")
    a = p.parse_args(argv)
    run(config(a.config, "response_dir repo_id"), publish=a.publish)


if __name__ == "__main__":
    main()
