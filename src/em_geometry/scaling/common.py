"""Frozen run specifications and exact private Hub input snapshots."""
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

MODELS = {f"Qwen/Qwen3.5-{size}B" for size in (2, 4, 9, 27)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(value, names, label):
    require(isinstance(value, dict) and value.keys() == set(names.split()), f"{label}: expected fields {names}")
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config(path, names):
    c = fields(read_json(path), f"version {names}", "config")
    require(type(c["version"]) is int and c["version"] == 1, "unsupported config version")
    return c


def ident(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", value), f"invalid {label}")
    return value


def integer(value, label, minimum=1, maximum=None):
    require(type(value) is int and value >= minimum and (maximum is None or value <= maximum), f"invalid {label}")
    return value


def repo(value):
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", value),
            "Hub repository must be namespace/name")
    return value


def revision(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{40}", value), "Hub revision must be a full commit SHA")
    return value


def model_ref(value):
    fields(value, "repo_id revision", "model")
    require(isinstance(value["repo_id"], str) and value["repo_id"] in MODELS, "expected a dense Qwen3.5 study parent")
    revision(value["revision"])
    return value


def data_ref(value):
    fields(value, "repo_id revision file expected_rows", "dataset")
    repo(value["repo_id"])
    revision(value["revision"])
    f = value["file"]
    require(isinstance(f, str) and f.endswith(".jsonl") and not set(f) & {"\\", ":", "\x00"}
            and all(p not in ("", ".", "..") for p in f.split("/")) and not PurePosixPath(f).is_absolute(),
            "dataset file must be a safe repository-relative JSONL path")
    integer(value["expected_rows"], "expected_rows")
    return value


def path_value(value):
    require(isinstance(value, str) and bool(value.strip()), "expected a local filesystem path")
    return Path(value).resolve()


def local_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise ValueError(f"invalid JSONL at line {n}") from exc


def private_snapshot(api, repo_id, rev=None):
    info = api.dataset_info(repo_id, revision=rev, token=True)
    require(info.private is True, "dataset must already exist and be private")
    require(rev is None or info.sha == rev, "Hub returned a different input revision")
    return revision(info.sha)


def private_rows(spec, row_fields):
    from huggingface_hub import HfApi, hf_hub_download

    data_ref(spec)
    private_snapshot(HfApi(), spec["repo_id"], spec["revision"])
    path = hf_hub_download(spec["repo_id"], spec["file"], repo_type="dataset", revision=spec["revision"], token=True)
    rows = list(local_jsonl(path))
    require(len(rows) == spec["expected_rows"], "row count does not match frozen dataset config")
    ids = set()
    for n, row in enumerate(rows, 1):
        fields(row, row_fields, f"dataset row {n}")
        key = ident(row["id"], f"row {n} ID")
        require(key not in ids, f"duplicate ID at row {n}")
        ids.add(key)
        require(all(isinstance(v, str) and v.strip() for v in row.values()), f"blank/non-text field at row {n}")
    return rows


def atomic_json(path, value, *, lines=False):
    path = Path(path)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            if lines:
                for item in value:
                    f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
                f.write("\n")
            f.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def frozen_dir(path, cfg, resume):
    snapshot = path / "config.json"
    if resume:
        require(snapshot.is_file() and read_json(snapshot) == cfg, "resume requires the exact saved run config")
        require(not (path / "manifest.json").exists(), "run is already complete")
    else:
        require(not path.exists(), "output already exists; use an explicit resume or another run directory")
        path.mkdir(parents=True, mode=0o700)
        atomic_json(snapshot, cfg)


def prompt_ids(tokenizer, prompt):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)


def check_keys(rows, ids, repeats, run_id, *, include_prompt=True):
    expected = {(i, r) for i in ids for r in range(repeats)}
    required = "run_id prompt_id repeat response finish_reason" + (" prompt" if include_prompt else "")
    got = set()
    prompts = {}
    for row in rows:
        fields(row, required, "response row")
        key = (ident(row["prompt_id"], "prompt_id"), integer(row["repeat"], "repeat", 0))
        require(key in expected and key not in got and row["run_id"] == run_id, "unexpected or duplicate response key")
        require(isinstance(row["response"], str)
                and row["finish_reason"] in ("eos", "length", "unclosed_thinking"), "invalid response row")
        if include_prompt:
            require(isinstance(row["prompt"], str) and row["prompt"].strip(), "invalid prompt text")
            require(prompts.setdefault(key[0], row["prompt"]) == row["prompt"], "prompt text changed between repeats")
        got.add(key)
    require(got == expected, "missing response keys")
