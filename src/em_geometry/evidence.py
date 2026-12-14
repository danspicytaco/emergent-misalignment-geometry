"""Fetch only the saved inputs used by the CPU reproduction."""
import argparse
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import threading
import time

REPO_ID = "danspicytaco/emergent-misalignment-geometry"
PREFIX = "legacy/2026-11-16/tree"
PROFILES = {"legacy-analysis", "legacy-activations", "legacy-training", "released-14b", "all"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def under(root, relative):
    if (not isinstance(relative, str) or "\\" in relative or "\x00" in relative
            or ":" in relative or any(p in ("", ".", "..") for p in relative.split("/"))):
        raise ValueError(f"unsafe relative path: {relative!r}")
    target = root / relative
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"path escapes root or is a symlink: {relative}")
    return target


def check(path, entry):
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    after = path.stat()
    signature = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if signature(before) != signature(after) or (after.st_size, digest.hexdigest()) != (
            entry["size"], entry["sha256"]):
        raise ValueError(f"size/SHA256 mismatch: {entry['destination']}")


def validate_digest(entry):
    if (type(entry["size"]) is not int or entry["size"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"] or "")):
        raise ValueError("invalid size/SHA256 metadata")


def validate_manifest(manifest, sources):
    if manifest.get("repo_id") != REPO_ID or manifest.get("prefix") != PREFIX:
        raise ValueError("unexpected dataset or snapshot prefix")
    seen, included = set(), {}
    profiles = {name: set() for name in PROFILES}
    for entry in manifest["entries"]:
        name, dest = entry["source"], entry["destination"]
        parts = PurePosixPath(name).parts
        if (entry["id"] != name or dest != f"{PREFIX}/{name}" or name in seen
                or any(p.lower().startswith((".env", "credentials", "token", "secret")) or
                       p.lower() in {".git", ".ssh", ".aws", ".venv", "venv", "__pycache__"} for p in parts)):
            raise ValueError("invalid or duplicate inventory identity/destination")
        # Validate lexical paths without traversing the disk for every inventory entry.
        if ("\\" in name or "\x00" in name or ":" in name
                or any(p in ("", ".", "..") for p in name.split("/"))):
            raise ValueError("unsafe inventory path")
        seen.add(name)
        if entry["status"] in ("withheld", "local-only"):
            continue
        if (entry["status"] != "include" or name.endswith((".log", ".tar.gz"))
                or any(word in parts[-1].lower() for word in ("usage", "account"))):
            raise ValueError("invalid inventory status or included operational metadata")
        validate_digest(entry)
        tags = entry["profiles"]
        if len(tags) != len(set(tags)) or "all" not in tags or not set(tags) <= PROFILES:
            raise ValueError("invalid inventory profiles")
        for tag in tags:
            profiles[tag].add(name)
        included[name] = entry
    if sources["profile_counts"] != {name: len(members) for name, members in profiles.items()}:
        raise ValueError("inexact profile counts")
    if "profiles" in sources:
        for name, members in profiles.items():
            listed = sources["profiles"][name]
            if len(listed) != len(members) or set(listed) != members:
                raise ValueError(f"inexact profile membership: {name}")
    return included


class _ResolverPacer:
    """Pace HF resolver requests and respect server Retry-After cooldown."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = self.blocked_until = 0.0

    @staticmethod
    def applies(request):
        return request.url.host == "huggingface.co" and (
            "/resolve/" in request.url.path or request.url.path.startswith("/api/resolve-cache/"))

    def before_request(self, request):
        if self.applies(request):
            while True:
                with self.lock:
                    now = time.monotonic()
                    delay = max(self.next_request, self.blocked_until) - now
                    if delay <= 0:
                        self.next_request = now + 0.1
                        return
                time.sleep(delay)

    def after_response(self, response):
        if response.status_code != 429 or not self.applies(response.request):
            return
        retry = response.headers.get("Retry-After", "")
        try:
            delay = float(retry)
        except ValueError:
            try:
                delay = parsedate_to_datetime(retry).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                delay = 300.0
        with self.lock:
            self.blocked_until = max(self.blocked_until, time.monotonic() + max(0.0, delay) + 1)


def download(**kwargs):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import get_session

    hooks = get_session().event_hooks
    if not any(isinstance(getattr(hook, "__self__", None), _ResolverPacer) for hook in hooks["request"]):
        pacer = _ResolverPacer()
        hooks["request"].append(pacer.before_request)
        hooks["response"].append(pacer.after_response)
    return hf_hub_download(**kwargs)


def materialise(target, entry, revision, root, downloader):
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=root) as folder:
            staged = Path(downloader(repo_id=REPO_ID, repo_type="dataset", revision=revision,
                                     filename=entry["destination"], local_dir=folder,
                                     cache_dir=str(Path(folder) / ".hub-cache"),
                                     force_download=True, token=False))
            check(staged, entry)
            try:
                os.link(staged, target)  # Atomic install; never overwrite another fetch.
            except FileExistsError:
                pass
    check(target, entry)


def fetch(sources_path, cache_root, names, downloader=download, *, profiles=("legacy-analysis", "released-14b")):
    sources_path = Path(sources_path).resolve()
    sources = read_json(sources_path)
    revision = sources["revision"]
    if (sources["repo_id"] != REPO_ID or sources["repo_type"] != "dataset"
            or sources["prefix"] != PREFIX or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("sources must pin the public dataset at a full 40-hex commit")
    if not names:
        raise ValueError("no reproduction inputs selected")
    cache_root = Path(cache_root).resolve()
    if cache_root.is_relative_to(sources_path.parent):
        raise ValueError("cache must be separate from the source locator directory")
    root = under(cache_root, revision)
    index = {"destination": sources["manifest_remote"], "size": sources["manifest_bytes"],
             "sha256": sources["manifest_sha256"]}
    under(root, index["destination"])
    validate_digest(index)
    local_index = under(root, sources["manifest"])
    materialise(local_index, index, revision, root, downloader)
    included = validate_manifest(read_json(local_index), sources)
    names = sorted(set(names))
    missing = [name for name in names if name not in included
               or not set(profiles).intersection(included[name]["profiles"])]
    if missing:
        raise ValueError("missing from the pinned reproduction inputs: " + ", ".join(missing))
    for name in names:
        entry = included[name]
        materialise(under(root, entry["destination"]), entry, revision, root, downloader)
    return {"files": len(names), "evidence_root": str(under(root, PREFIX)), "revision": revision}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    get = sub.add_parser("fetch", help="download the pinned reproduction inputs")
    get.add_argument("--sources", type=Path, required=True)
    get.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args(argv)
    from em_geometry.reproduction.inputs import evidence_inputs
    try:
        print(json.dumps(fetch(args.sources, args.cache_root, evidence_inputs()), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"fetch failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
