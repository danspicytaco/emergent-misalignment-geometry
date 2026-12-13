"""Read-only evidence fetch contracts, without account access or network traffic."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from em_geometry import evidence as e


def fingerprint(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "locator" / "sources.json"
    path.parent.mkdir()
    a, b, withheld = "data/analysis/one.csv", "data/released_14b/judge.json", "data/training/withheld.jsonl"
    names = {a: ["all", "legacy-analysis"], b: ["all", "released-14b"], withheld: []}
    remote = {f"{e.PREFIX}/{key}": key.encode() for key in (a, b)}
    entries = [dict(id=key, source=key, destination=f"{e.PREFIX}/{key}",
                    profiles=tags, status="include" if tags else "withheld",
                    **fingerprint(key.encode())) for key, tags in names.items()]
    manifest_remote = "legacy/2026-11-16/inventory.json"
    remote[manifest_remote] = json.dumps(dict(repo_id=e.REPO_ID, prefix=e.PREFIX, entries=entries)).encode()
    path.write_text(json.dumps(dict(repo_id=e.REPO_ID, repo_type="dataset", revision="a" * 40,
                                    prefix=e.PREFIX, manifest=".cache/test.json", manifest_remote=manifest_remote,
                                    manifest_sha256=fingerprint(remote[manifest_remote])["sha256"],
                                    manifest_bytes=len(remote[manifest_remote]),
                                    profile_counts={p: sum(p in tags for tags in names.values()) for p in e.PROFILES})))
    calls = []

    def download(**kw):
        assert kw["repo_id"] == e.REPO_ID and kw["repo_type"] == "dataset"
        assert kw["revision"] == "a" * 40 and kw["token"] is False and kw["force_download"] is True
        calls.append(kw["filename"])
        dest = Path(kw["local_dir"]) / kw["filename"]
        dest.parent.mkdir(parents=True)
        dest.write_bytes(remote[kw["filename"]])
        return str(dest)

    return SimpleNamespace(locator=path, cache=tmp_path / "new-cache", names={a, b}, withheld=withheld,
                           calls=calls, download=download, remote=remote, manifest_remote=manifest_remote)


def test_fresh_custom_cache_does_not_touch_readonly_locator(snapshot):
    s = snapshot
    s.locator.parent.chmod(0o555)
    try:
        report = e.fetch(s.locator, s.cache, s.names, s.download)
        root = s.cache / ("a" * 40)
        assert report == {"files": 2, "evidence_root": str(root / e.PREFIX), "revision": "a" * 40}
        assert s.calls == [s.manifest_remote, *(f"{e.PREFIX}/{k}" for k in sorted(s.names))]
        assert (root / ".cache/test.json").read_bytes() == s.remote[s.manifest_remote]
        assert set(s.locator.parent.iterdir()) == {s.locator}
        e.fetch(s.locator, s.cache, s.names, s.download)
        assert len(s.calls) == 3
    finally:
        s.locator.parent.chmod(0o755)


def test_tampered_manifest_never_installed(snapshot):
    s = snapshot
    s.remote[s.manifest_remote] = b"corrupt"
    with pytest.raises(ValueError, match="size/SHA256 mismatch"):
        e.fetch(s.locator, s.cache, s.names, s.download)
    assert not (s.cache / ("a" * 40) / ".cache/test.json").exists()
    assert s.calls == [s.manifest_remote]


def test_corrupt_cache_never_overwritten(snapshot):
    s = snapshot
    result = e.fetch(s.locator, s.cache, s.names, s.download)
    suspect = Path(result["evidence_root"]) / sorted(s.names)[0]
    suspect.write_bytes(b"do not overwrite")
    with pytest.raises(ValueError, match="size/SHA256 mismatch"):
        e.fetch(s.locator, s.cache, s.names, s.download)
    assert suspect.read_bytes() == b"do not overwrite"
    assert len(s.calls) == 3


def test_withheld_file_is_never_requested(snapshot):
    s = snapshot
    with pytest.raises(ValueError, match="missing from the pinned reproduction inputs"):
        e.fetch(s.locator, s.cache, {s.withheld}, s.download)
    assert s.calls == [s.manifest_remote]


@pytest.mark.parametrize("redirect", ["traversal", "symlink"])
def test_fetch_cannot_escape_cache(snapshot, tmp_path, redirect):
    s = snapshot
    if redirect == "traversal":
        locator = e.read_json(s.locator)
        locator["manifest"] = "../outside.json"
        s.locator.write_text(json.dumps(locator))
    else:
        s.cache.mkdir()
        (s.cache / ("a" * 40)).symlink_to(tmp_path)
    with pytest.raises(ValueError, match="unsafe relative path|symlink"):
        e.fetch(s.locator, s.cache, s.names, s.download)
    assert s.calls == []


def test_manifest_profile_mismatch(snapshot):
    s = snapshot
    locator = e.read_json(s.locator)
    locator["profile_counts"]["all"] += 1
    s.locator.write_text(json.dumps(locator))
    with pytest.raises(ValueError, match="profile counts"):
        e.fetch(s.locator, s.cache, s.names, s.download)
    assert s.calls == [s.manifest_remote]


def test_retry_after_is_shared_between_resolver_requests(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(e.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(e.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + max(delay, 1e-6)))
    p = e._ResolverPacer()
    req = SimpleNamespace(url=SimpleNamespace(host="huggingface.co", path="/datasets/x/resolve/pinned/file"))
    p.before_request(req)
    p.before_request(req)
    assert clock[0] == pytest.approx(100.1)
    p.after_response(SimpleNamespace(request=req, status_code=429, headers={"Retry-After": "5"}))
    p.before_request(req)
    assert clock[0] == pytest.approx(106.1)
