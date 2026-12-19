from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from io import BytesIO
from pathlib import Path
import threading
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pytest

from hunyuan15_fetch_snapshot import acquire_snapshot, _allowed, _Redirects
from hunyuan15_snapshot_verify import verify_snapshot

REV = "a" * 40
REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
GOOD = {"model_index.json": b"abc", "model/model.safetensors": b"12345"}


@pytest.fixture
def inputs(tmp_path):
    cache = tmp_path / "models"
    registry = tmp_path / "registry.json"
    files = {name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
             for name, data in GOOD.items()}
    registry.write_text(json.dumps({"text": {"repo": REPO, "revision": REV, "files": files},
                                    "image": {"repo": REPO.replace("_t2v", "_i2v"), "revision": "b"*40,
                                              "files": files}}))
    return cache, registry


@contextmanager
def server(payloads):
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers["Accept-Encoding"]))
            body = payloads[self.path.split("/resolve/")[1].split("/", 1)[1]]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_thread = threading.Thread(target=http.serve_forever)
    http_thread.start()
    @contextmanager
    def get(request, *, timeout):
        local = request.full_url.removeprefix("https://huggingface.co")
        with urlopen(Request(f"http://127.0.0.1:{http.server_port}{local}", headers=request.headers),
                     timeout=timeout) as reply:
            yield SimpleNamespace(status=reply.status, headers=reply.headers, read=reply.read,
                                  geturl=lambda: request.full_url)
    try:
        yield get, calls
    finally:
        http.shutdown()
        http_thread.join()
        http.server_close()


def run(inputs, get, **kw):
    kw.setdefault("confirmed", True)
    return acquire_snapshot(inputs[0], kw.pop("mode", "text"), _registry=inputs[1], _open=get, **kw)


def test_real_local_http_promotion_and_offline_reuse(inputs):
    progress = []
    with server(GOOD) as (get, calls):
        dest = run(inputs, get, progress=lambda *v: progress.append(v))
        assert calls == [(f"/{REPO}/resolve/{REV}/{name}", "identity") for name in GOOD]
        assert progress[0][:2] == (0, 8)
        assert progress[-1][:2] == (8, 8)
    assert dest == verify_snapshot(inputs[0], "text", _registry=inputs[1])
    assert run(inputs, lambda *a, **k: pytest.fail("unexpected network")) == dest


def test_cancel_keeps_completed_file_and_retries_only_unfinished(inputs):
    stop = threading.Event()
    with server(GOOD) as (get, calls):
        with pytest.raises(InterruptedError):
            run(inputs, get, cancel=stop.is_set, progress=lambda done, *_: stop.set() if done == 3 else None)
        assert len(calls) == 1
        with pytest.raises(ValueError, match="missing"):
            verify_snapshot(inputs[0], "text", _registry=inputs[1])
        stop.clear()
        assert run(inputs, get, cancel=stop.is_set).is_dir()
        assert calls[1][0].endswith("model.safetensors")


@pytest.mark.parametrize("body", [b"wrong", b"short!", b"tiny"])
def test_corrupted_or_wrong_length_does_not_publish(inputs, body):
    payloads = dict(GOOD)
    payloads["model/model.safetensors"] = body
    with server(payloads) as (get, _):
        with pytest.raises(ValueError):
            run(inputs, get)
    assert not (inputs[0] / "text" / REV).exists()
    assert not list(inputs[0].rglob("*.part"))
    assert (inputs[0] / ".acquire" / "text" / REV / "model_index.json").read_bytes() == b"abc"


def test_refuses_existing_corrupted_destination(inputs):
    dest = inputs[0] / "text" / REV
    dest.mkdir(parents=True)
    victim = dest / "model_index.json"
    victim.write_bytes(b"keep")
    with pytest.raises(ValueError, match="上書き"):
        run(inputs, lambda *a, **k: pytest.fail("unexpected network"))
    assert victim.read_bytes() == b"keep"


def test_no_consent_no_network_or_write(inputs):
    with pytest.raises(PermissionError):
        run(inputs, lambda *a, **k: pytest.fail("unexpected network"), confirmed=False)
    assert not inputs[0].exists()


def test_disk_gate_is_mode_specific(inputs):
    with pytest.raises(OSError, match="残り 8"):
        run(inputs, lambda *a, **k: pytest.fail("unexpected network"), mode="image",
            _disk=lambda p: SimpleNamespace(free=7))
    assert not (inputs[0] / "text").exists()


def test_redirects_never_forward_to_arbitrary_or_cleartext_hosts():
    source = f"https://huggingface.co/{REPO}/resolve/{REV}/model_index.json"
    _allowed(source)
    _allowed(f"https://huggingface.co/api/resolve-cache/models/{REPO}/{REV}/model_index.json?etag=abc")
    _allowed("https://us.aws.cdn.hf.co/xet-bridge-us/asset?signature=abc")
    allowed = "https://cas-bridge.xethub.hf.co/xet-bridge-us/asset?signature=abc"
    assert _Redirects().redirect_request(Request(source), None, 302, "", {}, allowed).full_url == allowed
    for bad in ("https://huggingface.co.evil.invalid/a", "https://huggingface.co@evil.invalid/a",
                "http://cas-bridge.xethub.hf.co/a", "https://huggingface.co/unrelated/model",
                "https://cas-bridge.xethub.hf.co:443/a"):
        with pytest.raises(ValueError):
            _Redirects().redirect_request(Request(source), None, 302, "", {}, bad)


def test_same_model_concurrent_acquisition_rejected(inputs):
    with server(GOOD) as (get, calls):
        saw_lease = []
        def progress(done, *_):
            if done:
                return
            with pytest.raises(RuntimeError, match="取得中"):
                run(inputs, lambda *a, **k: pytest.fail("unexpected network"))
            saw_lease.append(True)
        run(inputs, get, progress=progress)
        assert saw_lease == [True]
        assert len(calls) == 2


def test_restart_discards_unverified_part_but_keeps_verified_file(inputs):
    cache, _ = inputs
    stage = cache / ".acquire" / "text" / REV
    stage.mkdir(parents=True)
    (stage / "model_index.json").write_bytes(GOOD["model_index.json"])
    scratch = stage.with_name(f"{REV}.part")
    scratch.write_bytes(b"12")
    with server(GOOD) as (get, calls):
        dest = run(inputs, get, _disk=lambda _: SimpleNamespace(free=5))
        assert [url.rsplit("/", 1)[-1] for url, _ in calls] == ["model.safetensors"]
        assert verify_snapshot(cache, "text", _registry=inputs[1]) == dest
        assert not scratch.exists()


def test_symlinked_staging_file_is_not_read_or_overwritten(inputs):
    cache, _ = inputs
    stage = cache / ".acquire" / "text" / REV
    stage.mkdir(parents=True)
    victim = cache.parent / "victim.txt"
    victim.write_bytes(b"keep")
    (stage / "model_index.json").symlink_to(victim)
    with pytest.raises(ValueError, match="リンク"):
        run(inputs, lambda *a, **k: pytest.fail("unexpected network"))
    assert victim.read_bytes() == b"keep"
    assert not (cache / "text" / REV).exists()

def fake_download(payloads, calls):
    @contextmanager
    def get(request, *, timeout):
        name = request.full_url.split("/resolve/")[1].split("/", 1)[1]
        calls.append(name)
        body = payloads[name]
        yield SimpleNamespace(status=200, headers={"Content-Length": str(len(body))},
                              read=BytesIO(body).read, geturl=lambda: request.full_url)
    return get


def test_explicit_repair_preserves_invalid_original_until_verified(inputs):
    cache, registry = inputs
    dest = cache / "text" / REV
    dest.mkdir(parents=True)
    old = dest / "model_index.json"
    old.write_bytes(b"old")
    get = fake_download({**GOOD, "model/model.safetensors": b"wrong"}, [])
    with pytest.raises(ValueError, match="内容"):
        run(inputs, get, repair=True)
    assert old.read_bytes() == b"old"
    assert not list(dest.parent.glob(".repair-backup-*"))

    calls = []
    assert run(inputs, fake_download(GOOD, calls), repair=True) == dest
    assert calls == ["model/model.safetensors"]
    assert verify_snapshot(cache, "text", _registry=registry) == dest
    backups = list(dest.parent.glob(".repair-backup-*/" + REV))
    assert len(backups) == 1
    assert (backups[0] / "model_index.json").read_bytes() == b"old"
    assert run(inputs, lambda *a, **k: pytest.fail("unexpected network"), repair=True) == dest
    assert list(dest.parent.glob(".repair-backup-*/" + REV)) == backups

def test_explicit_repair_restores_old_model_if_publish_fails(inputs, monkeypatch):
    cache, _ = inputs
    dest = cache / "text" / REV
    dest.mkdir(parents=True)
    old = dest / "model_index.json"
    old.write_bytes(b"old")
    stage = cache / ".acquire" / "text" / REV
    real_rename = Path.rename

    def rename(source, target):
        if source == stage and target == dest:
            raise PermissionError("synthetic promotion failure")
        return real_rename(source, target)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(PermissionError, match="synthetic promotion failure"):
        run(inputs, fake_download(GOOD, []), repair=True)
    assert old.read_bytes() == b"old"
    assert (stage / "model_index.json").read_bytes() == b"abc"
