"""End-to-end cache installation with tiny streams; never downloads production models."""
from contextlib import contextmanager
import hashlib
import json
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from moviemaker import video_model_store as m
from moviemaker.local_video import configure, identify


class StoreTest(unittest.TestCase):
    fixture = b"test-video-weights"
    item = m.ModelFile("split_files/vae/test.safetensors", len(fixture),
                       hashlib.sha256(fixture).hexdigest())

    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cache = Path(self.dir.name) / "hub"
        self.root = m.snapshot_root(self.cache)
        self.target = self.root / self.item.path
        self.addCleanup(patch.stopall)
        patch.object(m, "FILES", (self.item,)).start()
        self.stream = patch.object(m, "_official_stream",
                                   side_effect=lambda _: io.BytesIO(self.fixture)).start()

    def download(self, **options):
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache, **options)

    def test_confirmation_and_offline_probe_have_no_side_effect(self):
        self.assertEqual(m.verify_video_files(self.cache)[0].status, "missing")
        with self.assertRaises(m.ModelStoreError):
            m.download_video_files(confirmed_revision="main", cache=self.cache)
        self.assertFalse(self.cache.exists())
        self.stream.assert_not_called()

    def test_trial_transfer_publishes_and_second_run_reuses(self):
        events = []
        self.assertEqual(self.download(progress=lambda _item, n, total: events.append((n, total)))[0].status,
                         "verified")
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(m.verify_video_files(self.cache)[0].status, "verified")
        self.assertEqual(self.download()[0].status, "verified")
        self.stream.assert_called_once_with(self.item)
        self.assertEqual(events, [(len(self.fixture), len(self.fixture))])

    def test_complete_model_is_checked_only_once_on_redownload(self):
        self.download()
        with patch.object(m, "_check", wraps=m._check) as check:
            self.assertEqual(self.download()[0].status, "verified")
        self.assertEqual(check.call_count, len(m.FILES))
        self.stream.assert_called_once_with(self.item)

    def test_same_length_bad_download_never_becomes_installed(self):
        self.stream.side_effect = lambda _: io.BytesIO(b"x" * len(self.fixture))
        with self.assertRaisesRegex(m.ModelStoreError, "SHA-256"):
            self.download()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.cache.rglob("*.part")), [])
        self.stream.assert_called_once()

    def test_resumes_only_missing_suffix_after_interruption(self):
        from http.client import IncompleteRead
        class Interrupted(io.BytesIO):
            def read(self, size):
                raise IncompleteRead(self.getvalue(), size)
        self.stream.side_effect = lambda _: Interrupted(self.fixture[:5])
        with patch.object(m, "_official_resume", side_effect=lambda _, at: io.BytesIO(self.fixture[at:])) as retry:
            reports = []
            status = self.download(progress=lambda _, n, total: reports.append((n, total)))[0].status
        self.assertEqual(status, "verified")
        retry.assert_called_once_with(self.item, 5)
        self.assertEqual(reports, [(5, len(self.fixture)), (len(self.fixture), len(self.fixture))])
        self.assertEqual(self.target.read_bytes(), self.fixture)

    def test_partial_model_is_never_published_when_retries_exhausted(self):
        self.stream.side_effect = lambda _: io.BytesIO(self.fixture[:5])
        with patch.object(m, "_official_resume", side_effect=lambda *_: io.BytesIO()) as retry:
            with self.assertRaisesRegex(m.ModelStoreError, "途中で止まりました"):
                self.download()
        self.assertEqual(retry.call_count, m.MAX_RANGE_RETRIES)
        self.assertFalse(self.target.exists())
        self.assertEqual(self.target.with_name(self.target.name + ".part").read_bytes(), self.fixture[:5])

    def test_rejoined_incorrect_data_is_not_installed(self):
        self.stream.side_effect = lambda _: io.BytesIO(self.fixture[:5])
        with patch.object(m, "_official_resume", side_effect=lambda _, at: io.BytesIO(b"x" * (len(self.fixture)-at))):
            with self.assertRaisesRegex(m.ModelStoreError, "SHA-256"):
                self.download()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_bad_existing_file_is_preserved(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"x" * len(self.fixture))
        self.assertEqual(m.verify_video_files(self.cache)[0].status, "invalid")
        with self.assertRaisesRegex(m.ModelStoreError, "上書きしません"):
            self.download()
        self.assertEqual(self.target.read_bytes(), b"x" * len(self.fixture))
        self.stream.assert_not_called()

    def test_cancellation_mid_file_leaves_only_partial_and_other_app_data(self):
        legacy = self.cache / "models--another--app" / "record"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"untouched")
        state = {"stop": False}
        def progress(*_):
            state["stop"] = True
        with self.assertRaises(m.ModelDownloadCancelled):
            self.download(progress=progress, cancel=lambda: state["stop"])
        self.assertFalse(self.target.exists())
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()],
                         [self.target.with_name(self.target.name + ".part")])
        self.assertEqual(legacy.read_bytes(), b"untouched")

    def test_refusal_names_the_file_and_says_to_move_it(self):
        # 同じ名前のファイルが別のフォルダーにもあるので、保存先から見た場所で伝える。
        # 利用者が置いたファイルかもしれないので、消すのではなく、移すよう案内する。
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"x" * len(self.fixture))
        with self.assertRaises(m.ModelStoreError) as caught:
            self.download()
        message = str(caught.exception)
        self.assertIn(self.target.relative_to(self.root).as_posix(), message)
        self.assertIn("外へ移してから", message)
        for word in ("削除", "消して"):
            self.assertNotIn(word, message)

    def test_concurrent_arrival_is_not_replaced(self):
        @contextmanager
        def competing(_):
            self.target.write_bytes(b"user already saved this")
            yield io.BytesIO(self.fixture)
        self.stream.side_effect = competing
        with self.assertRaisesRegex(m.ModelStoreError, "上書きしません"):
            self.download()
        self.assertEqual(self.target.read_bytes(), b"user already saved this")
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_fat32_rejects_any_oversize_weight_before_opening_network(self):
        large = m.ModelFile(self.item.path, 2**32, self.item.sha256)
        with patch.object(m, "FILES", (large,)), \
                patch.object(m, "_windows_volume_format", return_value="FAT32") as fmt:
            with self.assertRaisesRegex(m.ModelStoreError, "FAT32"):
                self.download()
        fmt.assert_called_once_with(Path(self.dir.name).resolve())
        self.stream.assert_not_called()
        self.assertFalse(self.cache.exists())

    @unittest.skipUnless(os.name == "nt", "exercises actual Windows same-directory rename")
    def test_windows_publication_does_not_require_hard_links(self):
        with patch("moviemaker.atomic_output.os.link", side_effect=OSError("hard links unsupported")) as link:
            self.assertEqual(self.download()[0].status, "verified")
        link.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    @unittest.skipUnless(os.name == "nt", "checks the Windows volume API only")
    def test_win_volume_api_reports_the_temp_volume(self):
        self.assertTrue(m._windows_volume_format(Path(self.dir.name).resolve()))

    def test_concurrent_identical_file_is_reused_after_no_replace_collision(self):
        @contextmanager
        def competing(_):
            self.target.write_bytes(self.fixture)
            yield io.BytesIO(self.fixture)
        self.stream.side_effect = competing
        self.assertEqual(self.download()[0].status, "verified")
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_subdir_link_is_rejected_before_writing(self):
        outside = Path(self.dir.name) / "elsewhere"
        outside.mkdir()
        self.target.parent.parent.mkdir(parents=True)
        try:
            self.target.parent.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("symlink unavailable")
        with self.assertRaisesRegex(m.ModelStoreError, "リンク"):
            self.download()
        self.assertEqual(list(outside.iterdir()), [])
        self.stream.assert_not_called()


class WireResumeTest(unittest.TestCase):
    def test_actual_http_disconnect_resumes_download_once(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread
        from urllib.request import Request, urlopen
        payload = b"HTTP fixture" * 13
        item = m.ModelFile("split_files/vae/local.safetensors", len(payload),
                           hashlib.sha256(payload).hexdigest())
        requests = []
        cut = 73

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                at = self.headers.get("Range")
                requests.append(at)
                self.close_connection = True
                if at is None:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    block = payload[:cut]
                elif at == f"bytes={cut}-":
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {cut}-{len(payload)-1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(payload)-cut))
                    block = payload[cut:]
                else:
                    self.send_error(416)
                    return
                self.end_headers()
                self.wfile.write(block)

        with TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as local:
            job = Thread(target=local.serve_forever, daemon=True)
            job.start()
            url = f"http://127.0.0.1:{local.server_port}/fixture"

            def open_fixture(req, /, **options):
                return urlopen(Request(url, headers=dict(req.header_items())), **options)

            try:
                with patch.object(m, "FILES", (item,)), patch.object(m, "build_opener") as factory, \
                        patch.object(m, "_allowed_https", side_effect=lambda actual: actual == url):
                    factory.return_value.open.side_effect = open_fixture
                    state = m.download_video_files(confirmed_revision=m.REVISION, cache=tmp)[0]
                self.assertEqual(state.path.read_bytes(), payload)
                self.assertEqual(requests, [None, f"bytes={cut}-"])
                self.assertEqual(list(Path(tmp).rglob("*.part")), [])
            finally:
                local.shutdown()
                job.join(2)


class PartialResumeTest(unittest.TestCase):
    """中止・失敗で残った取りかけ（.part）は、次の取得で続きから使う（B-019）。"""
    fixture = b"0123456789abcdefghij"
    item = m.ModelFile("split_files/vae/partial.safetensors", len(fixture),
                       hashlib.sha256(fixture).hexdigest())

    def setUp(self):
        self.dir = self.enterContext(TemporaryDirectory())
        self.cache = Path(self.dir) / "hub"
        self.target = m.snapshot_root(self.cache) / self.item.path
        self.part = self.target.with_name(self.target.name + ".part")
        self.enterContext(patch.object(m, "FILES", (self.item,)))
        self.start = self.enterContext(patch.object(
            m, "_official_stream", side_effect=lambda _: io.BytesIO(self.fixture)))
        self.resume = self.enterContext(patch.object(
            m, "_official_resume", side_effect=lambda _, at: io.BytesIO(self.fixture[at:])))

    def download(self, **options):
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache, **options)[0].status

    def leave(self, data):
        self.part.parent.mkdir(parents=True, exist_ok=True)
        self.part.write_bytes(data)

    def interrupt(self, size=8):
        """size バイトまで受け取ったところで「中止」を押す。"""
        self.start.side_effect = lambda _: io.BytesIO(self.fixture[:size])
        stop = []
        with self.assertRaises(m.ModelDownloadCancelled):
            self.download(progress=lambda *_: stop.append(1), cancel=lambda: bool(stop))
        self.start.side_effect = lambda _: io.BytesIO(self.fixture)
        self.start.reset_mock()

    def assertInstalled(self):
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_cancel_then_download_continues_from_the_partial(self):
        self.interrupt()
        self.assertFalse(self.target.exists())
        self.assertEqual(self.part.read_bytes(), self.fixture[:8])
        reports = []
        self.assertEqual(self.download(progress=lambda _, n, total: reports.append(n)), "verified")
        self.start.assert_not_called()
        self.resume.assert_called_once_with(self.item, 8)
        self.assertEqual(reports, [8, len(self.fixture)])
        self.assertInstalled()

    def test_network_failure_then_download_continues_from_the_partial(self):
        from urllib.error import URLError
        self.start.side_effect = lambda _: io.BytesIO(self.fixture[:8])
        self.resume.side_effect = URLError("down")
        with self.assertRaisesRegex(m.ModelStoreError, "取りかけの分も残り"):
            self.download()
        # 続きを開けない失敗を重ねても、取りかけは減らない
        with self.assertRaises(m.ModelStoreError):
            self.download()
        self.assertEqual(self.part.read_bytes(), self.fixture[:8])
        self.start.assert_called_once()
        self.resume.side_effect = lambda _, at: io.BytesIO(self.fixture[at:])
        self.assertEqual(self.download(), "verified")
        self.resume.assert_called_with(self.item, 8)
        self.start.assert_called_once()
        self.assertInstalled()

    def test_failure_before_first_byte_leaves_no_empty_partial(self):
        self.start.side_effect = TimeoutError("timed out")
        with self.assertRaises(m.ModelStoreError):
            self.download()
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_broken_partial_is_discarded_and_next_run_starts_over(self):
        self.leave(b"XXXXXXXX")
        with self.assertRaisesRegex(m.ModelStoreError, "SHA-256"):
            self.download()
        self.resume.assert_called_once_with(self.item, 8)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.part.exists())
        self.assertEqual(self.download(), "verified")
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()

    def test_too_long_answer_is_discarded(self):
        self.leave(self.fixture[:8])
        self.resume.side_effect = lambda _, at: io.BytesIO(self.fixture[at:] + b"extra")
        with self.assertRaisesRegex(m.ModelStoreError, "容量"):
            self.download()
        self.assertFalse(self.part.exists())
        self.assertFalse(self.target.exists())

    def test_too_long_partial_starts_over(self):
        self.leave(self.fixture + b"extra")
        self.assertEqual(self.download(), "verified")
        self.start.assert_called_once_with(self.item)
        self.resume.assert_not_called()
        self.assertInstalled()

    def test_complete_partial_is_checked_and_published_without_network(self):
        self.leave(self.fixture)
        self.assertEqual(self.download(), "verified")
        self.start.assert_not_called()
        self.resume.assert_not_called()
        self.assertInstalled()

    def test_server_without_range_support_starts_over(self):
        from unittest.mock import Mock
        from urllib.error import HTTPError
        # 実際の _request_stream が、Range を無視した 200 と長さ違いを断るところから通す
        def answer(status, content_range):
            reply = Mock(status=status)
            reply.headers = {"Content-Range": content_range}
            reply.geturl.return_value = "https://huggingface.co/fixture"
            return reply
        size = len(self.fixture)
        cases = {"200": answer(200, ""), "size": answer(206, f"bytes 8-{size}/{size + 1}"),
                 "416": HTTPError("https://huggingface.co/x", 416, "Range Not Satisfiable", {}, None)}
        for name, reply in cases.items():
            with self.subTest(name):
                self.start.reset_mock()
                self.leave(b"XXXXXXXX")
                self.resume.side_effect = lambda item, at: m._request_stream(item, start=at)
                with patch.object(m, "build_opener") as factory:
                    factory.return_value.open.side_effect = [reply]
                    self.assertEqual(self.download(), "verified")
                self.start.assert_called_once_with(self.item)
                self.assertInstalled()
                self.target.unlink()

    def test_partial_survives_when_starting_over_cannot_connect(self):
        from urllib.error import HTTPError, URLError
        self.leave(self.fixture[:8])
        self.resume.side_effect = HTTPError("https://huggingface.co/x", 416, "no", {}, None)
        self.start.side_effect = URLError("down")
        with self.assertRaisesRegex(m.ModelStoreError, "通信"):
            self.download()
        self.assertEqual(self.part.read_bytes(), self.fixture[:8])

    def test_cancel_while_reading_the_partial_keeps_it(self):
        self.leave(self.fixture[:8])
        with patch.object(m, "CHUNK_SIZE", 2):
            calls = []
            with self.assertRaises(m.ModelDownloadCancelled):
                self.download(cancel=lambda: calls.append(1) or len(calls) > 4)
        self.assertEqual(self.part.read_bytes(), self.fixture[:8])
        self.resume.assert_not_called()

    def test_free_space_counts_only_the_remaining_bytes(self):
        self.leave(self.fixture[:8])
        usage = m.shutil.disk_usage(self.dir)
        with patch.object(m.shutil, "disk_usage", return_value=usage._replace(free=11)):
            with self.assertRaisesRegex(m.ModelStoreError, "空き容量"):
                self.download()
        with patch.object(m.shutil, "disk_usage", return_value=usage._replace(free=12)):
            self.assertEqual(self.download(), "verified")

    def test_linked_partial_never_touches_the_other_file(self):
        other = Path(self.dir) / "other.bin"
        for make in ("symlink_to", "hardlink_to"):
            with self.subTest(make):
                other.write_bytes(self.fixture[:8])
                self.part.parent.mkdir(parents=True, exist_ok=True)
                try:
                    getattr(self.part, make)(other)
                except OSError:
                    self.skipTest("links unavailable")
                self.assertEqual(self.download(), "verified")
                self.assertEqual(other.read_bytes(), self.fixture[:8])
                self.assertInstalled()
                self.target.unlink()

    def test_second_download_of_the_same_file_is_refused(self):
        # 2 つの窓から同時に取っても、同じ取りかけに混ぜて書かない
        errors = []
        @contextmanager
        def slow(_):
            try:
                self.download()
            except m.ModelStoreError as exc:
                errors.append(str(exc))
            yield io.BytesIO(self.fixture)
        self.start.side_effect = slow
        self.assertEqual(self.download(), "verified")
        self.assertEqual(len(errors), 1)
        self.assertIn("別の画面", errors[0])
        self.start.assert_called_once()
        self.assertInstalled()


class ManifestTest(unittest.TestCase):
    def test_resume_refuses_unspecified_wrong_or_non_identity_response(self):
        from unittest.mock import Mock
        target = StoreTest.item
        at, size = 5, target.size
        good = f"bytes {at}-{size-1}/{size}"
        for status, range_header, encoding in ((200, good, "identity"), (206, "", "identity"),
                (206, f"bytes 4-{size-1}/{size}", "identity"), (206, good, "gzip"), (206, good, "identity")):
            with self.subTest(status=status, range_header=range_header, encoding=encoding):
                stream = Mock(status=status)
                stream.headers = {"Content-Range": range_header, "Content-Encoding": encoding}
                stream.geturl.return_value = "https://huggingface.co/fixture"
                with patch.object(m, "build_opener") as factory:
                    factory.return_value.open.return_value = stream
                    if (status, range_header, encoding) == (206, good, "identity"):
                        self.assertIs(m._official_resume(target, at), stream)
                        stream.close.assert_not_called()
                    else:
                        with self.assertRaisesRegex(m.ModelStoreError, "範囲"):
                            m._official_resume(target, at)
                        stream.close.assert_called_once()
                    self.assertEqual(factory.return_value.open.call_args.args[0].get_header("Range"), "bytes=5-")

    def test_pinned_exact_size_and_https_redirects(self):
        self.assertEqual(m.TOTAL_BYTES, 18_144_966_705)
        self.assertEqual(len(m.REVISION), 40)
        self.assertTrue(m._allowed_https("https://us.aws.cdn.hf.co/file"))
        for url in ("http://huggingface.co/file", "https://evil.cdn.hf.co.example/file",
                    "https://user@huggingface.co/file", "https://huggingface.co:invalid/file",
                    "https://huggingface.co:8443/file", "file:///tmp/weights"):
            self.assertFalse(m._allowed_https(url), url)
        with self.assertRaises(ValueError):
            m.ModelFile("../escape.safetensors", 1, "0" * 64)


class DownloadDocstringTest(unittest.TestCase):
    """download_video_files の docstring は実装と矛盾しない（N-MM2）。

    1.3.11 の実装は、取得が途中で切れたら Range で不足分だけを
    取り直す（上限 MAX_RANGE_RETRIES 回）。docstring が「自動の
    再試行は無い」と書くと、実装と逆の説明になる。
    """

    def test_docstring_does_not_deny_the_implemented_retry(self):
        self.assertGreater(m.MAX_RANGE_RETRIES, 0)
        doc = m.download_video_files.__doc__ or ""
        self.assertNotIn("No automatic retry", doc)
        self.assertIn("retr", doc.lower())


class LtxShards(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(TemporaryDirectory()))
        for c in ("tokenizer","scheduler","transformer","text_encoder","vae"):
            (self.root/c).mkdir()
        self.kind("LTXPipeline","LTXVideoTransformer3DModel")
        for c,s in (("transformer","diffusion_pytorch_model"),("text_encoder","model"),("vae","diffusion_pytorch_model")):
            (self.root/c/(s+".safetensors")).write_bytes(b"x")

    def kind(self,p,t):
        (self.root/"model_index.json").write_text(json.dumps({"_class_name":p}))
        (self.root/"transformer/config.json").write_text(json.dumps({"_class_name":t,"in_channels":48}))

    def shards(self, component, stem, count):
        folder=self.root/component
        (folder/(stem+".safetensors")).unlink()
        names=[f"{stem}-{i:05}-of-{count:05}.safetensors" for i in range(1,count+1)]
        for n in names: (folder/n).write_bytes(b"x")
        index=folder/(stem+".safetensors.index.json")
        index.write_text(json.dumps({"weight_map":dict(zip(map(str,range(count)),names))}))
        return folder,index,names

    def test_unsharded_and_worker_env(self):
        self.assertEqual(identify(self.root),"ltx")
        env={}
        configure({"engine":"ltx","model_path":str(self.root)},env)
        self.assertEqual(env,{"MOVIEMAKER_LTX":str(self.root.resolve())})

    def test_complete_official_layout(self):
        self.shards("transformer","diffusion_pytorch_model",2)
        self.shards("text_encoder","model",4)
        self.assertEqual(identify(self.root),"ltx")

    def test_missing_transformer(self):
        d,_,n=self.shards("transformer","diffusion_pytorch_model",2)
        (d/n[-1]).unlink()
        with self.assertRaisesRegex(ValueError,"transformer"): identify(self.root)

    def test_empty_text_encoder(self):
        d,_,n=self.shards("text_encoder","model",4)
        (d/n[-1]).write_bytes(b"")
        with self.assertRaisesRegex(ValueError,"text_encoder"): identify(self.root)

    def test_index_omits_ordinal(self):
        _,index,n=self.shards("text_encoder","model",4)
        index.write_text(json.dumps({"weight_map":{"x":n[0],"y":n[-1]}}))
        with self.assertRaisesRegex(ValueError,"text_encoder"): identify(self.root)

    def test_bad_shard_name(self):
        _,index,n=self.shards("transformer","diffusion_pytorch_model",2)
        index.write_text(json.dumps({"weight_map":{"x":n[0],"y":"../"+n[-1]}}))
        with self.assertRaisesRegex(ValueError,"transformer"): identify(self.root)

    def test_index_missing(self):
        _,index,_=self.shards("text_encoder","model",4)
        index.unlink()
        with self.assertRaisesRegex(ValueError,"text_encoder"): identify(self.root)

    def test_bad_index_types(self):
        _,index,_=self.shards("text_encoder","model",4)
        for payload in ("", "[]", '{"weight_map":{}}', '{"weight_map":{"x":[]}}'):
            with self.subTest(payload=payload):
                index.write_text(payload)
                with self.assertRaisesRegex(ValueError,"text_encoder"): identify(self.root)

    def test_other_engines_unchanged(self):
        for pipeline, transformer, engine in (
             ("WanPipeline","WanTransformer3DModel","wan22"),
             ("WanVACEPipeline","WanVACETransformer3DModel","vace")):
            self.kind(pipeline,transformer)
            (self.root/"text_encoder/model.safetensors.index.json").write_text("bad")
            self.assertEqual(identify(self.root),engine)



class FriendlyErrorTest(unittest.TestCase):
    """取得の失敗は、何が起きたかと次に何をするかを日本語で出す。"""

    def test_network_failure_tells_how_to_retry(self):
        from moviemaker import video_model_store as store
        self.assertIn("もう一度「ダウンロード」", store.RETRY_HINT)

    def test_permission_error_names_folder_and_fix(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        from moviemaker.model_download_view import Transfer, DownloadProfile

        def deny(**kwargs):
            raise PermissionError(13, "Access is denied", r"C:\LLM\huggingface\x")
        profile = DownloadProfile("t", "d", "r", 1, 1, lambda c: c, deny, lambda c, **k: 0, "ok", None, "")
        job = Transfer("cache", True, None, profile)
        got = []
        job.result.connect(lambda files, error: got.append(error))
        job.run()
        self.assertIn(r"C:\LLM\huggingface\x", got[0])
        self.assertIn("LLM_HOME", got[0])
