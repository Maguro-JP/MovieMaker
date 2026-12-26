"""End-to-end cache installation with tiny streams; never downloads production models."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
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
        patch.object(m, "_sleep").start()  # つなぎ直しの待ち時間を、実際には眠らない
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

    def test_a_mark_is_held_from_the_first_check_to_the_last(self):
        seen, real = [], m._check

        def check(*args):
            if self.root.exists():
                seen.append(m.fetching(self.root))
            return real(*args)
        with patch.object(m, "_check", side_effect=check):
            self.download(progress=lambda *_: seen.append(m.fetching(self.root)))
            self.download()
        self.assertEqual((len(seen) > 2, all(seen), m.fetching(self.root)), (True, True, False))
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [self.target])

    def test_two_downloads_keep_their_own_marks(self):
        with m._FetchMark(self.root, m.FILES) as first:
            self.assertFalse(self.cache.exists())  # 取得が決まるまで、フォルダーも作らない
            first.take(make=True)
            with m._FetchMark(self.root, m.FILES):
                self.assertEqual(len(m._fetch_marks(self.root)), 2)
            self.assertTrue(m.fetching(self.root))
        self.assertEqual(m._fetch_marks(self.root), [])

    def test_a_mark_left_by_a_crash_is_ignored_and_removed(self):
        self.download()
        left = self.root / f"{m.FETCHING}ab12cd34"
        left.touch()
        self.assertFalse(m.fetching(self.root))
        self.assertTrue(m.files_present(self.root, m.FILES))
        self.assertEqual((m.broken_files(self.root, m.FILES), m.partial_files(self.root, m.FILES), m.snapshot_root(self.cache)), ((), (), self.root))
        self.assertEqual(self.download()[0].status, "verified")
        self.assertFalse(left.exists())

    def test_the_download_goes_on_where_a_mark_cannot_be_made(self):
        real = os.open
        with patch.object(m.os, "open", side_effect=lambda path, *more: (_ for _ in ()).throw(PermissionError(13, "x"))
                          if m.FETCHING in str(path) else real(path, *more)):
            self.assertEqual(self.download()[0].status, "verified")
        self.assertEqual(self.target.read_bytes(), self.fixture)

    def test_a_mark_is_seen_from_another_process(self):
        import subprocess
        import sys
        code = ("import sys; from pathlib import Path; from moviemaker import video_model_store as m; "
                "sys.exit(m.fetching(Path(sys.argv[1])))")
        self.root.mkdir(parents=True)
        with m._FetchMark(self.root, m.FILES):
            during = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=Path(m.__file__).parents[1]).returncode
        after = subprocess.run([sys.executable, "-c", code, str(self.root)], cwd=Path(m.__file__).parents[1]).returncode
        self.assertEqual((during, after), (1, 0))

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


class DriveQuirkTest(unittest.TestCase):
    """ドライブの種類（exFAT、ネットワーク、クラウドと同期するフォルダー）で、ファイルの情報の答え方が違っても、取得を終えられること。

    落ちると、100% まで取得した物を壊れていると見て、毎回、最初から取得し直させる。
    """

    fixture, item = StoreTest.fixture, StoreTest.item
    setUp, download = StoreTest.setUp, StoreTest.download

    def answers(self, **changed):
        """パスで聞いたときだけ、開いたファイルで聞いたときと違う値を答えるドライブ。"""
        real = Path.lstat

        def lstat(path):
            info = real(path)
            if not path.name.startswith(self.target.name):
                return info
            values = {name: getattr(info, name) for name in dir(info) if name.startswith("st_")}
            return SimpleNamespace(**{**values, **{name: change(values.get(name, 0)) for name, change in changed.items()}})
        return patch.object(Path, "lstat", lstat)

    def finishes(self):
        self.assertEqual(self.download()[0].status, "verified")
        self.assertTrue(m.files_present(self.root, (self.item,)))
        self.assertEqual(self.download()[0].status, "verified")
        self.stream.assert_called_once()

    def test_a_drive_that_rounds_the_time_differently(self):
        with self.answers(st_mtime_ns=lambda value: value // 2_000_000_000 * 2_000_000_000):
            self.finishes()

    def test_a_drive_that_numbers_files_differently(self):
        with patch.object(m, "WINDOWS", True), self.answers(st_ino=lambda value: value + 1, st_dev=lambda _: 0):
            self.finishes()

    def test_a_drive_that_counts_no_links(self):
        with self.answers(st_nlink=lambda _: 0):
            self.finishes()

    def test_a_folder_synchronized_with_the_cloud(self):
        """Python の lstat は、リンクでない再解析ポイントの種類を 0 で返す。"""
        with self.answers(st_file_attributes=lambda _: 0x420, st_reparse_tag=lambda _: 0):
            self.finishes()

    def test_a_link_is_still_refused(self):
        self.download()
        for tag in (0xA000000C, 0xA0000003):
            with self.subTest(tag=tag), self.answers(st_file_attributes=lambda _: 0x400, st_reparse_tag=lambda _, tag=tag: tag):
                self.assertFalse(m.files_present(self.root, (self.item,)))

    def test_a_file_changed_while_it_is_read_is_read_again(self):
        self.download()
        real, seen = m._hash_open, []

        def read(*args):
            result = real(*args)
            seen.append(result)
            if len(seen) == 1:
                self.target.write_bytes(b"x" * len(self.fixture))
            return result
        with patch.object(m, "_hash_open", read):
            self.assertEqual(m.verify_video_files(self.cache)[0].status, "invalid")
        self.assertEqual(len(seen), 2)

    def test_a_file_that_never_settles_is_not_trusted(self):
        self.download()
        real, seen = m._hash_open, []

        def read(*args):
            result = real(*args)
            seen.append(result)
            if len(seen) == 1:
                os.utime(self.target, ns=(1, 1))
            else:
                self.target.write_bytes(b"x" * len(self.fixture))
            return result
        with patch.object(m, "_hash_open", read):
            self.assertEqual(m.verify_video_files(self.cache)[0].status, "invalid")

    def test_the_check_after_the_last_byte_is_told(self):
        told = []
        with m.telling_check(lambda item, done, size: told.append((item.path, done, size))):
            self.download()
        self.assertEqual(told[-1], (self.item.path, len(self.fixture), len(self.fixture)))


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
        self.enterContext(patch.object(m, "_sleep"))  # つなぎ直しの待ち時間を、実際には眠らない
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

    def test_broken_partial_is_discarded_and_the_same_run_starts_over(self):
        self.leave(b"XXXXXXXX")
        # 壊れていたのは取りかけなので、押し直しを求めず、その場で最初から取り直す
        self.assertEqual(self.download(), "verified")
        self.resume.assert_called_once_with(self.item, 8)
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()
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

    def test_complete_but_wrong_partial_is_refetched_as_a_broken_partial(self):
        self.leave(b"X" * len(self.fixture))
        self.assertEqual(self.download(), "verified")
        self.resume.assert_not_called()
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()

    def test_install_without_resume_discards_the_partial_and_starts_over(self):
        # 続きを頼めない取得（resume なし）は、残っていた取りかけを使わず、最初から取る
        self.leave(b"XXXXXXXX")
        root = m.snapshot_root(self.cache)
        opened = []
        def opener(item):
            opened.append(self.part.stat().st_size)  # Windows では、取得中の取りかけの中身を、ほかから読めない
            return io.BytesIO(self.fixture)
        states = m._install(root, (self.item,), opener)
        self.assertEqual(states[0].status, "verified")
        self.assertEqual(opened, [0])
        self.assertInstalled()

    def test_starting_over_cuts_the_old_tail_of_the_partial(self):
        from urllib.error import HTTPError
        # 取りかけ 15 バイトで続きを断られ、最初から 5 バイト取ったところで中止する
        self.leave(b"X" * 15)
        self.resume.side_effect = HTTPError("https://huggingface.co/x", 416, "no", {}, None)
        reports = []
        with patch.object(m, "CHUNK_SIZE", 5):
            with self.assertRaises(m.ModelDownloadCancelled):
                self.download(progress=lambda _, n, total: reports.append(n),
                              cancel=lambda: len(reports) >= 2)
        self.assertEqual(reports, [15, 5])
        # 古い中身が後ろに残ると、次の続きで、誤った中身を正しい分として数える
        self.assertEqual(self.part.read_bytes(), self.fixture[:5])
        self.resume.side_effect = lambda _, at: io.BytesIO(self.fixture[at:])
        self.assertEqual(self.download(), "verified")
        self.resume.assert_called_with(self.item, 5)
        self.assertInstalled()

    @unittest.skipIf(os.name == "nt", "Windows では、開いているファイルの名前を変えられず、この競争を作れない")
    def test_partial_published_by_another_window_before_the_lock_is_not_written(self):
        # 取りかけを開いてから印を取るまでの間に、別の画面が完成させ、3 つ目の画面が新しい取りかけを作った場合
        self.leave(self.fixture)
        taken = m._lock_partial
        def lock_after_the_other_window_finished(fd):
            self.part.rename(self.target)
            self.part.write_bytes(b"third")
            return taken(fd)
        with patch.object(m, "_lock_partial", side_effect=lock_after_the_other_window_finished):
            with self.assertRaisesRegex(m.ModelStoreError, "別の画面"):
                m._stage_one(m.snapshot_root(self.cache), m.FileState(self.item, self.target, "missing"),
                             self.start, None, None, self.resume)
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(self.part.read_bytes(), b"third")
        self.start.assert_not_called()
        self.resume.assert_not_called()

    def shown_part(self):
        return self.item.path + ".part"

    def test_space_shortage_names_the_partial_and_how_to_free_it(self):
        self.leave(self.fixture[:8])
        usage = m.shutil.disk_usage(self.dir)
        with patch.object(m.shutil, "disk_usage", return_value=usage._replace(free=11)):
            with self.assertRaises(m.ModelStoreError) as caught:
                self.download()
        message = str(caught.exception)
        self.assertIn(f"保存先の {self.shown_part()}（8 バイト）", message)
        self.assertIn("空きが要るときは、このファイルを別の場所へ移すか、消してください（消すと、次は最初から取得します）", message)
        self.assertIn("取りかけの分も残り", message)
        self.assertEqual(self.part.read_bytes(), self.fixture[:8])

    def test_space_shortage_without_a_partial_does_not_mention_one(self):
        usage = m.shutil.disk_usage(self.dir)
        with patch.object(m.shutil, "disk_usage", return_value=usage._replace(free=0)):
            with self.assertRaises(m.ModelStoreError) as caught:
                self.download()
        self.assertIn("空き容量が足りません", str(caught.exception))
        self.assertIn("照合済みのファイルは残ります", str(caught.exception))
        self.assertNotIn("取りかけ", str(caught.exception))

    def full_disk_after(self, size):
        """size バイトを受け取ったところで、保存先がいっぱいになる。"""
        import errno
        class Full(io.BytesIO):
            def read(self, n=-1):
                chunk = super().read(n)
                if not chunk:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return chunk
        self.start.side_effect = lambda _: Full(self.fixture[:size])

    def test_disk_full_mid_download_names_the_partial_and_how_to_free_it(self):
        self.full_disk_after(8)
        with self.assertRaises(m.ModelStoreError) as caught:
            self.download()
        message = str(caught.exception)
        self.assertIn("保存先の空き容量が足りなくなりました", message)
        self.assertIn(f"保存先の {self.shown_part()}（8 バイト）", message)
        self.assertIn("空きが要るときは、このファイルを別の場所へ移すか、消してください（消すと、次は最初から取得します）", message)
        self.assertEqual(self.part.read_bytes(), self.fixture[:8])
        # 空きを作って押し直すと、続きから取る
        self.assertEqual(self.download(), "verified")
        self.resume.assert_called_once_with(self.item, 8)
        self.assertInstalled()

    def test_disk_full_before_the_first_byte_does_not_mention_a_partial(self):
        self.full_disk_after(0)
        with self.assertRaises(m.ModelStoreError) as caught:
            self.download()
        self.assertIn("保存先の空き容量が足りなくなりました", str(caught.exception))
        self.assertNotIn("取りかけ", str(caught.exception))
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_other_os_errors_are_not_reported_as_a_full_disk(self):
        import errno
        class Broken(io.BytesIO):
            def read(self, n=-1):
                raise OSError(errno.EIO, "I/O error")
        self.start.side_effect = lambda _: Broken()
        with self.assertRaises(OSError) as caught:
            self.download()
        self.assertEqual(caught.exception.errno, errno.EIO)

    def test_failure_text_promises_a_partial_only_when_one_remains(self):
        from urllib.error import HTTPError, URLError
        def refused(code):
            return HTTPError("https://huggingface.co/x", code, "no", {}, None)
        with patch.object(m, "_sleep"):
            for error in (refused(404), refused(429), URLError("down"), TimeoutError("timed out")):
                with self.subTest(error=repr(error), partial=False):
                    self.start.side_effect = error
                    with self.assertRaises(m.ModelStoreError) as caught:
                        self.download()
                    self.assertIn("照合済みのファイルは残ります", str(caught.exception))
                    self.assertNotIn("取りかけ", str(caught.exception))
                    self.assertNotIn("続きから", str(caught.exception))
                with self.subTest(error=repr(error), partial=True):
                    self.leave(self.fixture[:8])
                    self.resume.side_effect = error
                    with self.assertRaises(m.ModelStoreError) as caught:
                        self.download()
                    self.assertIn("照合済みのファイルも取りかけの分も残り、次は続きから取ります", str(caught.exception))
                    self.part.unlink()

    def test_stall_before_the_first_byte_does_not_promise_a_partial(self):
        self.start.side_effect = lambda _: io.BytesIO()
        with self.assertRaisesRegex(m.ModelStoreError, "途中で止まりました") as caught:
            self.download()
        self.assertNotIn("取りかけ", str(caught.exception))
        self.assertIn("照合済みのファイルは残ります", str(caught.exception))

    def test_publication_waits_while_another_window_holds_the_partial(self):
        # Windows では、別の画面が同じ取りかけを開いている間、名前の変更が共有違反で断られる
        publish = m.commit_new_file
        answers = [PermissionError(13, "sharing violation"), PermissionError(13, "sharing violation"), None]
        def held(source, destination):
            answer = answers.pop(0)
            if answer is not None:
                raise answer
            return publish(source, destination)
        with patch.object(m, "commit_new_file", side_effect=held), patch.object(m, "_sleep") as sleep:
            self.assertEqual(self.download(), "verified")
        self.assertEqual(answers, [])
        self.assertTrue(sleep.called)
        self.assertInstalled()

    def test_publication_that_stays_refused_tells_what_stays_and_what_to_do(self):
        with patch.object(m, "commit_new_file", side_effect=PermissionError(13, "sharing violation")) as publish, \
                patch.object(m, "_sleep"):
            with self.assertRaises(m.ModelStoreError) as caught:
                self.download()
        self.assertEqual(publish.call_count, m.PUBLISH_RETRIES + 1)
        # 別の画面のほかに、ウイルス対策や索引が開いていても起きるので、原因を 1 つに決めない
        self.assertIn("別の画面かほかのアプリ（ウイルス対策など）が使っているため、保存を終えられませんでした: partial.safetensors。",
                      str(caught.exception))
        self.assertIn("取得した分は残っています。", str(caught.exception))
        self.assertIn("もう一度「ダウンロード」を押してください", str(caught.exception))
        # 完成した取りかけは残り、次は通信なしで完了する
        self.assertEqual(self.part.read_bytes(), self.fixture)
        self.start.reset_mock()
        self.assertEqual(self.download(), "verified")
        self.start.assert_not_called()
        self.resume.assert_not_called()
        self.assertInstalled()

    def test_a_file_that_another_window_finishes_first_is_used(self):
        """別の画面が、同じ取りかけを先に完成の名前へ変えた。もうある物なので、読み書きの失敗として止めない。"""
        def other(source, destination):
            os.rename(source, destination)
            raise FileNotFoundError(2, "gone", str(source))
        with patch.object(m, "commit_new_file", side_effect=other):
            self.assertEqual(self.download(), "verified")
        self.assertInstalled()

    def test_a_partial_that_another_window_finishes_while_it_is_opened_is_used(self):
        def finished(*_):
            self.target.write_bytes(self.fixture)
            self.part.unlink()
            return True
        busy = m._busy_elsewhere

        def closed(part):
            finished()
            return busy(part)
        # 相手が印を持っていて、こちらが閉じたあとに完成させる（どの OS でも起きる）
        cases = {"閉じたあと": (patch.object(m, "_lock_partial", return_value=False),
                             patch.object(m, "_busy_elsewhere", side_effect=closed))}
        if os.name != "nt":  # Windows は、開いているファイルの名前を外せないので、この順番にならない
            cases["開いている間"] = (patch.object(m, "_lock_partial", side_effect=finished),)
        for moment, changes in cases.items():
            with self.subTest(moment), ExitStack() as stack:
                self.target.unlink(missing_ok=True)
                for change in changes:
                    stack.enter_context(change)
                self.assertEqual(self.download(), "verified")
                self.start.assert_not_called()
                self.assertInstalled()

    def test_a_partial_that_disappears_is_still_an_error(self):
        def gone(source, destination):
            os.unlink(source)
            raise FileNotFoundError(2, "gone", str(source))
        with patch.object(m, "commit_new_file", side_effect=gone):
            with self.assertRaises(FileNotFoundError):
                self.download()
        self.assertFalse(self.target.exists())

    def test_cancel_while_waiting_to_publish_keeps_the_partial(self):
        waits = []
        with patch.object(m, "commit_new_file", side_effect=PermissionError(13, "sharing violation")), \
                patch.object(m, "_sleep", side_effect=waits.append):
            with self.assertRaises(m.ModelDownloadCancelled):
                self.download(cancel=lambda: bool(waits))
        self.assertEqual(self.part.read_bytes(), self.fixture)

    def test_folder_at_the_partial_name_is_reported_and_left_alone(self):
        self.part.mkdir(parents=True)
        (self.part / "note.txt").write_bytes(b"mine")
        with self.assertRaises(m.ModelStoreError) as caught:
            self.download()
        message = str(caught.exception)
        self.assertIn(self.shown_part(), message)
        self.assertIn("フォルダー", message)
        self.assertIn("保存先の外へ移してから", message)
        for word in ("削除", "消して"):
            self.assertNotIn(word, message)
        self.assertEqual((self.part / "note.txt").read_bytes(), b"mine")
        self.start.assert_not_called()

    def notes_during_download(self):
        notes = []
        def progress(*_):
            pass
        progress.note = lambda item, text: notes.append((item, text))
        self.assertEqual(self.download(progress=progress), "verified")
        return notes

    def test_starting_over_is_announced_once(self):
        from urllib.error import HTTPError
        self.leave(self.fixture[:8])
        self.resume.side_effect = HTTPError("https://huggingface.co/x", 416, "no", {}, None)
        self.assertEqual(self.notes_during_download(),
                         [(self.item, "配布元が続きからの取得に応じないため、最初から取得します。")])
        self.assertInstalled()

    def test_nothing_is_announced_when_the_source_continues_or_starts_fresh(self):
        self.assertEqual(self.notes_during_download(), [])
        self.target.unlink()
        self.leave(self.fixture[:8])
        self.assertEqual(self.notes_during_download(), [])

    def test_partials_are_listed_for_the_download_screen(self):
        root = m.snapshot_root(self.cache)
        self.assertEqual(m.partial_files(root, m.FILES), ())
        self.leave(self.fixture[:8])
        self.assertEqual(m.partial_files(root, m.FILES), ((self.shown_part(), 8),))
        # 続きに使えない物（大きすぎる、フォルダー）は、取りかけとして数えない
        self.leave(self.fixture + b"extra")
        self.assertEqual(m.partial_files(root, m.FILES), ())
        self.part.unlink()
        self.part.mkdir()
        self.assertEqual(m.partial_files(root, m.FILES), ())


class OtherWayTest(unittest.TestCase):
    """つながらないときだけ、つなぎ方を替えてモデルを取る（B-208）。"""
    fixture = b"0123456789abcdefghij"
    item = m.ModelFile("split_files/vae/way.safetensors", len(fixture), hashlib.sha256(fixture).hexdigest())

    def setUp(self):
        import socket
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from urllib.request import Request
        self.seen = seen = []
        fixture = self.fixture

        class Proxy(BaseHTTPRequestHandler):
            def log_message(self, *args): pass

            def do_GET(self):
                at = self.headers.get("Range")
                seen.append((self.path, at))
                start = int(at[6:-1]) if at else 0
                self.send_response(206 if at else 200)
                self.send_header("Content-Length", str(len(fixture) - start))
                if at:
                    self.send_header("Content-Range", f"bytes {start}-{len(fixture) - 1}/{len(fixture)}")
                self.end_headers()
                self.wfile.write(fixture[start:])
        server = HTTPServer(("127.0.0.1", 0), Proxy)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.proxy = f"http://127.0.0.1:{server.server_port}"
        closed = socket.socket()  # 待ち受けていない番号。直接つなぐと、すぐに断られる
        closed.bind(("127.0.0.1", 0))
        self.addCleanup(closed.close)
        dead = f"http://127.0.0.1:{closed.getsockname()[1]}"
        self.dead = dead
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = folder.name
        self.used = {}
        for patcher in (
                patch.object(m, "FILES", (self.item,)), patch.object(m, "_allowed_https", return_value=True),
                patch.object(m, "Request", side_effect=lambda url, headers: Request(url.replace("https://huggingface.co", dead), headers=headers)),
                patch.object(m.net_route, "_kept", {}), patch.object(m.net_route, "WINDOWS", True),
                patch.object(m.net_route.urllib.request, "getproxies", side_effect=lambda: self.used),
                patch.object(m.net_route.urllib.request, "proxy_bypass", return_value=False)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def download(self):
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache)[0]

    def test_the_proxy_that_only_windows_knows_is_used_and_remembered(self):
        part = m._partial_path(m.snapshot_root(self.cache) / self.item.path)
        part.parent.mkdir(parents=True)
        part.write_bytes(self.fixture[:7])
        with patch.object(m.net_route, "ask", return_value=[f"ROUTE {self.proxy}/"]) as ask:
            state = self.download()
            self.assertEqual(state.path.read_bytes(), self.fixture)
            self.assertEqual([at for _, at in self.seen], ["bytes=7-"])  # 取りかけの続きから
            state.path.unlink()
            self.download()
        self.assertEqual(ask.call_count, 1)  # つながった先を覚えているので、2 つ目からは聞かない

    def test_a_pc_that_connects_is_never_asked(self):
        self.used = {"http": self.proxy, "https": self.proxy}
        with patch.object(m.net_route, "ask") as ask, patch.object(m, "build_opener", wraps=m.build_opener) as opened:
            self.download()
        ask.assert_not_called()
        self.assertEqual((opened.call_count, len(opened.call_args.args)), (1, 1))

    def test_a_dead_proxy_left_on_the_pc_is_not_used_when_windows_connects_directly(self):
        self.used = {"http": self.dead, "https": self.dead}
        with patch.object(m.net_route, "ask", return_value=["ROUTE direct"]):
            with self.assertRaisesRegex(m.ModelStoreError, "通信に失敗"):
                self.download()
            ways = m.net_route.Ways(certificates=False)
            self.assertTrue(ways.other("line"))
        self.assertEqual(ways.way["HTTPS_PROXY"], None)
        self.assertEqual(ways.handlers()[0].proxies, {})

    def test_the_way_goes_back_when_windows_does_not_help(self):
        for answer in ([], ["ROUTE direct"], ["ROUTE https://huggingface.co/"], [f"ROUTE {self.dead}/"]):
            with self.subTest(answer=answer), patch.object(m.net_route, "ask", return_value=answer) as ask:
                with self.assertRaises(m.ModelStoreError) as failed:
                    self.download()
                self.assertNotIn(self.dead[7:], str(failed.exception))
                self.assertEqual((ask.call_count, m.net_route._kept), (1, {}))

    def test_a_remembered_proxy_that_is_gone_is_forgotten(self):
        """会社で覚えた中継サーバーは、家では通れない。聞く前に、元のつなぎ方に戻す。"""
        self.used = {"http": self.proxy, "https": self.proxy}
        m.net_route._kept = {"HTTPS_PROXY": self.dead, "HTTP_PROXY": self.dead}
        with patch.object(m.net_route, "ask") as ask:
            self.download()
        ask.assert_not_called()
        self.assertEqual(m.net_route._kept, {})

    def test_only_the_settings_that_stop_the_worker_are_taken_away(self):
        here = os.path.abspath(__file__)
        left = {"SSL_CERT_FILE": here, "REQUESTS_CA_BUNDLE": os.path.join(self.cache, "gone.pem"), "SSLKEYLOGFILE": "x", "NO_PROXY": "a"}
        with patch.dict(os.environ, left):
            ways = m.net_route.Ways()
            self.assertEqual(ways.environment(left), {"SSL_CERT_FILE": here, "NO_PROXY": "a"})
            self.assertTrue(ways.known("tls"))
            self.assertEqual(ways.environment(left), {"NO_PROXY": "a"})
            self.assertFalse(ways.other("tls"))  # Windows も信じない証明書は、通さない

    def test_a_key_log_that_cannot_be_written_does_not_stop_the_download(self):
        import ssl
        self.used = {"http": self.proxy, "https": self.proxy}
        with patch.dict(os.environ, {"SSLKEYLOGFILE": os.path.join(self.cache, "gone", "keys.txt")}):
            self.download()
            handler, = m.net_route.Ways().handlers()
        self.assertEqual((handler._context.verify_mode, handler._context.check_hostname), (ssl.CERT_REQUIRED, True))

    def test_a_download_can_be_cancelled_while_windows_is_asked(self):
        """答えを待つ間も、答えが出たあとも、通信の失敗ではなく、中止として終わる。"""
        import sys
        import threading
        pressed = threading.Event()
        real, waits = m.net_route.ask, []

        def ask(check=None):
            waits.append(check)
            pressed.set()  # 聞き始めてから、中止を押す
            return real(check)

        def answered(check=None):
            pressed.set()
            return [f"ROUTE {self.proxy}/"]

        def unanswered(check=None):
            pressed.set()
            return []
        slow = [sys.executable, "-c", "import time; time.sleep(60)"]
        for question in (ask, answered, unanswered):
            pressed.clear()
            with self.subTest(question=question.__name__), patch.object(m.net_route, "ask_command", return_value=slow), \
                    patch.object(m.net_route, "ASK_LIMIT", 5), patch.object(m.net_route, "ask", question):
                with self.assertRaises(m.ModelDownloadCancelled):
                    m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache, cancel=pressed.is_set)
        self.assertEqual((self.seen, m.net_route._kept), ([], {}))
        self.assertIsNotNone(waits[0])
        self.assertIsNone(m._cancel_now.get())  # 次の取得に、前の中止を残さない

    def test_the_question_to_windows_can_be_cancelled_and_does_not_wait_forever(self):
        import sys
        import time
        slow = [sys.executable, "-c", "import time; time.sleep(60)"]

        def stop():
            raise m.ModelDownloadCancelled("中止")
        with patch.object(m.net_route, "ask_command", return_value=slow):
            with self.assertRaises(m.ModelDownloadCancelled):
                m.net_route.ask(stop)
            with patch.object(m.net_route, "ASK_LIMIT", .5):
                before = time.monotonic()
                self.assertEqual(m.net_route.ask(), [])
                self.assertLess(time.monotonic() - before, 30)
        with patch.object(m.net_route, "ask_command", return_value=[sys.executable, "-c", "print('ROUTE direct')"]):
            self.assertEqual(m.net_route.ask(), ["ROUTE direct"])
        with patch.object(m.net_route, "ask_command", return_value=[os.path.join(self.cache, "nothing")]):
            self.assertEqual(m.net_route.ask(), [])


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
        (self.root/"tokenizer/spiece.model").write_bytes(b"x")
        (self.root/"scheduler/scheduler_config.json").write_text("{}")

    def kind(self,p,t):
        (self.root/"model_index.json").write_text(json.dumps({"_class_name":p}))
        (self.root/"transformer/config.json").write_text(json.dumps({"_class_name":t,"in_channels":48}))

    def shards(self, component, stem, count):
        folder=self.root/component
        (folder/(stem+".safetensors")).unlink()
        names=[f"{stem}-{i:05}-of-{count:05}.safetensors" for i in range(1,count+1)]
        for n in names: (folder/n).write_bytes(b"x")
        index=folder/(stem+".safetensors.index.json")
        index.write_text(json.dumps({"metadata":{},"weight_map":dict(zip(map(str,range(count)),names))}))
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
