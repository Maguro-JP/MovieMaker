"""取得の取り直し、モデルフォルダーの登録、取得の画面の文と高さ（1.5.23 の直し）。"""
import hashlib
import io
from itertools import chain, repeat
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import video_model_store as m
from moviemaker.local_video import identify
try:
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel
    from moviemaker.model_download_view import ModelDownloadView
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None


class BrokenPartialRefetchTest(unittest.TestCase):
    """壊れた取りかけは、押し直しを求めず、その場で 1 回だけ最初から取り直す。"""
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
        self.events = []

    def download(self):
        def progress(item, done, total):
            self.events.append(("progress", done))
        progress.note = lambda item, text: self.events.append(("note", text))
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache,
                                      progress=progress)[0].status

    def leave(self, data):
        self.part.parent.mkdir(parents=True, exist_ok=True)
        self.part.write_bytes(data)

    def assertInstalled(self):
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertFalse(self.part.exists())

    def test_broken_partial_is_refetched_in_the_same_run(self):
        self.leave(b"XXXXXXXX")
        self.assertEqual(self.download(), "verified")
        self.resume.assert_called_once_with(self.item, 8)
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()

    def test_complete_but_wrong_partial_is_refetched_in_the_same_run(self):
        self.leave(b"X" * len(self.fixture))
        self.assertEqual(self.download(), "verified")
        self.resume.assert_not_called()
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()

    def test_refetch_is_announced_before_the_progress_goes_back(self):
        self.leave(b"XXXXXXXX")
        self.download()
        notes = [text for kind, text in self.events if kind == "note"]
        self.assertEqual(notes, [m.REFETCH_NOTE])
        self.assertIn("取りかけ", m.REFETCH_NOTE)
        self.assertIn("最初から取り直しています", m.REFETCH_NOTE)
        # 知らせのすぐあとに 0 バイトの進み具合を送り、画面の文をその場で入れ替えさせる
        at = self.events.index(("note", m.REFETCH_NOTE))
        self.assertEqual(self.events[at + 1], ("progress", 0))
        self.assertEqual(self.events[-1], ("progress", len(self.fixture)))

    def test_refetch_is_tried_only_once(self):
        self.leave(b"XXXXXXXX")
        self.start.side_effect = lambda _: io.BytesIO(b"Y" * len(self.fixture))
        with self.assertRaisesRegex(m.ModelStoreError, "モデルの容量または SHA-256 が一致しません"):
            self.download()
        self.start.assert_called_once_with(self.item)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.part.exists())

    def test_refetch_cut_midway_keeps_only_the_new_bytes(self):
        self.leave(b"XXXXXXXX")
        self.start.side_effect = lambda _: io.BytesIO(self.fixture[:5])
        # つながったあとの切断は、つなぎ直しを重ねる。進まないまま使い切ると、失敗で返る
        self.resume.side_effect = chain([io.BytesIO(self.fixture[8:])], repeat(TimeoutError("timed out")))
        with self.assertRaises(m.ModelStoreError):
            self.download()
        self.assertEqual(self.part.read_bytes(), self.fixture[:5])
        self.start.assert_called_once_with(self.item)


class RefusedRenameTextTest(unittest.TestCase):
    """完成した取りかけの名前を変えられないときの文は、原因を 1 つに決めない。"""
    fixture = b"0123456789abcdefghij"
    item = m.ModelFile("split_files/vae/partial.safetensors", len(fixture),
                       hashlib.sha256(fixture).hexdigest())

    def setUp(self):
        self.cache = Path(self.enterContext(TemporaryDirectory())) / "hub"
        self.target = m.snapshot_root(self.cache) / self.item.path
        self.part = self.target.with_name(self.target.name + ".part")
        self.enterContext(patch.object(m, "FILES", (self.item,)))
        self.start = self.enterContext(patch.object(
            m, "_official_stream", side_effect=lambda _: io.BytesIO(self.fixture)))
        self.enterContext(patch.object(m, "_official_resume", side_effect=AssertionError("続きは頼まない")))
        self.enterContext(patch.object(m, "_sleep"))

    def download(self):
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache)[0].status

    def test_text_names_no_single_cause_and_tells_what_stays_and_what_to_do(self):
        with patch.object(m, "commit_new_file", side_effect=PermissionError(13, "sharing violation")):
            with self.assertRaises(m.ModelStoreError) as caught:
                self.download()
        message = str(caught.exception)
        self.assertNotIn("別の画面で取得中", message)
        self.assertIn("別の画面かほかのアプリ（ウイルス対策など）", message)
        self.assertIn("partial.safetensors", message)
        self.assertIn("取得した分は残っています。", message)
        self.assertIn("少し待ってから、もう一度「ダウンロード」を押してください。", message)
        # 言ったとおり、取得した分は残り、次は通信なしで終わる
        self.assertEqual(self.part.read_bytes(), self.fixture)
        self.start.reset_mock()
        self.assertEqual(self.download(), "verified")
        self.start.assert_not_called()

    def test_a_download_in_another_window_is_still_named_as_such(self):
        # 同じ取りかけを別の画面が取得している（印を取れない）ときは、原因が分かっているので、そう伝える
        with patch.object(m, "_lock_partial", return_value=False):
            with self.assertRaisesRegex(m.ModelStoreError, "このファイルは別の画面で取得中です: partial.safetensors。"):
                self.download()


class LtxRegistrationNoteTest(unittest.TestCase):
    """LTX-Video 0.9.7 を登録したときに添える、どちらの設定で使うかの文。"""

    def folder(self, name, pipeline="LTXConditionPipeline"):
        root = Path(self.enterContext(TemporaryDirectory())) / name
        root.mkdir()
        (root / "model_index.json").write_text(json.dumps(dict(_class_name=pipeline)))
        return root

    def test_dev_folder_tells_the_setting_and_how_distilled_is_told_apart(self):
        from moviemaker.ltx_video import registration_note
        for name in ("LTX-Video-0.9.7-dev", "ltx097"):
            with self.subTest(name=name):
                note = registration_note(self.folder(name))
                self.assertIn("0.9.7 dev の設定（30 ステップ）で使います。", note)
                self.assertIn("フォルダーの名前に distill が入っているか", note)
                self.assertIn("distilled の重みを使うときは、名前に distilled を入れたフォルダー", note)

    def test_distilled_folder_tells_the_setting_and_how_dev_is_told_apart(self):
        from moviemaker.ltx_video import registration_note
        note = registration_note(self.folder("LTX-Video-0.9.7-distilled"))
        self.assertIn("0.9.7 distilled の設定（8 ステップ）で使います。", note)
        self.assertIn("フォルダーの名前に distill が入っているか", note)
        self.assertIn("dev の重みを使うときは、名前に distill が入っていないフォルダー", note)

    def test_other_ltx_folders_get_no_note(self):
        from moviemaker.ltx_video import registration_note
        for pipeline in ("LTXPipeline", "LTXImageToVideoPipeline"):
            self.assertEqual(registration_note(self.folder("LTX-Video-0.9.5-distilled", pipeline)), "")
        self.assertEqual(registration_note(Path(self.enterContext(TemporaryDirectory())) / "none"), "")

    def test_note_and_the_worker_agree_on_the_steps(self):
        from moviemaker import ltx_video
        for name, variant in (("LTX-Video-0.9.7-dev", "dev"), ("LTX-Video-0.9.7-distilled", "distilled")):
            root = self.folder(name)
            self.assertEqual(ltx_video.variant_097(root), variant)
            self.assertIn(f"{ltx_video.steps_097(variant)} ステップ", ltx_video.registration_note(root))
        self.assertEqual((ltx_video.steps_097("dev"), ltx_video.steps_097("distilled")), (30, 8))


class EmptyWeightBesideTest(unittest.TestCase):
    """登録で断るのは、生成のときに読み込む重みが空のときだけ。横にある空のファイルでは断らない。"""
    STEMS = {"transformer": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model", "text_encoder": "model"}
    KINDS = (("LTXConditionPipeline", "LTXVideoTransformer3DModel", 128, "ltx"),
             ("LTXPipeline", "LTXVideoTransformer3DModel", 128, "ltx"),
             ("WanPipeline", "WanTransformer3DModel", 48, "wan22"),
             ("WanPipeline", "WanTransformer3DModel", 16, "wan"),
             ("WanVACEPipeline", "WanVACETransformer3DModel", 16, "vace"))

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name in ("tokenizer", "scheduler", "text_encoder", "transformer", "vae"):
            (self.root / name).mkdir()
        for name, stem in self.STEMS.items():
            (self.root / name / f"{stem}.safetensors").write_bytes(b"x")
        (self.root / "tokenizer/spiece.model").write_bytes(b"x")
        (self.root / "scheduler/scheduler_config.json").write_text("{}")
        self.kind(*self.KINDS[0][:3])

    def kind(self, pipeline, transformer, channels):
        (self.root / "model_index.json").write_text(json.dumps(dict(_class_name=pipeline)))
        (self.root / "transformer/config.json").write_text(
            json.dumps(dict(_class_name=transformer, in_channels=channels)))

    def weight(self, name):
        return self.root / name / f"{self.STEMS[name]}.safetensors"

    def split(self, name, sizes=(1, 1)):
        """単体の重みを、索引つきの分割された重みに置き換える。"""
        stem = self.STEMS[name]
        self.weight(name).unlink()
        names = [f"{stem}-{i + 1:05d}-of-{len(sizes):05d}.safetensors" for i in range(len(sizes))]
        for shard, size in zip(names, sizes):
            (self.root / name / shard).write_bytes(b"x" * size)
        (self.root / name / f"{stem}.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {f"k{i}": shard for i, shard in enumerate(names)}}))
        return names

    def refused(self):
        with self.assertRaises(ValueError) as caught:
            identify(self.root)
        return str(caught.exception)

    def test_empty_file_beside_a_valid_weight_is_accepted(self):
        for pipeline, transformer, channels, engine in self.KINDS:
            self.kind(pipeline, transformer, channels)
            for name in self.STEMS:
                for extra in (f"{self.STEMS[name]}.fp16.safetensors", "old.safetensors"):
                    with self.subTest(pipeline=pipeline, channels=channels, component=name, extra=extra):
                        beside = self.root / name / extra
                        beside.write_bytes(b"")
                        self.assertEqual(identify(self.root), engine)
                        beside.unlink()

    def test_broken_link_beside_a_valid_weight_is_accepted(self):
        beside = self.root / "vae" / "old.safetensors"
        try:
            os.symlink(self.root / "nowhere", beside)
        except (OSError, NotImplementedError):
            self.skipTest("リンクを作れない環境")
        self.assertEqual(identify(self.root), "ltx")

    def test_empty_loaded_weight_is_refused_with_its_name(self):
        for pipeline, transformer, channels, _ in self.KINDS:
            self.kind(pipeline, transformer, channels)
            for name in self.STEMS:
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    self.weight(name).write_bytes(b"")
                    # 横に中身のある別の名前の重みがあっても、読み込む重みが空なら断る
                    (self.root / name / "old.safetensors").write_bytes(b"x")
                    message = self.refused()
                    self.assertIn(f"{name} の重み {self.weight(name).name} が空（0 バイト）です。", message)
                    self.assertIn("取得し直してください", message)
                    self.assertNotIn("old.safetensors", message)
                    self.weight(name).write_bytes(b"x")
                    (self.root / name / "old.safetensors").unlink()
                    self.assertTrue(identify(self.root))

    def test_every_weight_empty_is_refused_with_the_names(self):
        # 読み込む名前の重みが無い置き方（variant だけ）でも、全部が空なら断る
        self.weight("vae").unlink()
        for extra in ("diffusion_pytorch_model.fp16.safetensors", "old.safetensors"):
            (self.root / "vae" / extra).write_bytes(b"")
        message = self.refused()
        self.assertIn("vae の重み", message)
        self.assertIn("diffusion_pytorch_model.fp16.safetensors", message)
        self.assertIn("old.safetensors", message)
        self.assertIn("0 バイト", message)
        # 別の名前の重みに中身があっても、決まった名前の重みが無ければ、生成で読み込めないので断る
        (self.root / "vae" / "old.safetensors").write_bytes(b"x")
        self.assertIn("vae/diffusion_pytorch_model.safetensors がありません。", self.refused())
        (self.root / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"x")
        self.assertEqual(identify(self.root), "ltx")

    def test_broken_link_weight_is_refused_as_a_missing_target(self):
        target = self.weight("transformer")
        target.unlink()
        try:
            os.symlink(self.root / "nowhere", target)
        except (OSError, NotImplementedError):
            self.skipTest("リンクを作れない環境")
        message = self.refused()
        self.assertIn("transformer の重み diffusion_pytorch_model.safetensors のリンク先がありません。", message)
        self.assertNotIn("0 バイト", message)

    def test_split_weights_follow_the_index(self):
        self.kind("WanPipeline", "WanTransformer3DModel", 16)
        names = self.split("transformer")
        self.assertEqual(identify(self.root), "wan")
        # 索引に無い空のファイルは読み込まれないので、断らない
        (self.root / "transformer" / "diffusion_pytorch_model.safetensors.tmp.safetensors").write_bytes(b"")
        self.assertEqual(identify(self.root), "wan")
        (self.root / "transformer" / names[1]).write_bytes(b"")
        message = self.refused()
        self.assertIn(f"transformer の重み {names[1]} が空（0 バイト）です。", message)
        self.assertNotIn(names[0], message)

    def test_empty_shard_without_an_index_is_refused_with_its_name(self):
        self.kind("WanPipeline", "WanTransformer3DModel", 16)
        names = self.split("transformer", sizes=(1, 0))
        (self.root / "transformer" / "diffusion_pytorch_model.safetensors.index.json").unlink()
        self.assertIn(f"transformer の重み {names[1]} が空（0 バイト）です。", self.refused())

    def test_text_encoder_prefers_the_single_file_over_the_index(self):
        # transformers は単体の重みを先に読む。使われない分割が空でも断らない
        self.kind("WanPipeline", "WanTransformer3DModel", 16)
        names = self.split("text_encoder", sizes=(1, 0))
        self.assertIn(f"text_encoder の重み {names[1]} が空", self.refused())
        self.weight("text_encoder").write_bytes(b"x")
        self.assertEqual(identify(self.root), "wan")

    def test_diffusers_part_prefers_the_index_over_the_single_file(self):
        # diffusers は索引があれば分割を読む。使われない単体の重みが空でも断らない
        self.kind("WanPipeline", "WanTransformer3DModel", 16)
        self.split("vae")
        self.weight("vae").write_bytes(b"")
        self.assertEqual(identify(self.root), "wan")


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class DownloadViewTestCase(unittest.TestCase):
    """小さいファイルで、取得の画面を実際に動かす土台。保存先は、何行にも折り返す長い場所にする。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        self.root = temp.joinpath(*["とても長い名前のフォルダー" * 2] * 12, "hub")
        self.payload = {f"split_files/vae/test-{i}.safetensors": bytes([i + 1]) * 17 for i in range(3)}
        self.entries = tuple(m.ModelFile(p, len(b), hashlib.sha256(b).hexdigest())
                             for p, b in self.payload.items())
        self.enterContext(patch.object(m, "FILES", self.entries))
        self.enterContext(patch.object(m, "_sleep"))  # つなぎ直しの待ち時間を、実際には眠らない
        self.net = self.enterContext(patch.object(
            m, "_official_stream", side_effect=lambda f: io.BytesIO(self.payload[f.path])))
        self.resume = self.enterContext(patch.object(
            m, "_official_resume", side_effect=lambda f, at: io.BytesIO(self.payload[f.path][at:])))

    def open(self):
        dialog = ModelDownloadView(cache=self.root)
        dialog.show()
        self.addCleanup(dialog.close)
        QTest.qWait(20)
        return dialog

    def leave_partial(self, index, size):
        path, data = list(self.payload.items())[index]
        part = m.snapshot_root(self.root) / (path + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data[:size])
        return part

    def wait_transfer(self, dialog):
        for _ in range(3000):
            if dialog.worker is None:
                return
            QTest.qWait(10)
        self.fail("取得の処理が 30 秒で終わりませんでした")


class DownloadViewHeightTest(DownloadViewTestCase):
    """文が増えても、保存先の行と文が切れないように、窓の高さを文に合わせる。"""

    def assertNothingCut(self, dialog):
        QTest.qWait(20)
        self.assertGreaterEqual(dialog.height(), dialog.layout().totalHeightForWidth(dialog.width()))
        for label in dialog.findChildren(QLabel):
            if label.isVisible() and label.wordWrap():
                self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text()[:20])

    def test_window_fits_right_after_opening_with_partials(self):
        self.leave_partial(0, 5)
        self.leave_partial(2, 7)
        dialog = self.open()
        self.assertIn("取りかけ", dialog.message.text())
        self.assertNothingCut(dialog)

    def test_window_fits_while_a_note_is_shown_under_the_progress(self):
        dialog = self.open()
        name = "test-0.safetensors"
        dialog.progress.show()
        for note in (m.RESTART_NOTE, m.REFETCH_NOTE):
            with self.subTest(note=note):
                dialog.keep_note(name, note)
                dialog.show_progress(name, 0, 17)
                self.assertIn(note, dialog.message.text())
                self.assertNothingCut(dialog)

    def test_window_fits_after_the_job_starts_and_ends(self):
        self.leave_partial(0, 5)
        dialog = self.open()
        dialog.consent.setChecked(True)
        dialog.download.click()
        self.assertNothingCut(dialog)
        self.wait_transfer(dialog)
        self.assertIn("3点を照合済み", dialog.message.text())
        self.assertNothingCut(dialog)


class CancelTextTest(DownloadViewTestCase):
    """中止と空き不足の文は、取りかけが残っているときだけ、取りかけと続きからの取得に触れる。"""

    def cancel_while(self, stream):
        """取得の途中（stream が呼ばれたところ）で「中止」を押し、(受け付けた直後の文, 止まったあとの文) を返す。"""
        import threading
        entered, release = threading.Event(), threading.Event()

        def slow(item, *rest):
            entered.set()
            release.wait(5)
            return stream(item, *rest)
        self.net.side_effect = slow
        self.resume.side_effect = slow
        dialog = self.open()
        dialog.consent.setChecked(True)
        dialog.download.click()
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(5))
        dialog.reject()
        accepted = dialog.message.text()
        release.set()
        self.wait_transfer(dialog)
        return accepted, dialog.message.text()

    def test_cancel_without_a_partial_does_not_mention_one(self):
        accepted, stopped = self.cancel_while(lambda item: io.BytesIO(self.payload[item.path]))
        self.assertEqual(list(self.root.rglob("*.part")), [])
        self.assertEqual(accepted, "中止を受け付けました。照合済みのファイルは残ります。")
        self.assertEqual(stopped, "取得を中止しました。照合済みのファイルは残ります。"
                                  "もう一度「ダウンロード」を押すと、残りを取得します。")
        for text in (accepted, stopped):
            self.assertNotIn("取りかけ", text)
            self.assertNotIn("続きから", text)

    def test_cancel_with_a_partial_tells_it_stays_and_continues(self):
        part = self.leave_partial(0, 5)
        accepted, stopped = self.cancel_while(lambda item, at: io.BytesIO(self.payload[item.path][at:]))
        self.assertEqual(part.read_bytes(), self.payload["split_files/vae/test-0.safetensors"][:5])
        self.assertEqual(accepted, "中止を受け付けました。照合済みのファイルも取りかけの分も残ります。")
        self.assertEqual(stopped, "取得を中止しました。照合済みのファイルも取りかけの分も残ります。"
                                  "もう一度「ダウンロード」を押すと、続きから取得します。")

    def out_of_space_text(self):
        def full(**_):
            raise OSError(28, "No space left on device")
        import dataclasses
        from moviemaker.model_download_view import wan_profile
        dialog = ModelDownloadView(cache=self.root, profile=dataclasses.replace(wan_profile(), download=full))
        self.addCleanup(dialog.close)
        dialog.consent.setChecked(True)
        dialog.download.click()
        self.wait_transfer(dialog)
        return dialog.message.text()

    def test_out_of_space_without_a_partial_does_not_mention_one(self):
        text = self.out_of_space_text()
        self.assertIn("保存先の空き容量が足りなくなりました。", text)
        self.assertIn("もう一度「ダウンロード」を押してください。照合済みのファイルは残ります。", text)
        self.assertNotIn("取りかけ", text)
        self.assertNotIn("続きから", text)

    def test_out_of_space_with_a_partial_tells_it_stays_and_continues(self):
        self.leave_partial(1, 9)
        text = self.out_of_space_text()
        self.assertIn("保存先の空き容量が足りなくなりました。", text)
        self.assertIn("照合済みのファイルも取りかけの分も残り、次は続きから取ります。", text)


class RefetchNoticeOnScreenTest(DownloadViewTestCase):
    """壊れた取りかけを取り直している間、取得の画面の文でそのことを伝える。"""

    def test_notice_is_shown_under_the_progress_of_that_file_only(self):
        self.leave_partial(0, 5).write_bytes(b"XXXXX")
        seen = []
        show = ModelDownloadView.show_progress

        def record(view, name, done, size):
            show(view, name, done, size)
            seen.append(view.message.text())
        with patch.object(ModelDownloadView, "show_progress", record):
            dialog = self.open()
            dialog.consent.setChecked(True)
            dialog.download.click()
            self.wait_transfer(dialog)
        # 押し直しなしで、1 回で終わる
        self.assertIn("3点を照合済み", dialog.message.text())
        self.resume.assert_called_once()
        self.assertEqual(self.net.call_count, 3)
        self.assertIn(f"取得中: test-0.safetensors\n0 / 17 バイト\n{m.REFETCH_NOTE}", seen)
        self.assertIn(f"取得中: test-0.safetensors\n17 / 17 バイト\n{m.REFETCH_NOTE}", seen)
        self.assertEqual([text for text in seen if m.REFETCH_NOTE in text and "test-0" not in text], [])
        for path, data in self.payload.items():
            self.assertEqual((m.snapshot_root(self.root) / path).read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
