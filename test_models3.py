"""取得の画面の知らせと進み具合、LTX-Video 0.9.7 の登録の文（1.5.23 の直し）。"""
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import ltx_video
from moviemaker import video_model_store as m
from moviemaker.local_video import ENV_KEYS, configure
try:
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel
    from moviemaker.model_download_view import ModelDownloadView
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class DownloadViewCase(unittest.TestCase):
    """同じ名前のファイルが別のフォルダーにある一覧で、取得の画面を実際に動かす土台。"""
    payload = {}

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = Path(self.enterContext(TemporaryDirectory()))
        # 保存先の行が何行にも折り返す、長い場所にする
        self.root = temp.joinpath(*["とても長い名前のフォルダー" * 2] * 12, "hub")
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

    def leave_partial(self, path, data):
        part = m.snapshot_root(self.root) / (path + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data)
        return part

    def download_and_record(self):
        """取得を最後まで動かし、進み具合の更新のたびに画面に出た文を返す。"""
        seen = []
        show = ModelDownloadView.show_progress

        def record(view, *args):
            show(view, *args)
            seen.append(view.message.text())
        with patch.object(ModelDownloadView, "show_progress", record):
            dialog = self.open()
            dialog.consent.setChecked(True)
            dialog.download.click()
            until = time.monotonic() + 60  # Windows の検査では、1 ファイルに 1 秒ほどかかる
            while dialog.worker is not None:
                if time.monotonic() > until:
                    self.fail("取得の処理が 60 秒で終わりませんでした")
                QTest.qWait(10)
        self.assertIn(f"{len(self.payload)}点を照合済み", dialog.message.text())
        for path, data in self.payload.items():
            self.assertEqual((m.snapshot_root(self.root) / path).read_bytes(), data)
        return seen

    def assertNothingCut(self, dialog):
        QTest.qWait(20)
        self.assertGreaterEqual(dialog.height(), dialog.layout().totalHeightForWidth(dialog.width()))
        for label in dialog.findChildren(QLabel):
            if label.isVisible() and label.wordWrap():
                self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text()[:20])


class SameNameNoticeTest(DownloadViewCase):
    """取り直しの知らせは、そのファイルの進み具合にだけ出す。別のフォルダーの、同じ名前のファイルには出さない。"""
    # 大きさを変えて、画面の文から、どちらのファイルの進み具合かを見分ける
    payload = {"vae/diffusion_pytorch_model.safetensors": b"\x01" * 17,
               "transformer/diffusion_pytorch_model.safetensors": b"\x02" * 23,
               "vae/model.safetensors": b"\x03" * 9,
               "transformer/model.safetensors": b"\x04" * 11,
               "text_encoder/model.safetensors": b"\x05" * 13}

    def texts_of(self, seen, size):
        return [text for text in seen if f"/ {size} バイト" in text]

    def test_refetch_notice_stays_with_the_broken_file(self):
        self.leave_partial("vae/diffusion_pytorch_model.safetensors", b"XXXXX")
        seen = self.download_and_record()
        broken, same_name = self.texts_of(seen, 17), self.texts_of(seen, 23)
        self.assertIn(f"取得中: diffusion_pytorch_model.safetensors\n17 / 17 バイト\n{m.REFETCH_NOTE}", broken)
        self.assertTrue(same_name)
        self.assertEqual([text for text in same_name if m.REFETCH_NOTE in text], [])
        # 知らせが出るのは、壊れていた 1 つのファイルの進み具合だけ
        self.assertEqual([text for text in seen if m.REFETCH_NOTE in text and text not in broken], [])

    def test_restart_notice_stays_with_the_refused_file(self):
        self.leave_partial("transformer/model.safetensors", self.payload["transformer/model.safetensors"][:4])
        self.resume.side_effect = HTTPError("https://huggingface.co/x", 416, "Range Not Satisfiable", {}, None)
        seen = self.download_and_record()
        refused = self.texts_of(seen, 11)
        self.assertIn(f"取得中: model.safetensors\n11 / 11 バイト\n{m.RESTART_NOTE}", refused)
        self.assertEqual([text for text in seen if m.RESTART_NOTE in text and text not in refused], [])
        for size in (9, 13):
            self.assertTrue(self.texts_of(seen, size))

    def test_screen_shows_only_the_last_part_of_the_place(self):
        seen = self.download_and_record()
        self.assertEqual({text.split("\n")[0] for text in seen},
                         {"取得中: diffusion_pytorch_model.safetensors", "取得中: model.safetensors"})

    def test_note_is_kept_by_the_place_under_the_destination(self):
        dialog = self.open()
        dialog.progress.show()
        dialog.keep_note("vae/model.safetensors", m.REFETCH_NOTE)
        dialog.show_progress("transformer/model.safetensors", 3, 11)
        self.assertEqual(dialog.message.text(), "取得中: model.safetensors\n3 / 11 バイト")
        dialog.show_progress("vae/model.safetensors", 0, 9)
        self.assertEqual(dialog.message.text(), f"取得中: model.safetensors\n0 / 9 バイト\n{m.REFETCH_NOTE}")


class ProgressCostTest(DownloadViewCase):
    """数字だけが変わる進み具合の更新では、窓の高さを計算し直さない。行が増えるときは、今までどおり窓を広げる。"""
    payload = {"transformer/diffusion_pytorch_model-00001-of-00005.safetensors": b"\x01" * 17}
    first = "transformer/diffusion_pytorch_model-00001-of-00005.safetensors"
    second = "vae/diffusion_pytorch_model.safetensors"

    def progressing(self):
        dialog = self.open()
        dialog.progress.show()
        return dialog

    def test_height_is_computed_only_when_the_file_or_the_note_changes(self):
        dialog = self.progressing()
        size = 2000 * 1048576
        with patch.object(dialog, "grow_to_message", wraps=dialog.grow_to_message) as grow:
            dialog.show_progress(self.first, 0, size)
            self.assertEqual(grow.call_count, 1)
            for i in range(1, 2000):
                dialog.show_progress(self.first, i * 1048576, size)
            self.assertEqual(grow.call_count, 1)
            self.assertEqual(dialog.message.text(), f"取得中: diffusion_pytorch_model-00001-of-00005.safetensors\n"
                                                    f"{1999 * 1048576:,} / {size:,} バイト")
            self.assertEqual(dialog.progress.value(), 99)
            # 知らせが付くと行が増える
            dialog.keep_note(self.first, m.REFETCH_NOTE)
            dialog.show_progress(self.first, 0, size)
            self.assertEqual(grow.call_count, 2)
            dialog.show_progress(self.first, 1048576, size)
            self.assertEqual(grow.call_count, 2)
            # 次のファイルに替わる
            dialog.show_progress(self.second, 0, 17)
            self.assertEqual(grow.call_count, 3)

    def test_nothing_is_cut_when_a_note_appears_in_the_middle_of_a_file(self):
        dialog = self.progressing()
        size = 34 * 1024 ** 3
        for done in (0, 1048576, size // 2):
            dialog.show_progress(self.first, done, size)
        self.assertNothingCut(dialog)
        for note in (m.RESTART_NOTE, m.REFETCH_NOTE):
            with self.subTest(note=note):
                dialog.keep_note(self.first, note)
                dialog.show_progress(self.first, 0, size)
                self.assertIn(note, dialog.message.text())
                self.assertNothingCut(dialog)
                dialog.show_progress(self.first, size, size)
                self.assertNothingCut(dialog)

    def test_height_is_computed_again_after_a_new_start(self):
        # 取得を始め直すと、間に別の文や取りかけの案内が出ているので、同じファイルの続きでも高さを合わせ直す
        dialog = self.progressing()
        dialog.show_progress(self.first, 5, 17)
        dialog.progress.hide()
        with patch.object(dialog, "grow_to_message", wraps=dialog.grow_to_message) as grow:
            dialog.consent.setChecked(True)
            dialog.download.click()
            for _ in range(3000):
                if dialog.worker is None:
                    break
                QTest.qWait(10)
            # 始めたとき、最初の進み具合、取得のあとの照合に替わったとき、終わったときの 4 回
            self.assertEqual(grow.call_count, 4)
        self.assertIn("1点を照合済み", dialog.message.text())
        self.assertNothingCut(dialog)

    def test_updates_cost_little_cpu_time(self):
        dialog = self.progressing()
        count = 5000
        size = count * 1048576
        dialog.show_progress(self.first, 0, size)
        started = time.process_time()
        for i in range(count):
            dialog.show_progress(self.first, i * 1048576, size)
            if i % 50 == 0:
                self.app.processEvents()
        spent = time.process_time() - started
        # 高さを毎回計算すると 5,000 回で 4 秒前後、文の差し替えだけなら 0.1 秒前後。遅い PC でも通る上限にする
        self.assertLess(spent, 1.5, f"進み具合の更新 {count:,} 回に CPU 時間を {spent:.2f} 秒使いました")
        self.assertNothingCut(dialog)


def link_folder(link, target):
    """フォルダーへのリンクを作る。作れない PC では None を返す。"""
    try:
        os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        try:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        except (ImportError, AttributeError, OSError):
            return None
    return link


class LtxLinkedFolderNoteTest(unittest.TestCase):
    """登録の文は、作成のときと同じ場所（リンクをたどった先）の名前で、dev と distilled を見分ける。"""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def model(self, name, where="登録"):
        """登録の判定を通る、最小の LTX-Video 0.9.7 のフォルダーを置く。"""
        folder = self.root / where / name
        for part in ("tokenizer", "scheduler", "transformer", "vae", "text_encoder"):
            (folder / part).mkdir(parents=True)
        (folder / "model_index.json").write_text(json.dumps({"_class_name": "LTXConditionPipeline"}), encoding="utf8")
        (folder / "transformer" / "config.json").write_text(
            json.dumps({"_class_name": "LTXVideoTransformer3DModel"}), encoding="utf8")
        for part, weight in (("transformer", "diffusion_pytorch_model"), ("vae", "diffusion_pytorch_model"),
                             ("text_encoder", "model")):
            (folder / part / f"{weight}.safetensors").write_bytes(b"weights")
        (folder / "tokenizer" / "spiece.model").write_bytes(b"vocabulary")
        (folder / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf8")
        return folder

    def used_in_generation(self, folder):
        """作成の処理が受け取る場所で決まる設定。"""
        env = {}
        configure({"engine": "ltx", "model_path": str(folder)}, env)
        return ltx_video.variant_097(env[ENV_KEYS["ltx"]])

    def linked(self, link_name, target_name):
        target = self.model(target_name, where="実体")
        (self.root / "リンク").mkdir(exist_ok=True)
        link = link_folder(self.root / "リンク" / link_name, target)
        if link is None:
            self.skipTest("この PC では、フォルダーへのリンクを作れません")
        return link

    def test_link_named_distilled_to_a_dev_folder_is_told_as_dev(self):
        link = self.linked("LTX-Video-0.9.7-distilled", "ltx097")
        self.assertEqual(self.used_in_generation(link), "dev")
        note = ltx_video.registration_note(link)
        self.assertIn("LTX-Video 0.9.7 dev の設定（30 ステップ）で使います。", note)
        self.assertNotIn("distilled の設定", note)
        self.assertIn("リンクをたどった先のフォルダー「ltx097」", note)

    def test_link_with_a_plain_name_to_a_distilled_folder_is_told_as_distilled(self):
        link = self.linked("ltx097", "LTX-Video-0.9.7-distilled")
        self.assertEqual(self.used_in_generation(link), "distilled")
        note = ltx_video.registration_note(link)
        self.assertIn("LTX-Video 0.9.7 distilled の設定（8 ステップ）で使います。", note)
        self.assertNotIn("dev の設定", note)
        self.assertIn("リンクをたどった先のフォルダー「LTX-Video-0.9.7-distilled」", note)

    def test_note_agrees_with_generation_for_every_way_of_placing(self):
        placed = [self.model("LTX-Video-0.9.7-dev"), self.model("LTX-Video-0.9.7-distilled"),
                  self.model("LTX-Video-0.9.7-Distilled", where="大文字"), self.model("ltx-distill-test"),
                  self.model("abc", where="hub/models--Lightricks--LTX-Video-0.9.7-distilled/snapshots"),
                  self.model("abc", where="hub/models--Lightricks--LTX-Video-0.9.7-dev/snapshots")]
        for link_name, target_name in (("LTX-Video-0.9.7-distilled", "plain"), ("plain2", "ltx-0.9.7-distilled")):
            target = self.model(target_name, where="実体")
            (self.root / "リンク").mkdir(exist_ok=True)
            link = link_folder(self.root / "リンク" / link_name, target)
            if link is not None:
                placed.append(link)
        for folder in placed:
            with self.subTest(folder=str(folder.relative_to(self.root))):
                variant = self.used_in_generation(folder)
                self.assertIn(f"LTX-Video 0.9.7 {variant} の設定（{ltx_video.steps_097(variant)} ステップ）で使います。",
                              ltx_video.registration_note(folder))

    def test_note_names_the_word_that_is_looked_for(self):
        # 実際に見ているのは distill の 5 文字までで、大文字と小文字は区別しない
        for name in ("ltx-distill-test", "LTX-Video-0.9.7-Distilled"):
            with self.subTest(name=name):
                note = ltx_video.registration_note(self.model(name))
                self.assertIn("distilled の設定（8 ステップ）", note)
                self.assertIn("フォルダーの名前に distill が入っているかで見分けます（大文字と小文字は区別しません）。", note)
                self.assertIn("dev の重みを使うときは、名前に distill が入っていないフォルダーを選んでください。", note)
        note = ltx_video.registration_note(self.model("LTX-Video-0.9.7-dev"))
        self.assertIn("フォルダーの名前に distill が入っているかで見分けます（大文字と小文字は区別しません）。", note)
        self.assertIn("distilled の重みを使うときは、名前に distilled を入れたフォルダーを選んでください。", note)

    def test_note_names_the_folder_looked_at_in_the_hub_cache(self):
        repository = "models--Lightricks--LTX-Video-0.9.7-distilled"
        note = ltx_video.registration_note(self.model("abc", where=f"hub/{repository}/snapshots"))
        self.assertIn("distilled の設定（8 ステップ）", note)
        self.assertIn(f"snapshots の上のフォルダー「{repository}」の名前も見ます。", note)

    def test_plain_folder_gets_no_extra_sentence(self):
        note = ltx_video.registration_note(self.model("LTX-Video-0.9.7-dev"))
        self.assertNotIn("リンク", note)
        self.assertNotIn("snapshots", note)

    def test_folders_that_are_not_ltx_097_still_get_no_note(self):
        self.assertEqual(ltx_video.registration_note(self.root / "無いフォルダー"), "")
        other = self.model("LTX-Video-0.9.5-distilled")
        (other / "model_index.json").write_text(json.dumps({"_class_name": "LTXPipeline"}), encoding="utf8")
        self.assertEqual(ltx_video.registration_note(other), "")


if __name__ == "__main__":
    unittest.main()
