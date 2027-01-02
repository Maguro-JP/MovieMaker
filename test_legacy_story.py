"""Legacy short-film identity and no-implicit-generation regression."""
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from moviemaker import story as core, getting_started
from moviemaker.desktop import Editor
from moviemaker.story_view import StoryView

app = QApplication.instance() or QApplication([])


class LegacyShortFilmTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"LLM_HOME": str(self.root), "ATELIER_HOME": str(self.root)}))
        self.enterContext(patch.object(getting_started, "h3_first", return_value=False))

    def old_file(self, engine):
        path = self.root / f"{engine}.story.json"
        data = {"story_version": 1, "brief": "海", "shots": [{"action": "波", "words": "海", "seconds": 4, "fx": "波", "take": 3}],
                "engine": engine, "seed": 892, "anchor": True, "voice": False, "subtitles": False, "output": {"looks": ["波"]}}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        return path

    def test_roundtrip_all_known_legacy_ids(self):
        for old in core.GONE_ENGINES:
            with self.subTest(old=old):
                path = self.old_file(old)
                before = core.Story.load(path)
                self.assertEqual(before.engine, old)
                before.save(path)
                after = core.Story.load(path)
                self.assertEqual(after, before)
                self.assertEqual((after.seed, after.anchor, after.looks), (892, True, ("波",)))
        path = self.old_file("unknown-engine")
        with self.assertRaises(ValueError):
            core.Story.load(path)

    def test_existing_old_footage_reused_and_new_work_blocked(self):
        for old in core.GONE_ENGINES:
            with self.subTest(old=old):
                path = self.old_file(old)
                story = core.Story.load(path)
                shot = story.shots[0]
                with patch.object(core, "ready_work_folder") as work, patch.object(core, "generate") as gen:
                    with self.assertRaisesRegex(ValueError, "旧生成モデル"):
                        core.produce(story, self.root, lambda: None, lambda _:None)
                    with self.assertRaisesRegex(ValueError, "旧生成モデル"):
                        core.visual(story, shot, self.root, lambda: None, lambda _:None)
                    work.assert_not_called()
                    gen.assert_not_called()
                    # Existing path identity only: this fixture is not a decodable MP4.
                    asset = core.made_path(story, shot, self.root)
                    asset.parent.mkdir(exist_ok=True)
                    asset.write_bytes(b"existing legacy bytes")
                    story = core.Story.load(path)
                    self.assertEqual(story.shots[0].made.engine, old)
                    self.assertEqual(core.visual(story, story.shots[0], self.root, lambda:None, lambda _:None), asset)
                    for engine in core.ENGINES:
                        modern = replace(story, engine=engine)
                        self.assertEqual(core.visual(modern, modern.shots[0], self.root, lambda:None, lambda _:None), asset)
                    story.save(path)
                    self.assertEqual(core.Story.load(path).shots[0].made.engine, old)
                    gen.assert_not_called()

    def test_legacy_recorded_blend_does_not_switch_to_another_file(self):
        path = self.old_file("turbo")
        story = core.Story.load(path)
        shot = story.shots[0]
        plain = core.made_path(story, shot, self.root)
        plain.parent.mkdir(exist_ok=True)
        blend = core.blended_path(plain)
        plain.write_bytes(b"different existing plain clip")
        blend.write_bytes(b"recorded prior blend clip")
        original = replace(story, shots=(replace(shot, made=core.Made("turbo", str(blend))),))
        original.save(path)
        story = core.Story.load(path)
        self.assertEqual(story.shots[0].made.path, str(blend))
        with patch.object(core, "generate") as generate:
            for engine in ("turbo", "vace", "fine", "h3"):
                changed = replace(story, engine=engine)
                self.assertEqual(core.visual(changed, changed.shots[0], self.root, lambda: None, lambda _: None), blend)
            blend.unlink()
            with self.assertRaisesRegex(ValueError, "旧生成モデル"):
                core.visual(story, story.shots[0], self.root, lambda: None, lambda _: None)
            generate.assert_not_called()
        self.assertEqual(plain.read_bytes(), b"different existing plain clip")

    def test_editing_the_old_shot_does_not_reuse_outdated_footage(self):
        path = self.old_file("vace")
        story = core.Story.load(path)
        old = core.made_path(story, story.shots[0], self.root)
        old.parent.mkdir(exist_ok=True)
        old.write_bytes(b"prior artwork")
        story = core.Story.load(path)
        with patch.object(core, "generate") as generate:
            for changed in (replace(story, seed=893),
                            replace(story, shots=(replace(story.shots[0], action="雪が降る"),))):
                with self.assertRaisesRegex(ValueError, "旧生成モデル"):
                    core.visual(changed, changed.shots[0], self.root, lambda: None, lambda _: None)
            generate.assert_not_called()
        self.assertEqual(old.read_bytes(), b"prior artwork")

    def test_completed_legacy_story_exports_real_existing_media_without_ai(self):
        import hashlib
        import wave
        from moviemaker.pipeline import ffmpeg_run, find_ffmpeg
        from moviemaker.media_check import require_decodable_video
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg required")
        story = core.Story("海", (core.Shot("波", seconds=1),), engine="vace", mood="なし",
                           voice=False, subtitles=False, anchor=True)
        path = self.root / "legacy.story.json"
        story.save(path)
        asset = core.made_path(story, story.shots[0], self.root)
        asset.parent.mkdir(exist_ok=True)
        ffmpeg_run(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=64x64:rate=24:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(asset)], check=True)
        original_digest = hashlib.sha256(asset.read_bytes()).hexdigest()
        story = core.Story.load(path)
        self.assertEqual(story.shots[0].made.engine, "vace")
        sound = core.voice_path(story, story.shots[0], self.root)
        with wave.open(str(sound), "wb") as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(48000)
            wav.writeframes(b"\0" * 96000)
        with patch.object(core, "generate", side_effect=AssertionError("unexpected visual generation")) as gen, \
                patch.object(core, "worker", side_effect=AssertionError("unexpected AI audio")) as worker:
            out = core.produce(story, self.root, lambda: None, lambda _: None)
        gen.assert_not_called(); worker.assert_not_called()
        self.assertTrue(out.is_file())
        require_decodable_video(out)
        self.assertEqual(hashlib.sha256(asset.read_bytes()).hexdigest(), original_digest)
        self.assertEqual(core.Story.load(out.with_suffix(".story.json")).engine, "vace")
        self.assertEqual(core.Story.load(out.with_suffix(".story.json")).shots[0].made.engine, "vace")

    def test_existing_legacy_footage_does_not_require_missing_reference_after_switch(self):
        ref = self.root / "old-reference.png"
        ref.write_bytes(b"original reference fingerprint")
        story = core.Story("海", (core.Shot("波", seconds=1),), engine="vace", reference=str(ref),
                           anchor=True, mood="なし", voice=False, subtitles=False)
        path = self.root / "old-ref.story.json"
        story.save(path)
        asset = core.made_path(story, story.shots[0], self.root)
        asset.parent.mkdir(exist_ok=True)
        asset.write_bytes(b"existing legacy footage")
        story = core.Story.load(path)
        self.assertTrue(story.shots[0].made.picture)
        story.save(path)
        ref.unlink()
        editor = Editor(settings=QSettings(str(self.root / "ref-s.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.close)
        view = StoryView(editor)
        try:
            view.saved = view.snapshot()
            with patch.object(view, "refresh_boards"):
                view.open_file(str(path))
            self.assertEqual(view.snapshot().engine, "vace")
            view.engine.setCurrentIndex(view.engine.findData("h3"))
            self.assertTrue(core.usable(view.snapshot(), view.snapshot().shots[0], self.root))
            # No new visual is being created. Missing reference cannot make a retained asset unusable.
            with patch.object(view, "check_picture", side_effect=AssertionError("unexpected reference check")) as check, \
                    patch.object(view, "render_needs_ai", return_value=False), \
                    patch.object(view, "setup_offered") as setup, patch.object(view, "run") as run, \
                    patch("moviemaker.story_view.cloud_view.budget_for", return_value=(True, None)) as budget:
                view.start_render()
                check.assert_not_called(); setup.assert_not_called(); run.assert_called_once()
                self.assertEqual((budget.call_args.args[1], budget.call_args.args[2]), ("", []))
            # A deliberate remake is new work and must still check the reference.
            view.table.setCurrentCell(0, 1)
            with patch.object(view, "check_picture", side_effect=ValueError("資料絵がありません")) as check, \
                    patch.object(view, "setup_offered") as setup, patch.object(view, "run") as run:
                view.start_render(True)
                check.assert_called_once(); setup.assert_not_called(); run.assert_not_called()
            self.assertEqual(asset.read_bytes(), b"existing legacy footage")
        finally:
            view.saved = view.snapshot(); view.reject(); view.deleteLater()

    def test_whole_undo_restores_legacy_model_and_media_settings(self):
        ref = self.root / "old.png"
        ref.write_bytes(b"old reference")
        path = self.old_file("vace")
        old = replace(core.Story.load(path), reference=str(ref), canvas="縦 9:16", join="クロスフェード")
        old.save(path)
        editor = Editor(settings=QSettings(str(self.root / "undo-s.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.close)
        view = StoryView(editor)
        try:
            view.saved = view.snapshot()
            with patch.object(view, "refresh_boards"):
                view.open_file(str(path))
                before = view.snapshot()
                view.remember("別の方式にする")
                view.engine.setCurrentIndex(view.engine.findData("h3"))
                view.set_reference("")
                view.seed.setValue(123)
                view.canvas.setCurrentText("横 16:9")
                view.join.setCurrentIndex(0)
                view.anchor = False
                view.undo()
                after = view.snapshot()
            self.assertEqual((after.engine, after.reference, after.seed, after.canvas, after.join, after.anchor),
                             (before.engine, before.reference, before.seed, before.canvas, before.join, before.anchor))
        finally:
            view.saved = view.snapshot(); view.reject(); view.deleteLater()

    def test_qt_open_save_and_explicit_model_choice(self):
        settings = QSettings(str(self.root / "s.ini"), QSettings.Format.IniFormat)
        editor = Editor(settings=settings)
        self.addCleanup(editor.close)
        view = StoryView(editor)
        try:
            for old in core.GONE_ENGINES:
                with self.subTest(old=old):
                    # No existing video: don't launch a playback worker.
                    path = self.old_file(old)
                    view.saved = view.snapshot()
                    with patch.object(view, "refresh_boards"):
                        view.open_file(str(path))
                    self.assertEqual(view.snapshot().engine, old)
                    self.assertEqual((view.snapshot().anchor, view.snapshot().looks), (True, ("波",)))
                    self.assertIn("旧モデル・新規作成不可", view.engine.currentText())
                    self.assertFalse(view.engine.model().item(view.engine.currentIndex()).isEnabled())
                    self.assertTrue(view.save())
                    self.assertEqual(core.Story.load(path).engine, old)
                    with patch.object(view, "setup_offered") as setup, patch.object(view, "run") as run:
                        view.start_render()
                        setup.assert_not_called()
                        run.assert_not_called()
                        self.assertIn("旧生成モデル", view.status.text())
                    # Changing this enabled item is the user's deliberate substitute.
                    view.engine.setCurrentIndex(view.engine.findData("h3"))
                    self.assertEqual(view.snapshot().engine, "h3")
                    self.assertTrue(view.save())
                    self.assertEqual(core.Story.load(path).engine, "h3")
        finally:
            view.saved = view.snapshot()
            view.reject()
            view.deleteLater()


if __name__ == "__main__":
    unittest.main()
