import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from functools import partial
from threading import Event

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from hunyuan15_models_dialog import ModelsDialog
from hunyuan15_runtime_panel import RuntimePanel
from hunyuan15_fetch_snapshot import acquire_snapshot
from hunyuan15_snapshot_verify import verify_snapshot
from test_fetch_snapshot import GOOD, inputs, server


def wait_for(predicate):
    for _ in range(400):
        if predicate():
            return
        QTest.qWait(15)
    assert predicate()


def click(button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


def test_panel_mode_consent_real_transport_and_offline_check(tmp_path, inputs):
    app = QApplication.instance() or QApplication([])
    cache, registry = inputs
    with server(GOOD) as (get, calls):
        build = partial(ModelsDialog,
                        acquire=partial(acquire_snapshot, _registry=registry, _open=get),
                        verify=partial(verify_snapshot, _registry=registry), registry=registry)
        panel = RuntimePanel(tmp_path, None, make_models=build)
        panel.show()
        click(panel.models_button)
        dlg = panel.child
        assert dlg.cache == cache
        assert not dlg.fetch.isEnabled() and not calls and not panel.models_button.isEnabled()
        for index, mode in enumerate(("text", "image")):
            dlg.mode.setCurrentIndex(index)
            click(dlg.check)
            wait_for(lambda: dlg.job is None)
            assert "未取得" in dlg.status.text() and len(calls) == index * 2
            click(dlg.answer)
            assert dlg.fetch.isEnabled()
            click(dlg.fetch)
            wait_for(lambda: dlg.job is None)
            assert "確認しました" in dlg.status.text()
            assert verify_snapshot(cache, mode, _registry=registry).is_dir()
            assert not dlg.answer.isChecked()
        assert len(calls) == 4
        click(dlg.close_button)
        wait_for(lambda: panel.child is None)
        assert panel.models_button.isEnabled() and not panel.render_button.isEnabled()
        panel.close()


def test_cancel_and_no_auto_acquisition(tmp_path):
    app = QApplication.instance() or QApplication([])
    started = Event()
    def wait_then_cancel(cache, mode, *, confirmed, cancel, progress):
        assert confirmed and mode == "text"
        started.set()
        assert dlg.job.stop.wait(4)
        assert cancel()
        raise InterruptedError
    dlg = ModelsDialog(tmp_path, acquire=wait_then_cancel)
    dlg.show()
    click(dlg.answer)
    dlg.mode.setCurrentIndex(1)
    assert not dlg.fetch.isEnabled()
    dlg.mode.setCurrentIndex(0)
    click(dlg.answer)
    click(dlg.fetch)
    wait_for(started.is_set)
    dlg.close()
    assert dlg.isVisible()
    click(dlg.cancel)
    wait_for(lambda: dlg.job is None)
    assert "中止しました" in dlg.status.text()
    assert not dlg.fetch.isEnabled()
    dlg.close()


def test_render_readiness_uses_mode_and_never_hashes_on_check(tmp_path, inputs):
    from hunyuan15_render_dialog import RenderDialog
    from hunyuan15_snapshot_verify import check_snapshot_presence
    app = QApplication.instance() or QApplication([])
    cache, registry = inputs
    with server(GOOD) as (get, _):
        text = acquire_snapshot(cache, "text", confirmed=True, _registry=registry, _open=get)
    errors = []
    def run(_req, _path):
        from hunyuan15_managed_render import RenderError
        try:
            verify_snapshot(cache, "text", _registry=registry)
        except ValueError as e:
            errors.append(str(e))
            raise RenderError("モデルの内容が固定版と一致しません。")
    dlg = RenderDialog(run, check_model=partial(check_snapshot_presence, cache, _registry=registry))
    dlg.show()
    wait_for(lambda: dlg.model_job is None)
    assert dlg.submit.isEnabled() and "内容を照合" in dlg.model_state.text()
    dlg.mode.setCurrentIndex(1)
    wait_for(lambda: dlg.model_job is None)
    assert not dlg.submit.isEnabled() and "未取得" in dlg.model_state.text()
    dlg.start()
    assert dlg.job is None
    dlg.mode.setCurrentIndex(0)
    wait_for(lambda: dlg.model_job is None)
    # Same-length corruption deliberately passes presence; the render gate catches it.
    (text / "model_index.json").write_bytes(b"xyz")
    click(dlg.recheck)
    wait_for(lambda: dlg.model_job is None)
    assert dlg.submit.isEnabled()
    dlg.prompt.setPlainText("キャラ")
    dlg.output.setText(str(tmp_path / "未保存.mp4"))
    click(dlg.submit)
    wait_for(lambda: dlg.job is None)
    assert len(errors) == 1 and not (tmp_path / "未保存.mp4").exists()
    dlg.close()


def test_model_repair_requires_explicit_choice_and_resets_on_mode_change(tmp_path, inputs):
    app = QApplication.instance() or QApplication([])
    cache, registry = inputs
    calls = []

    def acquire(root, mode, *, confirmed, cancel, progress, repair=False):
        calls.append((root, mode, confirmed, repair))

    dlg = ModelsDialog(tmp_path, acquire=acquire, registry=registry)
    dlg.show()
    assert not dlg.repair.isEnabled()
    click(dlg.answer)
    assert dlg.repair.isEnabled() and not dlg.repair.isChecked()
    click(dlg.repair)
    dlg.mode.setCurrentIndex(1)
    assert not dlg.repair.isChecked() and not dlg.answer.isChecked()
    click(dlg.answer)
    click(dlg.fetch)
    wait_for(lambda: dlg.job is None)
    assert calls == [(cache, "image", True, False)]
    click(dlg.answer)
    click(dlg.repair)
    click(dlg.fetch)
    wait_for(lambda: dlg.job is None)
    assert calls[-1] == (cache, "image", True, True)
    assert not dlg.repair.isChecked() and not dlg.answer.isChecked()
    dlg.close()
