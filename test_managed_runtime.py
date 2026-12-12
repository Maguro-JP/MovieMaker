"""準備状態の検証。CUDA実行や動画生成の合格を意味しない。"""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from moviemaker import managed_runtime as m


class ManagedRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name).resolve()
        self.root = m.runtime_directory(self.base)
        self.model = self.base / "shared models"
        self.session = self.base / "private session"
        self.env = {"PATH": "other Python", "PYTHONPATH": "outside",
                    "SystemRoot": r"C:\Windows", "HF_HOME": "legacy",
                    "HTTPS_PROXY": "https://elsewhere.invalid", "AWS_ACCESS_KEY_ID": "sensitive"}

    def fake_provision(self):
        files = {}
        for name in (m.PYTHON, m.MAIN):
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            data = ("fixture only, " + name).encode()
            p.write_bytes(data)
            files[name] = hashlib.sha256(data).hexdigest()
        (self.root / "moviemaker-runtime.json").write_text(json.dumps(
            {"profile": m.PROFILE, "release": m.RELEASE, "archive_sha256": m.ARCHIVE_SHA256,
             "files": files}), encoding="utf-8")

    def plan(self):
        return m.start_plan(runtime_root=self.root, model_snapshot=self.model,
                            session_root=self.session, port=34215, environment=self.env)

    def test_never_searches_system_python_or_already_running_comfy(self):
        with self.assertRaises(m.RuntimeUnavailable):
            self.plan()
        self.assertFalse(self.root.exists())
        self.assertFalse(self.session.exists())

    def test_owned_plan_is_loopback_offline_and_preserves_paths_with_spaces(self):
        self.fake_provision()
        p = self.plan()
        self.assertEqual(p.arguments[0], str(self.root / m.PYTHON))
        self.assertEqual(p.arguments[2], str(self.root / m.MAIN))
        self.assertEqual(p.arguments[p.arguments.index("--listen")+1], "127.0.0.1")
        self.assertEqual(p.arguments[p.arguments.index("--user-directory")+1], str(self.session/"user"))
        self.assertIn("--disable-auto-launch", p.arguments)
        self.assertIn("--disable-all-custom-nodes", p.arguments)
        self.assertIn("--offline", p.arguments)
        self.assertIn("--disable-assets", p.arguments)
        self.assertIn("--disable-metadata", p.arguments)
        self.assertNotIn("--windows-standalone-build", p.arguments)
        self.assertEqual(p.env["HF_HUB_OFFLINE"], "1")
        self.assertNotIn("PYTHONPATH", p.env)
        self.assertNotIn("HTTPS_PROXY", p.env)
        self.assertNotIn("AWS_ACCESS_KEY_ID", p.env)
        self.assertEqual(json.loads(p.model_config)["moviemaker"]["base_path"], str(self.model))
        self.assertFalse(self.session.exists())
        self.assertEqual(self.env["PATH"], "other Python")

    def test_tamper_after_install_is_not_launched(self):
        self.fake_provision()
        (self.root / m.MAIN).write_text("other main", encoding="utf-8")
        with self.assertRaisesRegex(m.RuntimeUnavailable, "照合"):
            self.plan()


if __name__ == "__main__":
    unittest.main()
