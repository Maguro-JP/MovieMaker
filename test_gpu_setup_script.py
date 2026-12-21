"""Setup-GPU.cmd must not keep an old ready marker across a failed re-run (Issue 60)."""
from pathlib import Path
import unittest

SCRIPT = (Path(__file__).resolve().parent / "Setup-GPU.cmd").read_text(encoding="utf8").splitlines()


class SetupScriptTest(unittest.TestCase):
    def test_old_ready_marker_is_removed_before_any_step_can_fail(self):
        removal = next(i for i, line in enumerate(SCRIPT) if line.lower().startswith("if exist") and "\\ready" in line and " del " in line.lower())
        first_failure = next(i for i, line in enumerate(SCRIPT) if "goto failed" in line)
        self.assertLess(removal, first_failure)

    def test_ready_is_written_only_after_the_final_check(self):
        write = next(i for i, line in enumerate(SCRIPT) if line.startswith("echo OK>") and "\\ready" in line)
        last_check = max(i for i, line in enumerate(SCRIPT) if "goto failed" in line)
        self.assertGreater(write, last_check)


    def test_python_312_is_not_a_prerequisite(self):
        text = "\n".join(SCRIPT)
        self.assertIn("goto with_py", text)
        self.assertIn("uv-x86_64-pc-windows-msvc.zip", text)
        self.assertRegex(text, r'uv\.exe" venv --seed --python 3\.12 .*--allow-existing "%ENVROOT%"')
        self.assertNotIn("Requires Python 3.12", text)
        venv_lines = [l for l in SCRIPT if " venv " in l]
        self.assertTrue(all("goto failed" in l for l in venv_lines))


class UvPinTest(unittest.TestCase):
    def test_uv_version_is_pinned_in_both_paths(self):
        # 「最新」を取ると、uv の将来の版で引数が変わったときに準備が止まる。
        from moviemaker import gpu_setup
        text = "\n".join(SCRIPT)
        self.assertNotIn("releases/latest", text)
        self.assertNotIn("releases/latest", gpu_setup.UV_URL)
        version = gpu_setup.UV_URL.split("/download/")[1].split("/")[0]
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")
        self.assertIn(f"/download/{version}/", text)
