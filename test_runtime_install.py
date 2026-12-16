from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
import unittest

try:
    import py7zr
except ModuleNotFoundError:
    py7zr = None

from moviemaker import managed_runtime as managed, runtime_install as install
from moviemaker import standalone_runtime_archive as source


def member(name, *, linked=False, size=3):
    return SimpleNamespace(filename=name, is_symlink=linked, is_directory=False,
                           is_file=True, uncompressed=size)


class ArchiveShapeTest(unittest.TestCase):
    def test_pins_only_the_same_official_archive(self):
        self.assertEqual(source.ASSET_SHA256, managed.ARCHIVE_SHA256)
        self.assertEqual(source.ASSET_BYTES, managed.ARCHIVE_BYTES)
        self.assertEqual(source.ASSET_URL, managed.ARCHIVE_URL)

    def test_blocks_escapes_links_reserved_names_and_case_collisions(self):
        for entries in ([member("../outside")], [member("C:/evil")], [member("good/CON.exe")],
                        [member("good/payload:stream")], [member("file/.. ")],
                        [member("same/foo"), member("SAME/Foo")],
                        [member("alias", linked=True)], [member("big", size=install.MAX_UNPACKED_BYTES + 1)]):
            with self.subTest(entries=entries), self.assertRaises(install.InstallError):
                install._inspect(entries)


@unittest.skipIf(py7zr is None, "py7zr bundled extractor required")
class RuntimeExtractionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.archive = self.base / "fixture.7z"
        self.target = managed.runtime_directory(self.base)

    def fixture(self):
        with py7zr.SevenZipFile(self.archive, "w") as archive:
            archive.writestr(b"fixture Python", f"{install.ARCHIVE_BASE}/{managed.PYTHON}")
            archive.writestr(b"fixture entry", f"{install.ARCHIVE_BASE}/{managed.MAIN}")
            archive.writestr(b"fixture license", f"{install.ARCHIVE_BASE}/ComfyUI/LICENSE")

    def test_extracts_verified_archive_and_reuses_without_replacing_data(self):
        self.fixture()
        verified = source.RuntimeArchiveState(self.archive, "verified")
        with mock.patch.object(source, "verify_runtime_archive", return_value=verified) as check:
            made = install.install_runtime(confirmed_asset_id=source.ASSET_ID, local_app_data=self.base)
            self.assertEqual(made, self.target)
            self.assertEqual((made / managed.PYTHON).read_bytes(), b"fixture Python")
            expected = managed._verified_runtime(self.target)
            self.assertEqual(expected[1], self.target / managed.MAIN)
            (made / "user-data").write_bytes(b"untouched")
            self.assertEqual(install.install_runtime(confirmed_asset_id=source.ASSET_ID,
                                                     local_app_data=self.base), made)
        self.assertEqual(check.call_count, 2)
        self.assertEqual((made / "user-data").read_bytes(), b"untouched")

    def test_changed_archive_is_not_published(self):
        self.fixture()
        states = (source.RuntimeArchiveState(self.archive, "verified"),
                  source.RuntimeArchiveState(self.archive, "invalid"))
        with mock.patch.object(source, "verify_runtime_archive", side_effect=states), \
                self.assertRaisesRegex(install.InstallError, "変更"):
            install.install_runtime(confirmed_asset_id=source.ASSET_ID, local_app_data=self.base)
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.target.parent.iterdir()), [])

    def test_premature_or_invalid_setup_does_not_create_managed_directory(self):
        with self.assertRaises(install.InstallError):
            install.install_runtime(confirmed_asset_id=0, local_app_data=self.base)
        self.assertFalse(self.target.parent.exists())
        with self.assertRaises(install.InstallError):
            install.install_runtime(confirmed_asset_id=source.ASSET_ID, local_app_data=self.base)
        self.assertFalse(self.target.parent.exists())


if __name__ == "__main__":
    unittest.main()
