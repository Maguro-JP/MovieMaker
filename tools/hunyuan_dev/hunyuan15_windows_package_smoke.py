"""Noninteractive admission for the exact frozen Windows Dev executable."""
from hunyuan15_media_pair import media_pair
from hunyuan15_package_smoke import check_roundtrip, PackageSmokeError


def windows_package_check(assets, python, ffmpeg, ffprobe, *, discover, windows, frozen,
                          resolve_media=media_pair, verify_media=check_roundtrip):
    source = "override" if python is not None else "PythonCore registry"
    media_source = "override" if ffmpeg is not None or ffprobe is not None else "bundled"
    report = {"schema":"hunyuan15-windows-package-v1", "ok":False,
              "windows":windows, "frozen":frozen, "gpu_tested":False,
              "python":{"source":source,"ok":False},
              "media":{"source":media_source,"ok":False}}
    def fail(stage, reason):
        report.update(stage=stage, reason=reason)
        return 1, report
    if not windows or not frozen:
        return fail("host","Requires the frozen Windows MovieMaker Dev executable.")
    if (ffmpeg is None) != (ffprobe is None):
        return fail("media","Supply both --ffmpeg and --ffprobe or neither.")
    try:
        path = discover(python)
    except (OSError, ValueError):
        path = None
    if path is None:
        return fail("python","No launchable CPython 3.12 x64 found through the selected source.")
    report["python"].update(ok=True, path=str(path), version="3.12", arch="x64")
    pair = resolve_media(assets, ffmpeg, ffprobe, windows=True)
    if pair is None:
        return fail("media","Media tools are missing, relative, or point to the same executable.")
    try:
        checked = verify_media(pair)
    except (PackageSmokeError, OSError, ValueError) as exc:
        return fail("media",str(exc))
    report["media"].update(ok=True, roundtrip=checked)
    report.update(ok=True, stage="done")
    return 0, report
