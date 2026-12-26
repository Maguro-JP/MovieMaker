"""「モデル一覧」のモデルの配布元を見て、変わった所を知らせる。月に 1 回、手で動かす（docs/models.md）。

版は固定してあるので、配布元が進んでも、アプリの動きは変わらない。見直すきっかけを見つけるための物。
読むだけで、ファイルの取得も書き換えもしない。
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moviemaker.model_catalog import ENTRIES  # noqa: E402

API = "https://huggingface.co/api/models/"


def fetch(path):
    with urllib.request.urlopen(API + path, timeout=30) as answer:
        return json.load(answer)


def license_of(info):
    return next((tag.split(":", 1)[1] for tag in info.get("tags", ()) if tag.startswith("license:")), "")


def look(entry, ask=fetch):
    """気を付けることの一覧。無ければ空。"""
    repository = "/".join(entry.source.split("/")[3:5])
    try:
        pinned = ask(f"{repository}/revision/{entry.revision}")
        latest = ask(repository)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            return ["配布元が、続けて読むのを断りました（429）。数分おいて、もう一度動かしてください"]
        return [f"配布元を読めません（{error.code}）。取得できなくなっていないかを確かめてください"]
    except (OSError, ValueError) as error:
        return [f"通信できませんでした（{error}）"]
    found = []
    if latest.get("gated"):
        found.append("取得に同意の手順が要るようになりました")
    if license_of(latest) != license_of(pinned):
        found.append(f"利用条件が変わりました: {license_of(pinned) or '記載なし'} から {license_of(latest) or '記載なし'}")
    if latest.get("sha") != entry.revision:
        found.append(f"配布元の版が進んでいます: {latest.get('sha', '')[:8]}（{latest.get('lastModified', '')[:10]}）")
    return found


def main():
    noted = 0
    for entry in ENTRIES:
        if entry.model_id:
            found = look(entry)
            noted += bool(found)
            print(f"{entry.label}: " + ("、".join(found) or "変わりはありません"))
    return 1 if noted else 0


if __name__ == "__main__":
    sys.exit(main())
