"""日本語の指示の訳し方（moviemaker/generate_ai.py の translate）を、決まった文で採点する。

訳し方を変えたときに、変える前と同じ文で比べるための物。本物の翻訳モデルで訳すので、CI では動かさない。
AI 用の Python（onnxruntime、sentencepiece、numpy）で動かす。翻訳モデルは、アプリと同じ場所
（MOVIEMAKER_TRANSLATOR のフォルダーか、Hugging Face のキャッシュ）から読む。

使い方（リポジトリの直下で）:
    python tools/mt_eval/score.py                       dev と heldout を訳して採点する
    python tools/mt_eval/score.py heldout               片方だけを訳して採点する
    python tools/mt_eval/score.py video                 動画の指示でよく使う言い方（video_dev と video_heldout）を採点する
    python tools/mt_eval/score.py --save after.jsonl    訳を控える（1 行に 1 文。id、kind、ja、out、err、sec）
    python tools/mt_eval/score.py --load after.jsonl    控えた訳を採点する（翻訳モデルは使わない）
    python tools/mt_eval/score.py --against before.jsonl  控えた前の訳より点が下がった文を、全部並べる

評価の文（dev.jsonl、heldout.jsonl、video_dev.jsonl、video_heldout.jsonl）は、1 行に 1 文。
    ja        指示の文
    kind      種類（scene、motion、camera、style、mixed、settings、long、short、video、action（動作））
    must      訳に入っているはずの語の組の一覧。組の中のどれかが入っていれば、その組は当たり
    must_not  訳に入っていてはいけない語（秒数、頼む言い方など）
dev の付く物は訳し方を調整するときに見る文。heldout の付く物は調整には使わず、最後に確かめるための文。

点の付け方: 訳を小文字にして比べる。1 文の点 = 当たった組の数 ÷ 組の数。
must_not の語が入った文と、エラーになった文は 0 点。「全部当たり」は、全部の組が当たり、must_not に当たらない文。
「I・we・you」は、原文に無い一人称・二人称が訳に出た文の数（点には入れない。指示に無い人物が出る訳を数える）。
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ("dev", "heldout", "video_dev", "video_heldout")
KINDS = ("video", "action", "thing", "scene", "motion", "camera", "style", "mixed", "settings", "long", "short")
_PERSON = re.compile(r"\b(?:i|we|you|my|our|your|me|us)\b|\b(?:i|we|you)'(?:m|ll|ve|re|d)\b")
_JA_PERSON = re.compile(r"私|僕|俺|わたし|ぼく|あなた|君|自分")


def score_one(row, out, err):
    text = " " + (out or "").lower()
    missed = [group for group in row["must"] if not any(term.lower() in text for term in group)]
    banned = [term for term in row["must_not"] if term.lower() in text]
    points = (len(row["must"]) - len(missed)) / len(row["must"]) if row["must"] else 1.0
    return {"points": 0.0 if banned or err else points, "perfect": not (missed or banned or err), "missed": missed,
            "banned": banned, "person": bool(_PERSON.search(text)) and not _JA_PERSON.search(row["ja"])}


def gold(splits):
    return {row["id"]: {**row, "split": split} for split in splits
            for row in map(json.loads, (HERE / f"{split}.jsonl").read_text(encoding="utf8").splitlines())}


def translate_all(rows):
    """generate_ai を、ワーカーと同じく単体のスクリプトとして読み、1 文ずつ訳す。"""
    sys.path.insert(0, str(HERE.parents[1] / "moviemaker"))
    import generate_ai
    generate_ai.stage = lambda *args: None
    results = []
    for row in rows:
        started = time.perf_counter()
        try:
            out, err = generate_ai.translate(row["ja"]), None
        except Exception as exc:  # noqa: BLE001 — エラーの文は 0 点として数える
            out, err = "", f"{type(exc).__name__}: {exc}"
        results.append({"id": row["id"], "kind": row["kind"], "ja": row["ja"], "out": out, "err": err,
                        "sec": round(time.perf_counter() - started, 3)})
    return results


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line.strip()]


def summary(scored):
    count = len(scored)
    return (f"{sum(s['points'] for s in scored) / count:.3f} | {sum(s['perfect'] for s in scored) / count:.3f} | "
            f"{sum(bool(s['banned']) for s in scored)} | {sum(bool(s['err']) for s in scored)} | "
            f"{sum(s['person'] for s in scored)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("split", nargs="?", default="both", choices=(*SPLITS, "both", "video", "all"))
    parser.add_argument("--save", help="訳を控えるファイル")
    parser.add_argument("--load", help="訳さずに、控えた訳を採点する")
    parser.add_argument("--against", help="前の訳の控え。点が下がった文を並べる")
    args = parser.parse_args()
    groups = {"both": SPLITS[:2], "video": SPLITS[2:], "all": SPLITS}
    splits = groups.get(args.split, (args.split,))
    rows = gold(splits)
    results = [r for r in load(args.load) if r["id"] in rows] if args.load else translate_all(rows.values())
    if args.save:
        Path(args.save).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf8")
    scored = [{**r, **score_one(rows[r["id"]], r["out"], r["err"]), "split": rows[r["id"]]["split"]} for r in results]
    missing = sorted(set(rows) - {s["id"] for s in scored})
    if missing:
        sys.exit(f"訳の無い文があります: {', '.join(missing)}")
    print("集まり | 平均点 | 全部当たり | must_not | エラー | I・we・you")
    for split in splits:
        print(f"{split} | {summary([s for s in scored if s['split'] == split])}")
    for split in splits:
        print(f"\n{split} の kind ごと（平均点 | 全部当たり | must_not | エラー | I・we・you）")
        for kind in (k for k in KINDS if any(s["split"] == split and s["kind"] == k for s in scored)):
            print(f"  {kind}: {summary([s for s in scored if s['split'] == split and s['kind'] == kind])}")
    if not args.load:
        print(f"\n1 文あたり {sum(r['sec'] for r in results) / len(results):.2f} 秒（最初の 1 文は翻訳モデルの読み込みをふくむ）")
    if args.against:
        before = {r["id"]: r for r in load(args.against) if r["id"] in rows}
        worse = [(s, before[s["id"]]) for s in scored if s["id"] in before
                 and s["points"] < score_one(rows[s["id"]], before[s["id"]]["out"], before[s["id"]]["err"])["points"]]
        print(f"\n前の訳より点が下がった文: {len(worse)}")
        for s, old in worse:
            was = score_one(rows[s["id"]], old["out"], old["err"])["points"]
            print(f"  {s['id']} {s['kind']} {s['ja']}\n    前 {was:.2f}: {old['out'] or old['err']}\n"
                  f"    今 {s['points']:.2f}: {s['out'] or s['err']}  外れた組 {s['missed']} must_not {s['banned']}")


if __name__ == "__main__":
    main()
