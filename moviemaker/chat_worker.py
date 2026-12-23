"""Local consultation process. Its output is text only, never executed."""
import json
import os
import sys

# 既定の相談モデルは版を固定する。上流の更新で応答の形が変わるのを防ぐ。
DEFAULT_WRITER = "Qwen/Qwen3-0.6B"
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
# 初回に取得するファイルと大きさ（固定した版の一覧による）。画面に出す取得量は、この合計から出す。
DEFAULT_FILES = {
    "model.safetensors": 1_503_300_328,
    "tokenizer.json": 11_422_654,
    "vocab.json": 2_776_833,
    "merges.txt": 1_671_853,
    "tokenizer_config.json": 9_732,
    "config.json": 726,
    "generation_config.json": 239,
}
DEFAULT_BYTES = sum(DEFAULT_FILES.values())


# 使い方の質問は chat_guide が先に答える。モデルは画面を知らないので、作品の相談だけをさせる。
# 決まった演技の語を並べると、どの質問にもその語だけを返すので、書かない。
TALK = "短い動画の企画を手伝ってください。日本語で答えてください。"


def whole_part(text):
    """長さの上限で切れた答えから、終わりまで書けている所を返す。無ければ、そのまま返す。"""
    end = max(text.rfind("\n"), text.rfind("。") + 1)
    return text[:end].rstrip() if end > 0 else text


def model_source():
    """読み込むモデル名と、固定する版の引数を返す。利用者が指定したモデルは版を固定しない。"""
    name = os.environ.get("MOVIEMAKER_WRITER") or DEFAULT_WRITER
    return name, ({"revision": DEFAULT_REVISION} if name == DEFAULT_WRITER else {})


def reply(history):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(3)
    name, pin = model_source()
    tokenizer = AutoTokenizer.from_pretrained(name, **pin)
    model = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True, torch_dtype=torch.float32, **pin)
    messages = [dict(role="system", content=TALK)]
    planning = isinstance(history,dict)
    if planning:
        messages[0]["content"] = (
            '動画編集の依頼を日本語の操作に変換。JSONのみ出力。操作例は「明るさ+5%」「彩度80%」「音量60%」「モノクロ」「1.2倍」「字幕「朝」」「ノイズ軽減」。'
            '質問や対応できない依頼には操作せず短く回答。映像は見えません。'
            '例：暗くて見づらい → {"edit":"明るさ+5%"}、色が派手すぎる → {"edit":"彩度85%"}、'
            '人物を消したい → {"answer":"人物の除去には対応していません。"}')
        history = history["messages"]
    messages.extend(history)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        limit = 96 if planning else 240
        out = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
    made = out[0, inputs.input_ids.shape[-1]:]
    text = tokenizer.decode(made, skip_special_tokens=True).strip()
    return whole_part(text) if not planning and len(made) >= limit else text


if __name__ == "__main__":
    print(json.dumps(reply(json.load(sys.stdin))))
