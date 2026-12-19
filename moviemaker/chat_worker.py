"""Local consultation process. Its output is text only, never executed."""
import json
import os
import sys


def reply(history):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(3)
    name = os.environ.get("MOVIEMAKER_WRITER", "Qwen/Qwen3-0.6B")
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, use_safetensors=True, torch_dtype=torch.float32)
    messages = [dict(role="system", content="日本語で動画制作の相談に短く答えてください。待機の演技では視線、まばたき、呼吸、重心、ループの継ぎ目を意識し、質問に直接関係する具体策を提案します。操作はできません。映像を見た、変更したとは言わないでください。")]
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
        out = model.generate(**inputs, max_new_tokens=96 if planning else 240, do_sample=False)
    return tokenizer.decode(out[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True).strip()


if __name__ == "__main__":
    print(json.dumps(reply(json.load(sys.stdin))))
