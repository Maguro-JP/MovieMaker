"""AI 脚本と音響の専用プロセス。標準入力とファイルで編集画面に接続。"""
import json
import os
from pathlib import Path
import sys


def progress(message):
    print(json.dumps(["制作", message]), flush=True)


def scenario(data):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    torch.set_num_threads(2)
    # 相談のチャットと同じ版を読む。版を決めずに読むと、配布元の更新で、短編だけが別の物を取りに行く
    from chat_worker import model_source
    model_id, pin = model_source()
    progress("脚本モデルを準備しています")
    tokenizer = AutoTokenizer.from_pretrained(model_id, **pin)
    model = AutoModelForCausalLM.from_pretrained(model_id, use_safetensors=True, torch_dtype=torch.float32, **pin)
    if os.getenv("MOVIEMAKER_INT8") == "1" and "x86" in torch.backends.quantized.supported_engines:
        model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    n = data["count"]
    messages = [{"role": "system", "content":
        "日本語のアニメ監督です。依頼に忠実に映像の台本を書きます。"
        "登場人物の名前、場所、天気を変えません。各カットで具体的な動作と背景を描写します。"
        "結末は最後のカットだけに描きます。"},
        {"role": "user", "content": f"制作依頼：{data['brief']}\n"
         f"全{n}カットの台本を日本語で出力。各行は「映像の描写 | 短い台詞」の形式。"
         f"必ず{n}行。番号、見出し、前置き、解説は不要。"}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    inputs = tokenizer(text + "1. ", return_tensors="pt")
    progress("脚本と場面の順番を考えています")
    class SceneLimit(StoppingCriteria):
        completed = 0
        def __call__(self, input_ids, scores, **kwargs):
            generated = input_ids[0, inputs.input_ids.shape[-1]:]
            if len(generated) % 8:
                return False
            answer = tokenizer.decode(generated, skip_special_tokens=True)
            rows = sum("|" in line or "｜" in line for line in answer.split("\n")[:-1])
            if rows > self.completed:
                self.completed = rows
                progress(f"脚本  {min(n,rows)} / {n} 場面")
            return rows >= n
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=65*n+40, do_sample=False,
                             stopping_criteria=StoppingCriteriaList([SceneLimit()]))
    answer = tokenizer.decode(out[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    if "<think>" in answer and "</think>" not in answer:
        raise ValueError("脚本モデルの応答が完了しませんでした。短い依頼で再試行してください。")
    answer = answer.rsplit("</think>", 1)[-1].strip()
    Path(data["output"]).write_text(answer, encoding="utf8")


def narrate(words, seconds):
    """場面の秒数に収まる読み上げを (波形, サンプリング周波数) で返す。

    波形を縮めると声が高くなるので、長い文は話速を上げて合成し直す。
    読める文字が無いか、合成が壊れたら空の波形、最も速くしても収まらなければ波形の代わりに None を返す。
    """
    import numpy as np
    import pyopenjtalk
    speed, fastest = 1.04, 1.4
    while True:
        voice, sr = pyopenjtalk.tts(words, speed=speed)
        voice = np.asarray(voice, dtype=float)
        peak = np.max(abs(voice)) if len(voice) else 0
        loud = np.flatnonzero(abs(voice) > .01*peak)
        # 伸ばす音が続く文（「ぎゃああああ」など）は、一瞬だけけた違いに大きい値が出て、声がその陰に隠れる
        # （通常の最大は 16 bit の幅の 4 倍まで）。声として使えないので、読める文字が無い文と同じに扱う
        strong = np.flatnonzero(abs(voice) > .1*peak)
        if not len(loud) or peak > 5*32768 and strong[-1]-strong[0] < .25*len(voice):
            return voice[:0], sr
        if len(voice) > seconds*sr:
            # 合成した声の前後には約 0.3 秒ずつ無音が付く。話速を上げる前に、30 ミリ秒を残して除く
            margin = round(.03*sr)
            voice = voice[max(0, loud[0]-margin):loud[-1]+margin+1]
        if len(voice) <= seconds*sr:
            return voice, sr
        if speed >= fastest:
            return None, sr
        speed = min(fastest, max(speed+.02, speed*len(voice)/(seconds*sr)))


def audio(data):
    import wave
    import numpy as np
    rate = 24000
    rng = np.random.default_rng(41)
    def save(path, sound):
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", ""))
            f.writeframes((np.clip(sound, -.98, .98)*32767).astype("<i2").tobytes())

    def tone(dst, at, hz, volume, length, decay):
        offset = int(at*rate)
        block = dst[offset:offset+int(rate*length)]
        t = np.arange(len(block))/rate
        phase = 2*np.pi*hz*t
        env = np.exp(-t*decay)*np.minimum(1, t*70)*np.minimum(1, (length-t)*10)
        block += volume*env*(np.sin(phase)+.19*np.sin(phase*2.003)+.06*np.sin(phase*3.01))

    if data.get("score"):
        music = np.zeros(int(rate*data["seconds"]))
        chords = [(50,57,62,65,69),(46,53,60,62,65),(53,60,64,67,72),(48,55,60,64,67)]
        beat = {"静か": .54, "軽快": .31, "幻想的": .42}[data["mood"]]
        for i, start in enumerate(np.arange(0, data["seconds"], beat)):
            chord = chords[i//8 % 4]
            note = chord[(0,2,3,4,1,3,2,4)[i%8]]
            tone(music, start, 440*2**((note-69)/12), .16, 3.2, 1.55)
            if i%4 == 0:
                tone(music, start, 440*2**((chord[0]-81)/12), .08, 3.5, .7)
        fade = min(len(music), rate*2)
        music[-fade:] *= np.linspace(1,0,fade)
        save(data["score"], music)
    too_long = []
    for item in data["items"]:
        progress("音声と効果音を合成中  " + str(item["index"]))
        sound = np.zeros(int(item["seconds"]*rate))
        fx = item["fx"]
        if fx in ("雨", "雨と足音", "波", "風"):
            noise = rng.normal(0, 1, len(sound))
            t = np.arange(len(sound))/rate
            noise = np.convolve(noise, np.ones(3 if fx.startswith("雨") else 48), mode="same")
            sound += noise*(.018 if fx.startswith("雨") else .005)*(.75+.23*np.sin(t*1.9))
        if fx in ("雨と足音", "足音"):
            for at in np.arange(.22, item["seconds"], .44):
                tone(sound, at, rng.uniform(100,160), .13, .14, 32)
        if fx in ("鈴", "雨"):
            for at, hz in ((.32, 1319),(.40,1976)):
                tone(sound, at, hz, .055 if fx == "鈴" else .016, 2, 2.4)
        if item["voice"]:
            voice, sr = narrate(item["voice"], item["seconds"])
            if voice is None:
                too_long.append(str(item["index"]))
            elif not len(voice):
                progress(f"場面 {item['index']} の台詞は読み上げられないため、無音にします")
                # 進行の文はすぐ次の文に変わる。書き出しの終わりにも知らせられるよう、音声の隣に印を残す
                Path(item["path"]).with_suffix(".silent").touch()
            else:
                voice *= .72/np.max(abs(voice))
                count = min(round(len(voice)*rate/sr), len(sound))
                start = (len(sound)-count)//2
                sound[start:start+count] += np.interp(np.linspace(0,len(voice)-1,count),np.arange(len(voice)),voice)
        sound[:480] *= np.linspace(0,1,480)
        sound[-480:] *= np.linspace(1,0,480)
        save(item["path"], sound)
    if too_long:
        raise ValueError(f"場面 {'、'.join(too_long)} の読み上げが長すぎます。文章を短くするか秒数を増やしてください。")


def failure_text(exc):
    """失敗を利用者向けの日本語にする。AI 生成と同じ判定（ネットワーク、容量、メモリー）を使う。"""
    try:
        from generate_ai import friendly_error
    except ImportError:
        from moviemaker.generate_ai import friendly_error
    return friendly_error(exc) or str(exc)[:700] or type(exc).__name__


def tell_unreachable(exc):
    """モデルの配布元に届かなかった失敗を、AI 生成と同じ形でアプリに知らせる。「エラー」より先に呼ぶ。"""
    try:
        from generate_ai import tell_broken, tell_unreachable as tell
    except ImportError:
        from moviemaker.generate_ai import tell_broken, tell_unreachable as tell
    tell(exc)
    tell_broken(exc)


def leave_trace():
    """起きた場所の全文を、AI 生成と同じ形で標準エラーに残す。「エラー」よりあとに呼ぶ。"""
    try:
        from generate_ai import leave_trace as leave
    except ImportError:
        from moviemaker.generate_ai import leave_trace as leave
    leave()


if __name__ == "__main__":
    try:
        data = json.loads(sys.stdin.buffer.readline())
        (scenario if data["task"] == "scenario" else audio)(data)
    except Exception as exc:
        tell_unreachable(exc)
        print(json.dumps(["エラー", failure_text(exc)]), flush=True)
        leave_trace()
        sys.exit(1)
