"""One explicitly requested Gemini Interactions call per take."""
import base64
import binascii
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

from .atomic_output import atomic_output, publish_new_file
from .media_check import require_decodable_video

URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODEL = "gemini-omni-1.2-flash"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def payload(png, prompt, seconds, aspect):
    if not png.startswith(b"\x89PNG\r\n\x1a\n") or len(png)>12*1024*1024:
        raise ValueError("資料絵は PNG 変換後に 12 MB 以下にしてください。")
    if not prompt.strip() or aspect not in ("9:16","16:9") or seconds not in range(3,11):
        raise ValueError("動作、画面比率と長さ（3〜10秒）を確認してください。")
    return {"model":MODEL,
            "input":[{"type":"image","mime_type":"image/png",
                      "data":base64.b64encode(png).decode("ascii")},
                     {"type":"text","text":prompt}],
            "response_format":{"type":"video","duration":f"{seconds}s","aspect_ratio":aspect}}


def output_video(response):
    for step in reversed(response.get("steps", [])):
        if step.get("type") != "model_output":
            continue
        for part in step.get("content", []):
            if part.get("type") == "video" and part.get("mime_type") == "video/mp4":
                try:
                    return base64.b64decode(part["data"],validate=True)
                except (KeyError,TypeError,binascii.Error):
                    raise ValueError("返された動画データを読み取れません。") from None
    raise ValueError("Google から動画が返りませんでした。再送前に生成状況を確認してください。")


def render(png,prompt,seconds,aspect,output,check,progress):
    key = os.environ.get("GEMINI_API_KEY","").strip()
    if not key:
        raise ValueError("GEMINI_API_KEY を設定して再起動してください。送信していません。")
    if os.path.lexists(output):
        raise FileExistsError("同名のファイルがあるため送信しませんでした。")
    body = json.dumps(payload(png,prompt,seconds,aspect)).encode()
    request = urllib.request.Request(URL, data=body, headers={
        "Content-Type":"application/json","x-goog-api-key":key})
    def write(tmp):
        check()
        progress("Google に動画を依頼中。送信後は停止しても課金される場合があります。")
        try:
            with urllib.request.build_opener(NoRedirect()).open(request, timeout=600) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Google API エラー {exc.code}。キー・利用枠・モデルの利用可否を確認してください。") from None
        except (OSError,ValueError):
            raise ValueError("Google の応答を確認できません。再送前に利用状況を確認してください。") from None
        check()
        Path(tmp).write_bytes(output_video(result))
        require_decodable_video(tmp)
        check()
    atomic_output(output,write,".mp4",publish=publish_new_file)
    return Path(output)
