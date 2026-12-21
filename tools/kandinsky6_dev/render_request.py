"""Kandinsky 6 Lite Distill Dev inference call; deliberately not in stable UI."""
from dataclasses import dataclass
from PIL import Image

from .reference_canvas import prepare_reference

FRAME_COUNT = 121
FPS = 24
SIZES = frozenset({(864, 480), (480, 864)})


class RenderCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class RenderResult:
    frames: tuple[Image.Image, ...]
    fps: int
    audio: object | None
    audio_sample_rate: int | None
    source_box: tuple[int, int, int, int] | None


def render(pipeline, *, prompt, canvas_size=(864, 480), reference=None,
           with_audio=True, cancel=None, progress=None):
    """Call an already loaded pipeline and validate its output before saving."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("生成の指示を入力してください。")
    if canvas_size not in SIZES:
        raise ValueError("Devでは864×480または480×864を指定してください。")

    def check_cancel():
        if cancel is not None and cancel():
            raise RenderCancelled("動画生成を中止しました。")

    def on_step(_pipeline, step, _timestep, values):
        check_cancel()
        if progress is not None:
            progress(step + 1, 10)
        return values

    check_cancel()
    canvas, box = (None, None) if reference is None else prepare_reference(reference, canvas_size=canvas_size)
    width, height = canvas_size
    output = pipeline(
        prompt=prompt, image=canvas, width=width, height=height, num_frames=FRAME_COUNT,
        frame_rate=FPS, num_inference_steps=10, guidance_scale=1.0, sample_audio=with_audio,
        output_type="pil", return_dict=True, callback_on_step_end=on_step,
    )
    check_cancel()
    batch = getattr(output, "frames", None)
    if not isinstance(batch, (list, tuple)) or len(batch) != 1:
        raise ValueError("生成された動画の本数が一致しません。")
    frames = batch[0]
    if (not isinstance(frames, (list, tuple)) or len(frames) != FRAME_COUNT
            or any(not isinstance(f, Image.Image) or f.size != canvas_size or f.mode != "RGB" for f in frames)):
        raise ValueError("動画のフレーム数、寸法または画素形式が一致しません。")
    audio, sample_rate = None, None
    if with_audio:
        waveform = getattr(output, "audio", None)
        shape = getattr(waveform, "shape", ())
        sample_rate = getattr(pipeline, "audio_sample_rate", 0)
        if len(shape) != 2 or shape[0] != 1 or shape[1] <= 0 or type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("生成された音声またはサンプルレートが不正です。")
        audio = waveform[0]
    return RenderResult(tuple(frames), FPS, audio, sample_rate, box)
