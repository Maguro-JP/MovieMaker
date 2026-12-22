"""Fit the reference to an LTX-Video canvas; pixels within the limits stay unchanged."""

LIMITS = ((512,768),(768,512),(640,640))


def oversize(width, height):
    return not any(width <= w and height <= h for w, h in LIMITS)


def shrunk_size(width, height, box):
    """box に収まる最大の寸法を、縦横比を保って返す（拡大はしない）。"""
    scale = min(box[0]/width, box[1]/height, 1)
    return (min(box[0], max(1, round(width*scale))), min(box[1], max(1, round(height*scale))))


def reference_size(width, height):
    if min(width, height) <= 0:
        raise ValueError("資料絵の大きさが正しくありません。別の資料絵を選んでください。")
    if oversize(width, height):
        # いちばん大きく残せる上限を選ぶ。32 の倍数に足りない分は pad_reference が余白で補う。
        box = max(LIMITS, key=lambda s: min(s[0]/width, s[1]/height))
        width, height = shrunk_size(width, height, box)
    return ((width + 31) // 32 * 32, (height + 31) // 32 * 32)


def pad_reference(image, size):
    from PIL import Image
    if oversize(*image.size):
        image = image.resize(shrunk_size(*image.size, size), Image.Resampling.LANCZOS)
    required = reference_size(*image.size)
    target = reference_size(*size)
    if target != tuple(size) or any(actual < need for actual, need in zip(size, required)):
        raise ValueError("資料絵の寸法と LTX-Video の動画サイズが一致しません。")
    if tuple(size) == image.size:
        return image
    out = Image.new(image.mode, size, image.getpixel((0, 0)))
    out.paste(image, ((size[0] - image.width)//2, (size[1] - image.height)//2))
    return out
