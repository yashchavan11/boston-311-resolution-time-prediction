"""What has to happen to a photograph before anything looks at it: no metadata, and no more pixels than the task needs.

No photograph was downloaded in this research, and none is used here. These functions are tested on pictures drawn
by the tests themselves.

strip_metadata    A phone photo carries where and when it was taken, and on what device. The picture is decoded,
                  turned upright as its metadata says, and encoded again from the pixels alone. Nothing but pixels
                  survives.
downscale         An image costs one token per 28 by 28 pixel patch. A 12-megapixel photo is cut down by the API
                  to its limit anyway. Cutting it down first, to a budget chosen for the task, costs less and sends
                  less of the scene.

What is NOT here, and blocks any use on real photographs: finding and blurring faces and licence plates. That
needs a detection model, and none is installed or approved. The API's documentation says it does not read
image metadata and that an image sent in a request cannot be deleted by the sender afterwards, which is one more
reason nothing leaves this machine before it is clean.
"""
from __future__ import annotations

import io
import math
from typing import Tuple

from PIL import Image, ImageOps

from benchmarks.request_signals.api_labeling import cost


def strip_metadata(data: bytes, quality: int = 85) -> bytes:
    """The same picture as a JPEG that holds pixels only: no EXIF, no GPS position, no comment, no embedded thumbnail."""
    with Image.open(io.BytesIO(data)) as image:
        upright = ImageOps.exif_transpose(image)                   # apply the orientation before it is thrown away
        pixels = upright.convert("RGB")
        clean = Image.frombytes("RGB", pixels.size, pixels.tobytes())   # a new image built from the pixel values alone
    out = io.BytesIO()
    clean.save(out, format="JPEG", quality=quality)
    return out.getvalue()


def size_for_budget(width: int, height: int, max_tokens: int) -> Tuple[int, int]:
    """The largest size of the same shape that costs at most ``max_tokens`` visual tokens."""
    if math.ceil(width / 28) * math.ceil(height / 28) <= max_tokens:
        return width, height
    return cost.resized_size(width, height, max_edge=10 ** 9, max_tokens=max_tokens)


def prepare(data: bytes, max_tokens: int = 784) -> Tuple[bytes, int, int, int]:
    """Strip the metadata and cut the picture down to a token budget. Returns the JPEG, its width, its height and its visual tokens."""
    clean = strip_metadata(data)
    with Image.open(io.BytesIO(clean)) as image:
        width, height = size_for_budget(image.width, image.height, max_tokens)
        if (width, height) != image.size:
            image = image.resize((width, height), Image.LANCZOS)
        out = io.BytesIO()
        image.convert("RGB").save(out, format="JPEG", quality=85)
    return out.getvalue(), width, height, math.ceil(width / 28) * math.ceil(height / 28)
